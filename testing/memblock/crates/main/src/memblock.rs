
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! Procedures for maintaining information about logical memory blocks.
//!
//! Peter Bergner, IBM Corp.	June 2001.
//! Copyright (C) 2001 Peter Bergner.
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
//! 64 bit
//! Atomic compare and exchange.  Compare OLD with MEM, if identical,
//! store NEW in MEM.  Return the initial value in MEM.  Success is
//! indicated by comparing RETURN with OLD.
use crate::__slate_types::__SlateRecord_types_h_88;
use crate::__slate_types::memblock;
use crate::__slate_types::memblock_region;
use crate::__slate_types::memblock_type;
use crate::__slate_types::pglist_data;
use crate::__slate_types::zone;
use crate::__slate_unit_memblock_lib_slab::slab_is_available;
use crate::__slate_unit_mmzone::atomic_long_set;
use crate::__slate_unit_mmzone::first_online_pgdat;
use crate::__slate_unit_mmzone::next_online_pgdat;
use crate::__slate_unit_tools_lib_slab::kfree;
use crate::__slate_unit_tools_lib_slab::kmalloc;
use crate::__slate_unit_cmdline::memparse;

// IS_BUILTIN(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y', 0
// otherwise. For boolean options, this is equivalent to
// IS_ENABLED(CONFIG_FOO).
// Caller can reclaim
macro_rules! ALIGN_DOWN {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL!($x.wrapping_sub($a.wrapping_sub(1)), $a)
    };
}

macro_rules! ALIGN {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL!($x, $a)
    };
}

macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

macro_rules! BUG_ON__2 {
    () => {
        panic!("assertion failed: !(1)");
    };
}

macro_rules! BUG_ON {
    ($cond:expr) => {
        assert!(!$cond);
    };
}

macro_rules! BUG_ON__3 {
    ($cond:expr) => {
        assert!(!(($cond) != 0));
    };
}

macro_rules! BUG {
    () => {
        BUG_ON__2!();
    };
}

macro_rules! GFP_KERNEL {
    () => {
        (((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32)
            | BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
            | ((BIT!(___GFP_IO_BIT as i32) as u32) as u32)
            | ((BIT!(___GFP_FS_BIT as i32) as u32) as u32)
    };
}

macro_rules! GFP_NOWAIT {
    () => {
        ((BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32) as u32) as u32)
            | ((BIT!(___GFP_NOWARN_BIT as i32) as u32) as u32)
    };
}

/// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
/// 0 otherwise.
macro_rules! IS_ENABLED {
    () => {
        IS_MODULE!()
    };
}

/// IS_MODULE(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'm', 0
/// otherwise.
macro_rules! IS_MODULE {
    () => {
        __is_defined!()
    };
}

macro_rules! K {
    ($x:expr) => {
        ($x) << 12i32 - 10i32
    };
}

macro_rules! MAX_NR_ZONES {
    () => {
        __MAX_NR_ZONES as i32
    };
}

const MAX_NUMNODES: i32 = 1i32 << 0i32;

const MAX_PAGE_ORDER: i32 = 10i32;

const MEMBLOCK_ALLOC_ACCESSIBLE: i32 = 0i32;

const MEMBLOCK_ALLOC_ANYWHERE: u64 = !(0i32 as u64);

const MEMBLOCK_ALLOC_NOLEAKTRACE: i32 = 1i32;

const MEMBLOCK_LOW_LIMIT: i32 = 0i32;

const NUMA_NO_NODE: i32 = -1i32;

macro_rules! PAGE_ALIGN_DOWN {
    ($addr:expr) => {
        ALIGN_DOWN!($addr, 1u64 << 12i32)
    };
}

macro_rules! PAGE_ALIGN {
    ($addr:expr) => {
        ALIGN!($addr, 1u64 << 12i32)
    };
}

const PAGE_SHIFT: i32 = 12i32;

macro_rules! PAGE_SIZE {
    () => {
        _AC!() << 12i32
    };
}

macro_rules! PFN_DOWN {
    ($x:expr) => {
        ($x) >> 12i32
    };
}

macro_rules! PFN_PHYS {
    ($x:expr) => {
        (($x) as u64) << 12i32
    };
}

macro_rules! PFN_UP {
    ($x:expr) => {
        $x.wrapping_add(_AC!() << 12i32).wrapping_sub(1) >> 12i32
    };
}

const PHYS_ADDR_MAX: u64 = !(0i32 as u64);

macro_rules! PHYS_PFN {
    ($x:expr) => {
        (($x) >> 12i32) as u64
    };
}

const RESERVE_MEM_MAX_ENTRIES: i32 = 8i32;

const RESERVE_MEM_NAME_SIZE: i32 = 16i32;

const SMP_CACHE_BYTES: i32 = 1i32 << 5i32;

const SZ_1M: i32 = 0x00100000i32;

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! WARN_ON {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!$condition) as i32;
        if unlikely!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"memblock.c".as_ptr() as *mut i8,
                670i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__2 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!$condition) as i32;
        if unlikely!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"memblock.c".as_ptr() as *mut i8,
                625i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__3 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"memblock.c".as_ptr() as *mut i8,
                1572i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__4 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!$condition) as i32;
        if unlikely!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"memblock.c".as_ptr() as *mut i8,
                373i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN {
    ($condition:expr, $__VA_ARGS____0:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely!(__ret_warn_on) != 0 {
            __WARN_printf!($__VA_ARGS____0);
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! _AC {
    () => {
        __AC!()
    };
}

macro_rules! _UL {
    () => {
        _AC!()
    };
}

macro_rules! __AC {
    () => {
        1u64
    };
}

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

macro_rules! __SetPageReserved {
    ($p:expr) => {
        $p;
    };
}

macro_rules! __WARN_printf {
    ($__VA_ARGS____0:expr $(, $__VA_ARGS__:expr)*) => {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::fprintf(
                slate_support::stderr(),
                ($__VA_ARGS____0) as *const i8,
                $($__VA_ARGS__,)*
            )
        };
        slate_support::__slate_flush_stdout();
    };
}

macro_rules! ____is_defined {
    () => {
        0i32
    };
}

macro_rules! ___is_defined {
    () => {
        ____is_defined!()
    };
}

/// Getting something that works in C and CPP for an arg that may or may
/// not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
/// we match on the placeholder define, insert the "0," for arg1 and generate
/// the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
/// When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
/// the last step cherry picks the 2nd arg, we get a zero.
macro_rules! __is_defined {
    () => {
        ___is_defined!()
    };
}

macro_rules! __ismask {
    ($x:expr) => {
        unsafe {
            *(core::ptr::addr_of!(_ctype) as *const u8)
                .offset(((($x) as u8) as i32) as isize)
        }
    };
}

macro_rules! __pa {
    ($x:expr) => {
        ($x) as u64
    };
}

macro_rules! __pa_symbol {
    ($x:expr) => {
        ($x) as u64
    };
}

/// This looks more complex than it should be. But we need to
/// get the type for the ~ right in round_down (it needs to be
/// as wide as the result!), and we want to evaluate the macro
/// arguments just once each.
macro_rules! __round_mask {
    ($y:expr) => {
        $y.wrapping_sub(1) as u64
    };
}

macro_rules! __va {
    ($x:expr) => {
        (($x) as u64) as *mut ()
    };
}

macro_rules! clamp {
    ($val:expr, $lo:expr, $hi:expr) => {
        min__2!(
            {
                let mut __v: u64;
                let mut _max1: u64 = $val;
                let mut _max2: u64 = $lo;
                core::ptr::addr_of_mut!(_max1) == core::ptr::addr_of_mut!(_max2);
                __v = if _max1 > _max2 { _max1 } else { _max2 };
                __v
            },
            $hi
        )
    };
}

/// Note: isspace() must return false for %NUL-terminator
macro_rules! isspace {
    ($c:expr) => {
        (__ismask!($c) as i32) & 0x20 != 0
    };
}

const kho_scratch_only: i32 = 0i32;

macro_rules! kzalloc_node {
    ($size:expr, $flags:expr) => {
        unsafe { kmalloc($size, $flags) }
    };
}

macro_rules! max {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u64;
            let mut _max1: u64 = $x;
            let mut _max2: u64 = $y;
            core::ptr::addr_of_mut!(_max1) == core::ptr::addr_of_mut!(_max2);
            __v = if _max1 > _max2 { _max1 } else { _max2 };
            __v
        }
    };
}

macro_rules! max__2 {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u64;
            let mut _max1: u64 = ($x) as u64;
            let mut _max2: u64 = $y;
            core::ptr::addr_of_mut!(_max1) == core::ptr::addr_of_mut!(_max2);
            __v = if _max1 > _max2 { _max1 } else { _max2 };
            __v
        }
    };
}

macro_rules! max_t {
    ($type:ty, $x:expr, $y:expr) => {
        max__2!($x, ($y) as $type)
    };
}

macro_rules! memblock_dbg {
    ($fmt:expr $(, $__VA_ARGS__:expr)*) => {
        if (unsafe { memblock_debug }) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe { slate_support::printf(($fmt) as *const i8, $($__VA_ARGS__,)*) };
            slate_support::__slate_flush_stdout();
        }
    };
}

macro_rules! min__2 {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u64;
            let mut _min1: u64 = 0u64;
            _min1 = $x;
            let mut _min2: u64 = $y;
            core::ptr::addr_of_mut!(_min1) == core::ptr::addr_of_mut!(_min2);
            __v = if _min1 < _min2 { _min1 } else { _min2 };
            __v
        }
    };
}

macro_rules! min {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u64;
            let mut _min1: u64 = $x;
            let mut _min2: u64 = $y;
            core::ptr::addr_of_mut!(_min1) == core::ptr::addr_of_mut!(_min2);
            __v = if _min1 < _min2 { _min1 } else { _min2 };
            __v
        }
    };
}

macro_rules! min__3 {
    ($x:expr, $y:expr) => {
        {
            let mut __v: i32;
            let mut _min1: i32 = ($x) as i32;
            let mut _min2: i32 = $y;
            core::ptr::addr_of_mut!(_min1) == core::ptr::addr_of_mut!(_min2);
            __v = if _min1 < _min2 { _min1 } else { _min2 };
            __v
        }
    };
}

macro_rules! min_t {
    ($type:ty, $x:expr, $y:expr) => {
        min__3!($x, ($y) as $type)
    };
}

macro_rules! pageblock_align {
    ($pfn:expr) => {
        ALIGN!($pfn, 1u64 << 10i32)
    };
}

macro_rules! pageblock_start_pfn {
    ($pfn:expr) => {
        ALIGN_DOWN!($pfn, 1u64 << 10i32)
    };
}

macro_rules! pfn_to_page {
    ($pfn:expr) => {
        $pfn.wrapping_mul(_AC!() << 12i32) as *mut ()
    };
}

macro_rules! pr_warn_ratelimited {
    ($fmt:expr $(, $__VA_ARGS__:expr)*) => {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe { slate_support::printf(($fmt) as *const i8, $($__VA_ARGS__,)*) };
        slate_support::__slate_flush_stdout();
    };
}

macro_rules! round_down {
    ($x:expr, $y:expr) => {
        ($x) & !__round_mask!($y)
    };
}

macro_rules! round_up {
    ($x:expr, $y:expr) => {
        ($x.wrapping_sub(1) | __round_mask!($y)).wrapping_add(1)
    };
}

macro_rules! unlikely {
    ($x:expr) => {
        !(!(($x) != 0)) as i64
    };
}

macro_rules! unlikely__2 {
    ($x:expr) => {
        !(!$x) as i64
    };
}

unsafe extern "C" {
    static _ctype: [u8; 0];
    static mut movable_node_enabled: bool;
    fn vfprintf(
        arg0: *mut slate_support::FILE,
        arg1: *const i8,
        arg2: core::ffi::VaList<'static>,
    ) -> i32;
    fn free_reserved_page(arg0: *mut page);
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.returnaddress.p0"]
    fn __slate_intrinsic_ded315013ea6523(arg0: i32) -> *mut ();
}

unsafe extern "C-unwind" fn panic(fmt: *const i8, mut __va_args: ...) {
    let mut argp: core::ffi::VaList<'static> = unsafe {
        core::mem::transmute::<core::ffi::VaList<'_>, core::ffi::VaList<'static>>(
            __va_args.clone(),
        )
    };
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe { vfprintf(slate_support::stderr(), fmt, argp.clone()) };
    slate_support::__slate_flush_stdout();
    std::process::exit(-1i32);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct obs_kernel_param {
    str: *const i8,
    setup_func: Option<unsafe extern "C-unwind" fn(*mut i8) -> i32>,
    early: i32,
}

#[inline(always)]
fn __ffs(mut word: u64) -> u32 {
    let mut num: u32 = 0;
    if word & 0xffffffff == 0 {
        num = num.wrapping_add(32);
        word >>= 32i32;
    }
    if word & 0xffff == 0 {
        num = num.wrapping_add(16);
        word >>= 16i32;
    }
    if word & 0xff == 0 {
        num = num.wrapping_add(8);
        word >>= 8i32;
    }
    if word & 0xf == 0 {
        num = num.wrapping_add(4);
        word >>= 4i32;
    }
    if word & 0x3 == 0 {
        num = num.wrapping_add(2);
        word >>= 2i32;
    }
    if word & 0x1 == 0 {
        num = num.wrapping_add(1);
    }
    num
}

fn numa_valid_node(nid: i32) -> bool {
    nid >= 0 && nid < MAX_NUMNODES
}

fn movable_node_is_enabled() -> bool {
    unsafe { movable_node_enabled }
}

fn phys_to_virt(address: u64) -> *mut () {
    __va!(address)
}

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOWARN_BIT: u32 = 13;

const __MAX_NR_ZONES: u32 = 0;

const MEMBLOCK_NONE: u32 = 0;

const MEMBLOCK_HOTPLUG: u32 = 1;

const MEMBLOCK_MIRROR: u32 = 2;

const MEMBLOCK_NOMAP: u32 = 4;

const MEMBLOCK_DRIVER_MANAGED: u32 = 8;

const MEMBLOCK_RSRV_NOINIT: u32 = 16;

const MEMBLOCK_RSRV_KERN: u32 = 32;

const MEMBLOCK_KHO_SCRATCH: u32 = 64;

const MEMBLOCK_RSRV_HUGETLB: u32 = 128;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

fn virt_to_phys(address: *mut ()) -> u64 {
    address as u64
}

fn totalram_pages_add(count: i64) {}

fn early_pfn_to_nid(pfn: u64) -> i32 {
    0
}

fn kmemleak_free_part_phys(phys: u64, size: u64) {}

fn kmemleak_alloc_phys(phys: u64, size: u64, gfp: u32) {}

fn dump_stack() {}

#[unsafe(no_mangle)]
static mut max_low_pfn: u64 = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
static mut min_low_pfn: u64 = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
static mut max_pfn: u64 = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
static mut max_possible_pfn: u64 = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
static mut memblock: memblock = {
    let mut __t0: memblock = unsafe { core::mem::zeroed() };
    __t0.bottom_up = false;
    __t0.current_limit = !(0i32 as u64);
    __t0.memory = memblock_type {
        max: 128u64,
        regions: unsafe {
            core::ptr::addr_of_mut!(memblock_memory_init_regions.0)
                as *mut memblock_region
        },
        name: c"memory".as_ptr() as *mut i8,
        ..memblock_type::ZERO
    };
    __t0.reserved = memblock_type {
        max: 128u64,
        regions: unsafe {
            core::ptr::addr_of_mut!(memblock_reserved_init_regions.0)
                as *mut memblock_region
        },
        name: c"reserved".as_ptr() as *mut i8,
        ..memblock_type::ZERO
    };
    __t0
};

pub fn memblock_add_node(mut base: u64, size: u64, nid: i32, flags: u32) -> i32 {
    let mut end: u64 = base.wrapping_add(size).wrapping_sub(1);
    unsafe {
        memblock_dbg!(
            c"%s: [%pa-%pa] nid=%d flags=%x %pS\n".as_ptr() as *mut i8,
            c"memblock_add_node".as_ptr() as *mut i8,
            core::ptr::addr_of_mut!(base),
            core::ptr::addr_of_mut!(end),
            nid,
            flags,
            (__slate_intrinsic_ded315013ea6523(const { 0 }) as u64) as *mut ()
        );
    }
    memblock_add_range(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
        size,
        nid,
        flags,
    )
}

#[inline(always)]
fn memblock_reserve_kern(base: u64, size: u64) -> i32 {
    __memblock_reserve(base, size, NUMA_NO_NODE, MEMBLOCK_RSRV_KERN)
}

// __for_each_mem_range - iterate through memblock areas from type_a and not
// included in type_b. Or just type_a if type_b is NULL.
// @i: u64 used as loop variable
// @type_a: ptr to memblock_type to iterate
// @type_b: ptr to memblock_type which excludes from the iteration
// @nid: node selector, %NUMA_NO_NODE for all nodes
// @flags: pick from blocks based on memory attributes
// @p_start: ptr to phys_addr_t for start address of the range, can be %NULL
// @p_end: ptr to phys_addr_t for end address of the range, can be %NULL
// @p_nid: ptr to int for nid of the range, can be %NULL
// __for_each_mem_range_rev - reverse iterate through memblock areas from
// type_a and not included in type_b. Or just type_a if type_b is NULL.
// @i: u64 used as loop variable
// @type_a: ptr to memblock_type to iterate
// @type_b: ptr to memblock_type which excludes from the iteration
// @nid: node selector, %NUMA_NO_NODE for all nodes
// @flags: pick from blocks based on memory attributes
// @p_start: ptr to phys_addr_t for start address of the range, can be %NULL
// @p_end: ptr to phys_addr_t for end address of the range, can be %NULL
// @p_nid: ptr to int for nid of the range, can be %NULL
fn memblock_is_hotpluggable(m: *mut memblock_region) -> bool {
    (unsafe { (*m).flags }) & MEMBLOCK_HOTPLUG != 0
}

fn memblock_is_mirror(m: *mut memblock_region) -> bool {
    (unsafe { (*m).flags }) & MEMBLOCK_MIRROR != 0
}

fn memblock_is_nomap(m: *mut memblock_region) -> bool {
    (unsafe { (*m).flags }) & MEMBLOCK_NOMAP != 0
}

fn memblock_is_reserved_noinit(m: *mut memblock_region) -> bool {
    (unsafe { (*m).flags }) & MEMBLOCK_RSRV_NOINIT != 0
}

fn memblock_is_driver_managed(m: *mut memblock_region) -> bool {
    (unsafe { (*m).flags }) & MEMBLOCK_DRIVER_MANAGED != 0
}

fn memblock_is_kho_scratch(m: *mut memblock_region) -> bool {
    (unsafe { (*m).flags }) & MEMBLOCK_KHO_SCRATCH != 0
}

// for_each_mem_pfn_range - early memory pfn range iterator
// @i: an integer used as loop variable
// @nid: node selector, %MAX_NUMNODES for all nodes
// @p_start: ptr to ulong for start pfn of the range, can be %NULL
// @p_end: ptr to ulong for end pfn of the range, can be %NULL
// @p_nid: ptr to int for nid of the range, can be %NULL
//
// Walks over configured memory ranges.
// for_each_free_mem_range - iterate through free memblock areas
// @i: u64 used as loop variable
// @nid: node selector, %NUMA_NO_NODE for all nodes
// @flags: pick from blocks based on memory attributes
// @p_start: ptr to phys_addr_t for start address of the range, can be %NULL
// @p_end: ptr to phys_addr_t for end address of the range, can be %NULL
// @p_nid: ptr to int for nid of the range, can be %NULL
//
// Walks over free (memory && !reserved) areas of memblock.  Available as
// soon as memblock is initialized.
// for_each_free_mem_range_reverse - rev-iterate through free memblock areas
// @i: u64 used as loop variable
// @nid: node selector, %NUMA_NO_NODE for all nodes
// @flags: pick from blocks based on memory attributes
// @p_start: ptr to phys_addr_t for start address of the range, can be %NULL
// @p_end: ptr to phys_addr_t for end address of the range, can be %NULL
// @p_nid: ptr to int for nid of the range, can be %NULL
//
// Walks over free (memory && !reserved) areas of memblock in reverse
// order.  Available as soon as memblock is initialized.
fn memblock_set_region_node(r: *mut memblock_region, nid: i32) {}

fn memblock_get_region_node(r: *const memblock_region) -> i32 {
    0
}

use slate_support::snprintf;
use slate_support::strcpy;
use slate_support::strcmp;
use slate_support::strstr;
use slate_support::strlen;

#[inline(always)]
fn memblock_phys_alloc(size: u64, align: u64) -> u64 {
    memblock_phys_alloc_range(size, align, 0u64, MEMBLOCK_ALLOC_ACCESSIBLE as u64)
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

fn memblock_bottom_up() -> bool {
    unsafe { memblock.bottom_up }
}

// for_each_mem_region - iterate over memory regions
// @region: loop variable
// for_each_reserved_mem_region - itereate over reserved memory regions
// @region: loop variable
fn memblock_clear_kho_scratch_only() {}

fn dummy_mutex_guard(name: *mut i32) {}

#[unsafe(no_mangle)]
static mut mirrored_kernelcore: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct page {}

fn page_address(page: *mut page) -> *mut () {
    BUG!();
    page as *mut ()
}

fn kasan_reset_tag(addr: *const ()) -> *mut () {
    addr as *mut ()
}

fn __is_kernel(addr: u64) -> bool {
    false
}

fn kho_scratch_overlap(phys: u64, size: u64) -> bool {
    false
}

fn memblock_free_pages(pfn: u64, order: u32) {}

fn accept_memory(start: u64, size: u64) {}

fn deferred_pages_enabled() -> bool {
    false
}

fn init_deferred_page(pfn: u64, nid: i32) {}

// DOC: memblock overview
//
// Memblock is a method of managing memory regions during the early
// boot period when the usual kernel memory allocators are not up and
// running.
//
// Memblock views the system memory as collections of contiguous
// regions. There are several types of these collections:
//
// * ``memory`` - describes the physical memory available to the
//   kernel; this may differ from the actual physical memory installed
//   in the system, for instance when the memory is restricted with
//   ``mem=`` command line parameter
// * ``reserved`` - describes the regions that were allocated
// * ``physmem`` - describes the actual physical memory available during
//   boot regardless of the possible restrictions and memory hot(un)plug;
//   the ``physmem`` type is only available on some architectures.
//
// Each region is represented by struct memblock_region that
// defines the region extents, its attributes and NUMA node id on NUMA
// systems. Every memory type is described by the struct memblock_type
// which contains an array of memory regions along with
// the allocator metadata. The "memory" and "reserved" types are nicely
// wrapped with struct memblock. This structure is statically
// initialized at build time. The region arrays are initially sized to
// %INIT_MEMBLOCK_MEMORY_REGIONS for "memory" and
// %INIT_MEMBLOCK_RESERVED_REGIONS for "reserved". The region array
// for "physmem" is initially sized to %INIT_PHYSMEM_REGIONS.
// The memblock_allow_resize() enables automatic resizing of the region
// arrays during addition of new regions. This feature should be used
// with care so that memory allocated for the region array will not
// overlap with areas that should be reserved, for example initrd.
//
// The early architecture setup should tell memblock what the physical
// memory layout is by using memblock_add() or memblock_add_node()
// functions. The first function does not assign the region to a NUMA
// node and it is appropriate for UMA systems. Yet, it is possible to
// use it on NUMA systems as well and assign the region to a NUMA node
// later in the setup process using memblock_set_node(). The
// memblock_add_node() performs such an assignment directly.
//
// Once memblock is setup the memory can be allocated using one of the
// API variants:
//
// * memblock_phys_alloc*() - these functions return the **physical**
//   address of the allocated memory
// * memblock_alloc*() - these functions return the **virtual** address
//   of the allocated memory.
//
// Note, that both API variants use implicit assumptions about allowed
// memory ranges and the fallback methods. Consult the documentation
// of memblock_alloc_internal() and memblock_alloc_range_nid()
// functions for more elaborate description.
//
// As the system boot progresses, the architecture specific mem_init()
// function frees all the memory to the buddy page allocator.
//
// Unless an architecture enables %CONFIG_ARCH_KEEP_MEMBLOCK, the
// memblock data structures (except "physmem") will be discarded after the
// system initialization completes.
#[unsafe(no_mangle)]
static mut contig_page_data: pglist_data = unsafe { core::mem::zeroed() };

static mut memblock_memory_init_regions: __SlateAlign16<[memblock_region; 128]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

static mut memblock_reserved_init_regions: __SlateAlign16<[memblock_region; 128]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

/// keep a pointer to &memblock.memory in the text section to use it in
/// __next_mem_range() and its helpers.
///  For architectures that do not keep memblock data after init, this
/// pointer will be reset to NULL at memblock_discard()
static mut memblock_memory: *mut memblock_type = unsafe {
    core::ptr::addr_of_mut!(memblock.memory)
};

static mut memblock_debug: i32 = unsafe { core::mem::zeroed() };

static mut system_has_some_mirror: bool = unsafe { core::mem::zeroed() };

static mut memblock_can_resize: i32 = unsafe { core::mem::zeroed() };

static mut memblock_memory_in_slab: i32 = unsafe { core::mem::zeroed() };

static mut memblock_reserved_in_slab: i32 = unsafe { core::mem::zeroed() };

fn memblock_has_mirror() -> bool {
    unsafe { system_has_some_mirror }
}

fn choose_memblock_flags() -> u32 {
    // skip non-scratch memory for kho early boot allocations
    if kho_scratch_only != 0 {
        return MEMBLOCK_KHO_SCRATCH;
    }
    (if unsafe { system_has_some_mirror } {
        MEMBLOCK_MIRROR as i32
    } else {
        MEMBLOCK_NONE as i32
    }) as u32
}

/// adjust *@size so that (@base + *@size) doesn't overflow, return new size
fn memblock_cap_size(base: u64, size: &mut u64) -> u64 {
    let __v0: u64 = min!(*size, (!(0i32 as u64)).wrapping_sub(base));
    *size = __v0;
    __v0
}

/// Address comparison utilities
fn memblock_addrs_overlap(base1: u64, size1: u64, base2: u64, size2: u64) -> u64 {
    (base1 < base2.wrapping_add(size2) && base2 < base1.wrapping_add(size1)) as u64
}

pub fn memblock_overlaps_region(
    r#type: *mut memblock_type,
    base: u64,
    mut size: u64,
) -> bool {
    memblock_cap_size(base, &mut size);
    let mut i: u64 = 0;
    while i < unsafe { (*r#type).cnt } {
        if (unsafe {
            memblock_addrs_overlap(
                base,
                size,
                (*(*r#type).regions.add(i as usize)).base,
                (*(*r#type).regions.add(i as usize)).size,
            )
        }) != 0 {
            return true;
        }
        i = i.wrapping_add(1);
    }
    false
}

/// __memblock_find_range_bottom_up - find free area utility in bottom-up
/// @start: start of candidate range
/// @end: end of candidate range, can be %MEMBLOCK_ALLOC_ANYWHERE or
///       %MEMBLOCK_ALLOC_ACCESSIBLE
/// @size: size of free area to find
/// @align: alignment of free area to find
/// @nid: nid of the free area to find, %NUMA_NO_NODE for any node
/// @flags: pick from blocks based on memory attributes
///
/// Utility called from memblock_find_in_range_node(), find free area bottom-up.
///
/// Return:
/// Found address on success, 0 on failure.
fn __memblock_find_range_bottom_up(
    start: u64,
    end: u64,
    size: u64,
    align: u64,
    nid: i32,
    flags: u32,
) -> u64 {
    let mut this_start: u64 = 0;
    let mut this_end: u64 = 0;
    let mut i: u64 = 0;
    {
        let __t0 = unsafe { core::ptr::addr_of_mut!(memblock.memory) };
        let __t1 = unsafe { core::ptr::addr_of_mut!(memblock.reserved) };
        __next_mem_range(
            &mut i,
            nid,
            flags,
            __t0,
            __t1,
            &mut this_start,
            &mut this_end,
            None,
        )
    };
    while i != (9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) as u64) {
        this_start = clamp!(this_start, start, end);
        this_end = clamp!(this_end, start, end);
        let cand: u64 = round_up!(this_start, align);
        if cand < this_end && this_end.wrapping_sub(cand) >= size {
            return cand;
        }
        {
            let __t2 = unsafe { core::ptr::addr_of_mut!(memblock.memory) };
            let __t3 = unsafe { core::ptr::addr_of_mut!(memblock.reserved) };
            __next_mem_range(
                &mut i,
                nid,
                flags,
                __t2,
                __t3,
                &mut this_start,
                &mut this_end,
                None,
            )
        };
    }
    0
}

/// __memblock_find_range_top_down - find free area utility, in top-down
/// @start: start of candidate range
/// @end: end of candidate range, can be %MEMBLOCK_ALLOC_ANYWHERE or
///       %MEMBLOCK_ALLOC_ACCESSIBLE
/// @size: size of free area to find
/// @align: alignment of free area to find
/// @nid: nid of the free area to find, %NUMA_NO_NODE for any node
/// @flags: pick from blocks based on memory attributes
///
/// Utility called from memblock_find_in_range_node(), find free area top-down.
///
/// Return:
/// Found address on success, 0 on failure.
fn __memblock_find_range_top_down(
    start: u64,
    end: u64,
    size: u64,
    align: u64,
    nid: i32,
    flags: u32,
) -> u64 {
    let mut this_start: u64 = 0;
    let mut this_end: u64 = 0;
    let mut i: u64 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) as u64;
    {
        let __t0 = unsafe { core::ptr::addr_of_mut!(memblock.memory) };
        let __t1 = unsafe { core::ptr::addr_of_mut!(memblock.reserved) };
        __next_mem_range_rev(
            &mut i,
            nid,
            flags,
            __t0,
            __t1,
            &mut this_start,
            &mut this_end,
            None,
        )
    };
    while i != (9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) as u64) {
        this_start = clamp!(this_start, start, end);
        this_end = clamp!(this_end, start, end);
        if !(this_end < size) {
            let cand: u64 = round_down!(this_end.wrapping_sub(size), align);
            if cand >= this_start {
                return cand;
            }
        }
        {
            let __t2 = unsafe { core::ptr::addr_of_mut!(memblock.memory) };
            let __t3 = unsafe { core::ptr::addr_of_mut!(memblock.reserved) };
            __next_mem_range_rev(
                &mut i,
                nid,
                flags,
                __t2,
                __t3,
                &mut this_start,
                &mut this_end,
                None,
            )
        };
    }
    0
}

/// memblock_find_in_range_node - find free area in given range and node
/// @size: size of free area to find
/// @align: alignment of free area to find
/// @start: start of candidate range
/// @end: end of candidate range, can be %MEMBLOCK_ALLOC_ANYWHERE or
///       %MEMBLOCK_ALLOC_ACCESSIBLE
/// @nid: nid of the free area to find, %NUMA_NO_NODE for any node
/// @flags: pick from blocks based on memory attributes
///
/// Find @size free area aligned to @align in the specified range and node.
///
/// Return:
/// Found address on success, 0 on failure.
fn memblock_find_in_range_node(
    size: u64,
    align: u64,
    mut start: u64,
    mut end: u64,
    nid: i32,
    flags: u32,
) -> u64 {
    // pump up @end
    if end == (MEMBLOCK_ALLOC_ACCESSIBLE as u64)
        || end == (MEMBLOCK_ALLOC_NOLEAKTRACE as u64) {
        end = unsafe { memblock.current_limit };
    }
    // avoid allocating the first page
    start = max_t!(u64, start, 1u64 << 12i32);
    end = max!(start, end);
    if memblock_bottom_up() {
        return __memblock_find_range_bottom_up(start, end, size, align, nid, flags);
    } else {
        return __memblock_find_range_top_down(start, end, size, align, nid, flags);
    }
}

/// memblock_find_in_range - find free area in given range
/// @start: start of candidate range
/// @end: end of candidate range, can be %MEMBLOCK_ALLOC_ANYWHERE or
///       %MEMBLOCK_ALLOC_ACCESSIBLE
/// @size: size of free area to find
/// @align: alignment of free area to find
///
/// Find @size free area aligned to @align in the specified range.
///
/// Return:
/// Found address on success, 0 on failure.
fn memblock_find_in_range(start: u64, end: u64, mut size: u64, align: u64) -> u64 {
    let mut ret: u64 = 0;
    let mut flags: u32 = choose_memblock_flags();
    loop {
        ret = memblock_find_in_range_node(size, align, start, end, NUMA_NO_NODE, flags);
        if ret == 0 && flags & MEMBLOCK_MIRROR != 0 {
            pr_warn_ratelimited!(
                c"Could not allocate %pap bytes of mirrored memory\n".as_ptr()
                    as *mut i8,
                core::ptr::addr_of_mut!(size)
            );
            flags &= !(MEMBLOCK_MIRROR as i32) as u32;
            continue;
        }
        break;
    }
    ret
}

fn memblock_remove_region(r#type: *mut memblock_type, r: u64) {
    unsafe {
        (*r#type).total_size = (*r#type).total_size
            .wrapping_sub((*(*r#type).regions.add(r as usize)).size);
    }
    unsafe {
        core::ptr::copy(
            (*r#type).regions.add(r.wrapping_add(1) as usize) as *const u8,
            (*r#type).regions.add(r as usize) as *mut u8,
            (*r#type).cnt
                .wrapping_sub(r.wrapping_add(1))
                .wrapping_mul(core::mem::size_of::<memblock_region>() as u64) as usize,
        )
    };
    unsafe {
        (*r#type).cnt = (*r#type).cnt.wrapping_sub(1);
    }
    // Special case for empty arrays
    if (unsafe { (*r#type).cnt }) == 0 {
        WARN_ON__4!((unsafe { (*r#type).total_size }) != 0);
        unsafe {
            (*(*r#type).regions.add(0)).base = 0;
            (*(*r#type).regions.add(0)).size = 0;
            (*(*r#type).regions.add(0)).flags = 0;
        }
        memblock_set_region_node(unsafe { (*r#type).regions.add(0) }, MAX_NUMNODES);
    }
}

/// memblock_discard - discard memory and reserved arrays if they were allocated
fn memblock_discard() {
    let mut size: u64 = 0;
    let mut addr: *mut () = core::ptr::null_mut();
    if unsafe {
        memblock.reserved.regions
            != (core::ptr::addr_of_mut!(memblock_reserved_init_regions.0)
                as *mut memblock_region)
    } {
        addr = unsafe { memblock.reserved.regions as *mut () };
        size = PAGE_ALIGN!(
            (core::mem::size_of::<memblock_region>() as u64)
                .wrapping_mul(unsafe { memblock.reserved.max })
        );
        if (unsafe { memblock_reserved_in_slab }) != 0 {
            kfree(addr);
        } else {
            memblock_free(addr, size);
        }
    }
    if unsafe {
        memblock.memory.regions
            != (core::ptr::addr_of_mut!(memblock_memory_init_regions.0)
                as *mut memblock_region)
    } {
        addr = unsafe { memblock.memory.regions as *mut () };
        size = PAGE_ALIGN!(
            (core::mem::size_of::<memblock_region>() as u64)
                .wrapping_mul(unsafe { memblock.memory.max })
        );
        if (unsafe { memblock_memory_in_slab }) != 0 {
            kfree(addr);
        } else {
            memblock_free(addr, size);
        }
    }
    unsafe {
        memblock_memory = core::ptr::null_mut::<memblock_type>();
    }
}

/// memblock_double_array - double the size of the memblock regions array
/// @type: memblock type of the regions array being doubled
/// @new_area_start: starting address of memory range to avoid overlap with
/// @new_area_size: size of memory range to avoid overlap with
///
/// Double the size of the @type regions array. If memblock is being used to
/// allocate memory for a new reserved regions array and there is a previously
/// allocated memory range [@new_area_start, @new_area_start + @new_area_size]
/// waiting to be reserved, ensure the memory used by the new array does
/// not overlap.
///
/// Return:
/// 0 on success, -1 on failure.
fn memblock_double_array(
    r#type: *mut memblock_type,
    mut new_area_start: u64,
    mut new_area_size: u64,
) -> i32 {
    let mut new_array: *mut memblock_region = core::ptr::null_mut();
    let mut addr: u64 = 0;
    let use_slab: bool = slab_is_available();
    let mut in_slab: *mut i32 = core::ptr::null_mut();
    // We don't allow resizing until we know about the reserved regions
    // of memory that aren't suitable for allocation
    if (unsafe { memblock_can_resize }) == 0 {
        unsafe { panic(c"memblock: cannot resize %s array\n".as_ptr(), (*r#type).name) };
    }
    // Calculate new doubled size
    let old_size: u64 = unsafe {
        (*r#type).max.wrapping_mul(core::mem::size_of::<memblock_region>() as u64)
    };
    let new_size: u64 = old_size << 1i32;
    // We need to allocated new one align to PAGE_SIZE,
    //   so we can free them completely later.
    let old_alloc_size: u64 = PAGE_ALIGN!(old_size);
    let new_alloc_size: u64 = PAGE_ALIGN!(new_size);
    // Retrieve the slab flag
    if r#type == unsafe { core::ptr::addr_of_mut!(memblock.memory) } {
        in_slab = core::ptr::addr_of_mut!(memblock_memory_in_slab);
    } else {
        in_slab = core::ptr::addr_of_mut!(memblock_reserved_in_slab);
    }
    // Try to find some space for it
    if use_slab {
        new_array = kmalloc(new_size, GFP_KERNEL!()) as *mut memblock_region;
        addr = if !new_array.is_null() { __pa!(new_array) } else { 0 };
    } else {
        // only exclude range when trying to double reserved.regions
        if r#type != unsafe { core::ptr::addr_of_mut!(memblock.reserved) } {
            new_area_size = 0;
            new_area_start = 0;
        }
        addr = memblock_find_in_range(
            new_area_start.wrapping_add(new_area_size),
            unsafe { memblock.current_limit },
            new_alloc_size,
            PAGE_SIZE!(),
        );
        if addr == 0 && new_area_size != 0 {
            addr = memblock_find_in_range(
                0u64,
                unsafe { min!(new_area_start, memblock.current_limit) },
                new_alloc_size,
                PAGE_SIZE!(),
            );
        }
        if addr != 0 {
            // The memory may not have been accepted, yet.
            accept_memory(addr, new_alloc_size);
            new_array = __va!(addr) as *mut memblock_region;
        } else {
            new_array = core::ptr::null_mut::<memblock_region>();
        }
    }
    if addr == 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"memblock: Failed to double %s array from %ld to %ld entries !\n"
                    .as_ptr(),
                (*r#type).name,
                (*r#type).max,
                (*r#type).max.wrapping_mul(2),
            )
        };
        slate_support::__slate_flush_stdout();
        return -1;
    }
    let mut new_end: u64 = addr.wrapping_add(new_size).wrapping_sub(1);
    unsafe {
        memblock_dbg!(
            c"memblock: %s is doubled to %ld at [%pa-%pa]".as_ptr() as *mut i8,
            (*r#type).name,
            (*r#type).max.wrapping_mul(2),
            core::ptr::addr_of_mut!(addr),
            core::ptr::addr_of_mut!(new_end)
        );
    }
    // Found space, we now need to move the array over before we add the
    // reserved region since it may be our reserved array itself that is
    // full.
    unsafe {
        core::ptr::copy_nonoverlapping(
            (*r#type).regions as *const u8,
            new_array as *mut u8,
            old_size as usize,
        )
    };
    unsafe {
        core::ptr::write_bytes(
            new_array.add((*r#type).max as usize) as *mut u8,
            0u8,
            old_size as usize,
        )
    };
    let old_array: *mut memblock_region = unsafe { (*r#type).regions };
    unsafe {
        (*r#type).regions = new_array;
        (*r#type).max <<= 1i32;
    }
    // Free old array. We needn't free it if the array is the static one
    if (unsafe { *in_slab }) != 0 {
        kfree(old_array as *mut ());
    } else {
        if old_array
            != unsafe {
                core::ptr::addr_of_mut!(memblock_memory_init_regions.0)
                    as *mut memblock_region
            }
            && old_array
                != unsafe {
                    core::ptr::addr_of_mut!(memblock_reserved_init_regions.0)
                        as *mut memblock_region
                } {
            memblock_free(old_array as *mut (), old_alloc_size);
        }
    }
    // Reserve the new array if that comes from the memblock.  Otherwise, we
    // needn't do it
    if !use_slab {
        BUG_ON__3!(memblock_reserve_kern(addr, new_alloc_size));
    }
    // Update slab flag
    unsafe {
        *in_slab = use_slab as i32;
    }
    0
}

/// memblock_merge_regions - merge neighboring compatible regions
/// @type: memblock type to scan
/// @start_rgn: start scanning from (@start_rgn - 1)
/// @end_rgn: end scanning at (@end_rgn - 1)
/// Scan @type and merge neighboring compatible regions in [@start_rgn - 1, @end_rgn)
fn memblock_merge_regions(r#type: *mut memblock_type, start_rgn: u64, mut end_rgn: u64) {
    let mut i: i32 = 0;
    if start_rgn != 0 {
        i = start_rgn.wrapping_sub(1) as i32;
    }
    end_rgn = unsafe { min!(end_rgn, (*r#type).cnt.wrapping_sub(1)) };
    while (i as u64) < end_rgn {
        let this: *mut memblock_region = unsafe { (*r#type).regions.offset(i as isize) };
        let next: *mut memblock_region = unsafe {
            (*r#type).regions.offset((i + 1) as isize)
        };
        let __v1: bool = (unsafe {
            (*this).base.wrapping_add((*this).size) != (*next).base
        })
            || memblock_get_region_node(this as *const memblock_region)
                != memblock_get_region_node(next as *const memblock_region);
        if __v1 || unsafe { (*this).flags != (*next).flags } {
            unsafe {
                BUG_ON!((*this).base.wrapping_add((*this).size) > (*next).base);
            }
            i += 1;
            continue;
        }
        unsafe {
            (*this).size = (*this).size.wrapping_add((*next).size);
        }
        // move forward from next + 1, index of which is i + 2
        unsafe {
            core::ptr::copy(
                next.add(1) as *const u8,
                next as *mut u8,
                (*r#type).cnt
                    .wrapping_sub((i + 2) as u64)
                    .wrapping_mul(core::mem::size_of::<memblock_region>() as u64)
                    as usize,
            )
        };
        unsafe {
            (*r#type).cnt = (*r#type).cnt.wrapping_sub(1);
        }
        end_rgn = end_rgn.wrapping_sub(1);
    }
}

/// memblock_insert_region - insert new memblock region
/// @type:	memblock type to insert into
/// @idx:	index for the insertion point
/// @base:	base address of the new region
/// @size:	size of the new region
/// @nid:	node id of the new region
/// @flags:	flags of the new region
///
/// Insert new memblock region [@base, @base + @size) into @type at @idx.
/// @type must already have extra room to accommodate the new region.
fn memblock_insert_region(
    r#type: *mut memblock_type,
    idx: i32,
    base: u64,
    size: u64,
    nid: i32,
    flags: u32,
) {
    let rgn: *mut memblock_region = unsafe { (*r#type).regions.offset(idx as isize) };
    unsafe {
        BUG_ON!((*r#type).cnt >= (*r#type).max);
    }
    unsafe {
        core::ptr::copy(
            rgn as *const u8,
            rgn.add(1) as *mut u8,
            (*r#type).cnt
                .wrapping_sub(idx as u64)
                .wrapping_mul(core::mem::size_of::<memblock_region>() as u64) as usize,
        )
    };
    unsafe {
        (*rgn).base = base;
        (*rgn).size = size;
        (*rgn).flags = flags;
    }
    memblock_set_region_node(rgn, nid);
    unsafe {
        (*r#type).cnt = (*r#type).cnt.wrapping_add(1);
        (*r#type).total_size = (*r#type).total_size.wrapping_add(size);
    }
}

/// memblock_add_range - add new memblock region
/// @type: memblock type to add new region into
/// @base: base address of the new region
/// @size: size of the new region
/// @nid: nid of the new region
/// @flags: flags of the new region
///
/// Add new memblock region [@base, @base + @size) into @type.  The new region
/// is allowed to overlap with existing ones - overlaps don't affect already
/// existing regions.  @type is guaranteed to be minimal (all neighbouring
/// compatible regions are merged) after the addition.
///
/// Return:
/// 0 on success, -errno on failure.
fn memblock_add_range(
    r#type: *mut memblock_type,
    mut base: u64,
    mut size: u64,
    nid: i32,
    flags: u32,
) -> i32 {
    let mut insert: bool = false;
    let obase: u64 = base;
    let end: u64 = base.wrapping_add(memblock_cap_size(base, &mut size));
    let mut start_rgn: i32 = -1;
    let mut end_rgn: i32 = 0;
    if size == 0 {
        return 0;
    }
    // special case for empty array
    if (unsafe { (*(*r#type).regions.add(0)).size }) == 0 {
        WARN_ON__2!(
            (unsafe { (*r#type).cnt }) != 0 || (unsafe { (*r#type).total_size }) != 0
        );
        unsafe {
            (*(*r#type).regions.add(0)).base = base;
            (*(*r#type).regions.add(0)).size = size;
            (*(*r#type).regions.add(0)).flags = flags;
        }
        memblock_set_region_node(unsafe { (*r#type).regions.add(0) }, nid);
        unsafe {
            (*r#type).total_size = size;
            (*r#type).cnt = 1;
        }
        return 0;
    }
    // The worst case is when new range overlaps all existing regions,
    // then we'll need type->cnt + 1 empty regions in @type. So if
    // type->cnt * 2 + 1 is less than or equal to type->max, we know
    // that there is enough empty regions in @type, and we can insert
    // regions directly.
    if unsafe { (*r#type).cnt.wrapping_mul(2).wrapping_add(1) <= (*r#type).max } {
        insert = true;
    }
    loop {
        base = obase;
        // The following is executed twice.  Once with %false @insert and
        // then with %true.  The first counts the number of regions needed
        // to accommodate the new area.  The second actually inserts them.
        let mut nr_new: i32 = 0;
        let mut idx: i32 = 0;
        let mut rgn: *mut memblock_region = unsafe { (*r#type).regions.add(0) };
        while (idx as u64) < unsafe { (*r#type).cnt } {
            let rbase: u64 = unsafe { (*rgn).base };
            let rend: u64 = rbase.wrapping_add(unsafe { (*rgn).size });
            if rbase >= end {
                break;
            }
            if !(rend <= base) {
                // @rgn overlaps.  If it separates the lower part of new
                // area, insert that portion.
                if rbase > base {
                    WARN_ON!(flags != MEMBLOCK_NONE && flags != unsafe { (*rgn).flags });
                    nr_new += 1;
                    if insert {
                        if start_rgn == -1 {
                            start_rgn = idx;
                        }
                        end_rgn = idx + 1;
                        let __v3: i32 = idx;
                        idx = __v3 + 1;
                        memblock_insert_region(
                            r#type,
                            __v3,
                            base,
                            rbase.wrapping_sub(base),
                            nid,
                            flags,
                        );
                    }
                }
                // area below @rend is dealt with, forget about it
                base = min!(rend, end);
            }
            idx += 1;
            rgn = unsafe { (*r#type).regions.offset(idx as isize) };
        }
        // insert the remaining portion
        if base < end {
            nr_new += 1;
            if insert {
                if start_rgn == -1 {
                    start_rgn = idx;
                }
                end_rgn = idx + 1;
                memblock_insert_region(
                    r#type,
                    idx,
                    base,
                    end.wrapping_sub(base),
                    nid,
                    flags,
                );
            }
        }
        if nr_new == 0 {
            return 0;
        }
        // If this was the first round, resize array and repeat for actual
        // insertions; otherwise, merge and return.
        if !insert {
            while unsafe { (*r#type).cnt.wrapping_add(nr_new as u64) > (*r#type).max } {
                if memblock_double_array(r#type, obase, size) < 0 {
                    return -(slate_support::ENOMEM as i32);
                }
            }
            insert = true;
            continue;
        } else {
            memblock_merge_regions(r#type, start_rgn as u64, end_rgn as u64);
            return 0;
        }
        break;
    }
    unsafe { core::mem::zeroed() }
}

// memblock_add_node - add new memblock region within a NUMA node
// @base: base address of the new region
// @size: size of the new region
// @nid: nid of the new region
// @flags: flags of the new region
//
// Add new memblock region [@base, @base + @size) to the "memory"
// type. See memblock_add_range() description for mode details
//
// Return:
// 0 on success, -errno on failure.
/// memblock_add - add new memblock region
/// @base: base address of the new region
/// @size: size of the new region
///
/// Add new memblock region [@base, @base + @size) to the "memory"
/// type. See memblock_add_range() description for mode details
///
/// Return:
/// 0 on success, -errno on failure.
pub fn memblock_add(mut base: u64, size: u64) -> i32 {
    let mut end: u64 = base.wrapping_add(size).wrapping_sub(1);
    unsafe {
        memblock_dbg!(
            c"%s: [%pa-%pa] %pS\n".as_ptr() as *mut i8,
            c"memblock_add".as_ptr() as *mut i8,
            core::ptr::addr_of_mut!(base),
            core::ptr::addr_of_mut!(end),
            (__slate_intrinsic_ded315013ea6523(const { 0 }) as u64) as *mut ()
        );
    }
    memblock_add_range(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
        size,
        MAX_NUMNODES,
        0u32,
    )
}

/// memblock_validate_numa_coverage - check if amount of memory with
/// no node ID assigned is less than a threshold
/// @threshold_bytes: maximal memory size that can have unassigned node
/// ID (in bytes).
///
/// A buggy firmware may report memory that does not belong to any node.
/// Check if amount of such memory is below @threshold_bytes.
///
/// Return: true on success, false on failure.
fn memblock_validate_numa_coverage(threshold_bytes: u64) -> bool {
    let mut nr_pages: u64 = 0;
    let mut start_pfn: u64 = 0;
    let mut end_pfn: u64 = 0;
    let mut nid: i32 = 0;
    // calculate lost page
    let mut i: i32 = -1;
    {
        let __t0 = 1i32 << 0i32;
        __next_mem_pfn_range(&mut i, __t0, &mut start_pfn, &mut end_pfn, Some(&mut nid))
    };
    while i >= 0 {
        if !numa_valid_node(nid) {
            nr_pages = nr_pages.wrapping_add(end_pfn.wrapping_sub(start_pfn));
        }
        {
            let __t1 = 1i32 << 0i32;
            __next_mem_pfn_range(
                &mut i,
                __t1,
                &mut start_pfn,
                &mut end_pfn,
                Some(&mut nid),
            )
        };
    }
    if nr_pages << PAGE_SHIFT > threshold_bytes {
        let mem_size_mb: u64 = memblock_phys_mem_size() / (SZ_1M as u64);
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"NUMA: no nodes coverage for %luMB of %luMB RAM\n".as_ptr(),
                (nr_pages << PAGE_SHIFT) / (SZ_1M as u64),
                mem_size_mb,
            )
        };
        slate_support::__slate_flush_stdout();
        return false;
    }
    true
}

/// memblock_isolate_range - isolate given range into disjoint memblocks
/// @type: memblock type to isolate range for
/// @base: base of range to isolate
/// @size: size of range to isolate
/// @start_rgn: out parameter for the start of isolated region
/// @end_rgn: out parameter for the end of isolated region
///
/// Walk @type and ensure that regions don't cross the boundaries defined by
/// [@base, @base + @size).  Crossing regions are split at the boundaries,
/// which may create at most two more regions.  The index of the first
/// region inside the range is returned in *@start_rgn and the index of the
/// first region after the range is returned in *@end_rgn.
///
/// Return:
/// 0 on success, -errno on failure.
fn memblock_isolate_range(
    r#type: *mut memblock_type,
    base: u64,
    mut size: u64,
    start_rgn: &mut i32,
    end_rgn: &mut i32,
) -> i32 {
    let end: u64 = base.wrapping_add(memblock_cap_size(base, &mut size));
    *end_rgn = 0;
    *start_rgn = 0;
    if size == 0 {
        return 0;
    }
    // we'll create at most two more regions
    while unsafe { (*r#type).cnt.wrapping_add(2) > (*r#type).max } {
        if memblock_double_array(r#type, base, size) < 0 {
            return -(slate_support::ENOMEM as i32);
        }
    }
    let mut idx: i32 = 0;
    let mut rgn: *mut memblock_region = unsafe { (*r#type).regions.add(0) };
    while (idx as u64) < unsafe { (*r#type).cnt } {
        let rbase: u64 = unsafe { (*rgn).base };
        let rend: u64 = rbase.wrapping_add(unsafe { (*rgn).size });
        if rbase >= end {
            break;
        }
        if !(rend <= base) {
            if rbase < base {
                // @rgn intersects from below.  Split and continue
                // to process the next region - the new top half.
                unsafe {
                    (*rgn).base = base;
                    (*rgn).size = (*rgn).size.wrapping_sub(base.wrapping_sub(rbase));
                    (*r#type).total_size = (*r#type).total_size
                        .wrapping_sub(base.wrapping_sub(rbase));
                }
                memblock_insert_region(
                    r#type,
                    idx,
                    rbase,
                    base.wrapping_sub(rbase),
                    memblock_get_region_node(rgn as *const memblock_region),
                    unsafe { (*rgn).flags },
                );
            } else {
                if rend > end {
                    // @rgn intersects from above.  Split and redo the
                    // current region - the new bottom half.
                    unsafe {
                        (*rgn).base = end;
                        (*rgn).size = (*rgn).size.wrapping_sub(end.wrapping_sub(rbase));
                        (*r#type).total_size = (*r#type).total_size
                            .wrapping_sub(end.wrapping_sub(rbase));
                    }
                    let __v2: i32 = idx;
                    idx = __v2 - 1;
                    memblock_insert_region(
                        r#type,
                        __v2,
                        rbase,
                        end.wrapping_sub(rbase),
                        memblock_get_region_node(rgn as *const memblock_region),
                        unsafe { (*rgn).flags },
                    );
                } else {
                    // @rgn is fully contained, record it
                    if *end_rgn == 0 {
                        *start_rgn = idx;
                    }
                    *end_rgn = idx + 1;
                }
            }
        }
        idx += 1;
        rgn = unsafe { (*r#type).regions.offset(idx as isize) };
    }
    0
}

fn memblock_remove_range(r#type: *mut memblock_type, base: u64, size: u64) -> i32 {
    let mut start_rgn: i32 = 0;
    let mut end_rgn: i32 = 0;
    let ret: i32 = memblock_isolate_range(
        r#type,
        base,
        size,
        &mut start_rgn,
        &mut end_rgn,
    );
    if ret != 0 {
        return ret;
    }
    let mut i: i32 = end_rgn - 1;
    while i >= start_rgn {
        memblock_remove_region(r#type, i as u64);
        i -= 1;
    }
    0
}

pub fn memblock_remove(mut base: u64, size: u64) -> i32 {
    let mut end: u64 = base.wrapping_add(size).wrapping_sub(1);
    unsafe {
        memblock_dbg!(
            c"%s: [%pa-%pa] %pS\n".as_ptr() as *mut i8,
            c"memblock_remove".as_ptr() as *mut i8,
            core::ptr::addr_of_mut!(base),
            core::ptr::addr_of_mut!(end),
            (__slate_intrinsic_ded315013ea6523(const { 0 }) as u64) as *mut ()
        );
    }
    memblock_remove_range(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
        size,
    )
}

fn __free_reserved_area(start: u64, end: u64, poison: i32) -> u64 {
    let mut pages: u64 = 0;
    if deferred_pages_enabled() {
        WARN!(
            1i32,
            c"Cannot free reserved memory because of deferred initialization of the memory map"
                .as_ptr() as *mut i8
        );
        return 0;
    }
    for pfn in PFN_UP!(start)..PFN_DOWN!(end) {
        let page: *mut page = pfn_to_page!(pfn) as *mut page;
        // 'direct_map_addr' might be different from the kernel virtual
        // address because some architectures use aliases.
        // Going via physical address, pfn_to_page() and page_address()
        // ensures that we get a _writeable_ alias for the memset().
        let mut direct_map_addr: *mut () = page_address(page);
        // Perform a kasan-unchecked memset() since this memory
        // has not been initialized.
        direct_map_addr = kasan_reset_tag(direct_map_addr as *const ());
        if (poison as u32) <= 0xff {
            unsafe {
                core::ptr::write_bytes(
                    direct_map_addr as *mut u8,
                    poison as u8,
                    PAGE_SIZE!() as usize,
                )
            };
        }
        unsafe { free_reserved_page(page) };
        pages = pages.wrapping_add(1);
    }
    pages
}

fn free_reserved_area(start: *mut (), end: *mut (), poison: i32, s: *const i8) -> u64 {
    let mut start_pa: u64 = 0;
    let mut end_pa: u64 = 0;
    // end is the first address past the region and it may be beyond what
    // __pa() or __pa_symbol() can handle.
    // Use the address included in the range for the conversion and add back
    // 1 afterwards.
    if __is_kernel(start as u64) {
        start_pa = __pa_symbol!(start);
        end_pa = unsafe {
            __pa_symbol!((end as *const u8).sub(1) as *mut ()).wrapping_add(1)
        };
    } else {
        start_pa = __pa!(start);
        end_pa = unsafe { __pa!((end as *const u8).sub(1) as *mut ()).wrapping_add(1) };
    }
    if IS_ENABLED!() != 0 {
        if start_pa < end_pa {
            memblock_remove_range(
                unsafe { core::ptr::addr_of_mut!(memblock.reserved) },
                start_pa,
                end_pa.wrapping_sub(start_pa),
            );
        }
    }
    let pages: u64 = __free_reserved_area(start_pa, end_pa, poison);
    if pages != 0 && !s.is_null() {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(c"Freeing %s memory: %ldK\n".as_ptr(), s, K!(pages))
        };
        slate_support::__slate_flush_stdout();
    }
    pages
}

/// memblock_free - free boot memory allocation
/// @ptr: starting address of the  boot memory allocation
/// @size: size of the boot memory block in bytes
///
/// Free boot memory block previously allocated by memblock_alloc_xx() API.
/// If called after the buddy allocator is available, the memory is released to
/// the buddy allocator.
pub fn memblock_free(ptr: *mut (), size: u64) {
    if !ptr.is_null() {
        memblock_phys_free(__pa!(ptr), size);
    }
}

/// memblock_phys_free - free boot memory block
/// @base: phys starting address of the  boot memory block
/// @size: size of the boot memory block in bytes
///
/// Free boot memory block previously allocated by memblock_phys_alloc_xx() API.
/// If called after the buddy allocator is available, the memory is released to
/// the buddy allocator.
fn memblock_phys_free(mut base: u64, size: u64) -> i32 {
    let mut end: u64 = base.wrapping_add(size).wrapping_sub(1);
    let mut ret: i32 = 0;
    unsafe {
        memblock_dbg!(
            c"%s: [%pa-%pa] %pS\n".as_ptr() as *mut i8,
            c"memblock_phys_free".as_ptr() as *mut i8,
            core::ptr::addr_of_mut!(base),
            core::ptr::addr_of_mut!(end),
            (__slate_intrinsic_ded315013ea6523(const { 0 }) as u64) as *mut ()
        );
    }
    kmemleak_free_part_phys(base, size);
    if !slab_is_available() || IS_ENABLED!() != 0 {
        ret = memblock_remove_range(
            unsafe { core::ptr::addr_of_mut!(memblock.reserved) },
            base,
            size,
        );
    }
    if slab_is_available() {
        __free_reserved_area(base, base.wrapping_add(size), -1i32);
    }
    ret
}

pub fn __memblock_reserve(mut base: u64, size: u64, nid: i32, flags: u32) -> i32 {
    let mut end: u64 = base.wrapping_add(size).wrapping_sub(1);
    unsafe {
        memblock_dbg!(
            c"%s: [%pa-%pa] nid=%d flags=%x %pS\n".as_ptr() as *mut i8,
            c"__memblock_reserve".as_ptr() as *mut i8,
            core::ptr::addr_of_mut!(base),
            core::ptr::addr_of_mut!(end),
            nid,
            flags,
            (__slate_intrinsic_ded315013ea6523(const { 0 }) as u64) as *mut ()
        );
    }
    memblock_add_range(
        unsafe { core::ptr::addr_of_mut!(memblock.reserved) },
        base,
        size,
        nid,
        flags,
    )
}

/// memblock_setclr_flag - set or clear flag for a memory region
/// @type: memblock type to set/clear flag for
/// @base: base address of the region
/// @size: size of the region
/// @set: set or clear the flag
/// @flag: the flag to update
///
/// This function isolates region [@base, @base + @size), and sets/clears flag
///
/// Return: 0 on success, -errno on failure.
fn memblock_setclr_flag(
    r#type: *mut memblock_type,
    base: u64,
    size: u64,
    set: i32,
    flag: i32,
) -> i32 {
    let mut start_rgn: i32 = 0;
    let mut end_rgn: i32 = 0;
    let ret: i32 = memblock_isolate_range(
        r#type,
        base,
        size,
        &mut start_rgn,
        &mut end_rgn,
    );
    if ret != 0 {
        return ret;
    }
    let mut i: i32 = start_rgn;
    while i < end_rgn {
        let r: *mut memblock_region = unsafe { (*r#type).regions.offset(i as isize) };
        if set != 0 {
            unsafe {
                (*r).flags |= flag as u32;
            }
        } else {
            unsafe {
                (*r).flags &= !flag as u32;
            }
        }
        i += 1;
    }
    memblock_merge_regions(r#type, start_rgn as u64, end_rgn as u64);
    0
}

/// memblock_mark_hotplug - Mark hotpluggable memory with flag MEMBLOCK_HOTPLUG.
/// @base: the base phys addr of the region
/// @size: the size of the region
///
/// Return: 0 on success, -errno on failure.
fn memblock_mark_hotplug(base: u64, size: u64) -> i32 {
    memblock_setclr_flag(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
        size,
        1i32,
        MEMBLOCK_HOTPLUG as i32,
    )
}

/// memblock_clear_hotplug - Clear flag MEMBLOCK_HOTPLUG for a specified region.
/// @base: the base phys addr of the region
/// @size: the size of the region
///
/// Return: 0 on success, -errno on failure.
fn memblock_clear_hotplug(base: u64, size: u64) -> i32 {
    memblock_setclr_flag(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
        size,
        0i32,
        MEMBLOCK_HOTPLUG as i32,
    )
}

/// memblock_mark_mirror - Mark mirrored memory with flag MEMBLOCK_MIRROR.
/// @base: the base phys addr of the region
/// @size: the size of the region
///
/// Return: 0 on success, -errno on failure.
fn memblock_mark_mirror(base: u64, size: u64) -> i32 {
    if !unsafe { mirrored_kernelcore } {
        return 0;
    }
    unsafe {
        system_has_some_mirror = true;
    }
    memblock_setclr_flag(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
        size,
        1i32,
        MEMBLOCK_MIRROR as i32,
    )
}

/// memblock_mark_nomap - Mark a memory region with flag MEMBLOCK_NOMAP.
/// @base: the base phys addr of the region
/// @size: the size of the region
///
/// The memory regions marked with %MEMBLOCK_NOMAP will not be added to the
/// direct mapping of the physical memory. These regions will still be
/// covered by the memory map. The struct page representing NOMAP memory
/// frames in the memory map will be PageReserved()
///
/// Note: if the memory being marked %MEMBLOCK_NOMAP was allocated from
/// memblock, the caller must inform kmemleak to ignore that memory
///
/// Return: 0 on success, -errno on failure.
fn memblock_mark_nomap(base: u64, size: u64) -> i32 {
    memblock_setclr_flag(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
        size,
        1i32,
        MEMBLOCK_NOMAP as i32,
    )
}

/// memblock_clear_nomap - Clear flag MEMBLOCK_NOMAP for a specified region.
/// @base: the base phys addr of the region
/// @size: the size of the region
///
/// Return: 0 on success, -errno on failure.
fn memblock_clear_nomap(base: u64, size: u64) -> i32 {
    memblock_setclr_flag(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
        size,
        0i32,
        MEMBLOCK_NOMAP as i32,
    )
}

/// memblock_reserved_mark_noinit - Mark a reserved memory region with flag
/// MEMBLOCK_RSRV_NOINIT
///
/// @base: the base phys addr of the region
/// @size: the size of the region
///
/// The struct pages for the reserved regions marked %MEMBLOCK_RSRV_NOINIT will
/// not be fully initialized to allow the caller optimize their initialization.
///
/// When %CONFIG_DEFERRED_STRUCT_PAGE_INIT is enabled, setting this flag
/// completely bypasses the initialization of struct pages for such region.
///
/// When %CONFIG_DEFERRED_STRUCT_PAGE_INIT is disabled, struct pages in this
/// region will be initialized with default values but won't be marked as
/// reserved.
///
/// Return: 0 on success, -errno on failure.
fn memblock_reserved_mark_noinit(base: u64, size: u64) -> i32 {
    memblock_setclr_flag(
        unsafe { core::ptr::addr_of_mut!(memblock.reserved) },
        base,
        size,
        1i32,
        MEMBLOCK_RSRV_NOINIT as i32,
    )
}

/// memblock_reserved_mark_kern - Mark a reserved memory region with flag
/// MEMBLOCK_RSRV_KERN
///
/// @base: the base phys addr of the region
/// @size: the size of the region
///
/// Return: 0 on success, -errno on failure.
fn memblock_reserved_mark_kern(base: u64, size: u64) -> i32 {
    memblock_setclr_flag(
        unsafe { core::ptr::addr_of_mut!(memblock.reserved) },
        base,
        size,
        1i32,
        MEMBLOCK_RSRV_KERN as i32,
    )
}

/// memblock_mark_kho_scratch - Mark a memory region as MEMBLOCK_KHO_SCRATCH.
/// @base: the base phys addr of the region
/// @size: the size of the region
///
/// Only memory regions marked with %MEMBLOCK_KHO_SCRATCH will be considered
/// for allocations during early boot with kexec handover.
///
/// Return: 0 on success, -errno on failure.
fn memblock_mark_kho_scratch(base: u64, size: u64) -> i32 {
    memblock_setclr_flag(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
        size,
        1i32,
        MEMBLOCK_KHO_SCRATCH as i32,
    )
}

/// memblock_clear_kho_scratch - Clear MEMBLOCK_KHO_SCRATCH flag for a
/// specified region.
/// @base: the base phys addr of the region
/// @size: the size of the region
///
/// Return: 0 on success, -errno on failure.
fn memblock_clear_kho_scratch(base: u64, size: u64) -> i32 {
    memblock_setclr_flag(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
        size,
        0i32,
        MEMBLOCK_KHO_SCRATCH as i32,
    )
}

fn should_skip_region(
    r#type: *mut memblock_type,
    m: *mut memblock_region,
    nid: i32,
    flags: i32,
) -> bool {
    let m_nid: i32 = memblock_get_region_node(m as *const memblock_region);
    // we never skip regions when iterating memblock.reserved or physmem
    if r#type != unsafe { memblock_memory } {
        return false;
    }
    // only memory regions are associated with nodes, check it
    if numa_valid_node(nid) && nid != m_nid {
        return true;
    }
    // skip hotpluggable memory regions if needed
    if movable_node_is_enabled() && memblock_is_hotpluggable(m)
        && flags & (MEMBLOCK_HOTPLUG as i32) == 0 {
        return true;
    }
    // if we want mirror memory skip non-mirror memory regions
    if flags & (MEMBLOCK_MIRROR as i32) != 0 && !memblock_is_mirror(m) {
        return true;
    }
    // skip nomap memory unless we were asked for it explicitly
    if flags & (MEMBLOCK_NOMAP as i32) == 0 && memblock_is_nomap(m) {
        return true;
    }
    // skip driver-managed memory unless we were asked for it explicitly
    if flags & (MEMBLOCK_DRIVER_MANAGED as i32) == 0 && memblock_is_driver_managed(m) {
        return true;
    }
    // In early alloc during kexec handover, we can only consider
    // MEMBLOCK_KHO_SCRATCH regions for the allocations
    if flags & (MEMBLOCK_KHO_SCRATCH as i32) != 0 && !memblock_is_kho_scratch(m) {
        return true;
    }
    false
}

/// __next_mem_range - next function for for_each_free_mem_range() etc.
/// @idx: pointer to u64 loop variable
/// @nid: node selector, %NUMA_NO_NODE for all nodes
/// @flags: pick from blocks based on memory attributes
/// @type_a: pointer to memblock_type from where the range is taken
/// @type_b: pointer to memblock_type which excludes memory from being taken
/// @out_start: ptr to phys_addr_t for start address of the range, can be %NULL
/// @out_end: ptr to phys_addr_t for end address of the range, can be %NULL
/// @out_nid: ptr to int for nid of the range, can be %NULL
///
/// Find the first area from *@idx which matches @nid, fill the out
/// parameters, and update *@idx for the next iteration.  The lower 32bit of
/// *@idx contains index into type_a and the upper 32bit indexes the
/// areas before each region in type_b.	For example, if type_b regions
/// look like the following,
///
/// 	0:[0-16), 1:[32-48), 2:[128-130)
///
/// The upper 32bit indexes the following regions.
///
/// 	0:[0-0), 1:[16-32), 2:[48-128), 3:[130-MAX)
///
/// As both region arrays are sorted, the function advances the two indices
/// in lockstep and returns each intersection.
fn __next_mem_range(
    idx: &mut u64,
    nid: i32,
    flags: u32,
    type_a: *mut memblock_type,
    type_b: *mut memblock_type,
    out_start: &mut u64,
    out_end: &mut u64,
    out_nid: Option<&mut i32>,
) {
    let mut out_nid = out_nid;
    let mut idx_a: i32 = (*idx & 0xffffffff) as i32;
    let mut idx_b: i32 = (*idx >> 32i32) as i32;
    while (idx_a as u64) < unsafe { (*type_a).cnt } {
        let m: *mut memblock_region = unsafe {
            (*type_a).regions.offset(idx_a as isize)
        };
        let m_start: u64 = unsafe { (*m).base };
        let m_end: u64 = unsafe { (*m).base.wrapping_add((*m).size) };
        let m_nid: i32 = memblock_get_region_node(m as *const memblock_region);
        if !should_skip_region(type_a, m, nid, flags as i32) {
            if type_b.is_null() {
                if true {
                    *out_start = m_start;
                }
                if true {
                    *out_end = m_end;
                }
                if let Some(out_nid) = out_nid.as_deref_mut() {
                    *out_nid = m_nid;
                }
                idx_a += 1;
                *idx = ((idx_a as u32) as u64) | (idx_b as u64) << 32i32;
                return;
            }
            // scan areas before each reservation
            while (idx_b as u64) < unsafe { (*type_b).cnt.wrapping_add(1) } {
                let r: *mut memblock_region = unsafe {
                    (*type_b).regions.offset(idx_b as isize)
                };
                let r_start: u64 = if idx_b != 0 {
                    unsafe {
                        (*r.offset(-1 as isize)).base
                            .wrapping_add((*r.offset(-1 as isize)).size)
                    }
                } else {
                    0
                };
                let r_end: u64 = if (idx_b as u64) < unsafe { (*type_b).cnt } {
                    unsafe { (*r).base }
                } else {
                    PHYS_ADDR_MAX
                };
                // if idx_b advanced past idx_a,
                // break out to advance idx_a
                if r_start >= m_end {
                    break;
                }
                // if the two regions intersect, we're done
                if m_start < r_end {
                    if true {
                        *out_start = max!(m_start, r_start);
                    }
                    if true {
                        *out_end = min!(m_end, r_end);
                    }
                    if let Some(out_nid) = out_nid.as_deref_mut() {
                        *out_nid = m_nid;
                    }
                    // The region which ends first is
                    // advanced for the next iteration.
                    if m_end <= r_end {
                        idx_a += 1;
                    } else {
                        idx_b += 1;
                    }
                    *idx = ((idx_a as u32) as u64) | (idx_b as u64) << 32i32;
                    return;
                }
                idx_b += 1;
            }
        }
        idx_a += 1;
    }
    // signal end of iteration
    *idx = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
}

/// __next_mem_range_rev - generic next function for for_each_*_range_rev()
///
/// @idx: pointer to u64 loop variable
/// @nid: node selector, %NUMA_NO_NODE for all nodes
/// @flags: pick from blocks based on memory attributes
/// @type_a: pointer to memblock_type from where the range is taken
/// @type_b: pointer to memblock_type which excludes memory from being taken
/// @out_start: ptr to phys_addr_t for start address of the range, can be %NULL
/// @out_end: ptr to phys_addr_t for end address of the range, can be %NULL
/// @out_nid: ptr to int for nid of the range, can be %NULL
///
/// Finds the next range from type_a which is not marked as unsuitable
/// in type_b.
///
/// Reverse of __next_mem_range().
fn __next_mem_range_rev(
    idx: &mut u64,
    nid: i32,
    flags: u32,
    type_a: *mut memblock_type,
    type_b: *mut memblock_type,
    out_start: &mut u64,
    out_end: &mut u64,
    out_nid: Option<&mut i32>,
) {
    let mut out_nid = out_nid;
    let mut idx_a: i32 = (*idx & 0xffffffff) as i32;
    let mut idx_b: i32 = (*idx >> 32i32) as i32;
    if *idx == (9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) as u64) {
        idx_a = unsafe { (*type_a).cnt.wrapping_sub(1) as i32 };
        if !type_b.is_null() {
            idx_b = unsafe { (*type_b).cnt as i32 };
        } else {
            idx_b = 0;
        }
    }
    while idx_a >= 0 {
        let m: *mut memblock_region = unsafe {
            (*type_a).regions.offset(idx_a as isize)
        };
        let m_start: u64 = unsafe { (*m).base };
        let m_end: u64 = unsafe { (*m).base.wrapping_add((*m).size) };
        let m_nid: i32 = memblock_get_region_node(m as *const memblock_region);
        if !should_skip_region(type_a, m, nid, flags as i32) {
            if type_b.is_null() {
                if true {
                    *out_start = m_start;
                }
                if true {
                    *out_end = m_end;
                }
                if let Some(out_nid) = out_nid.as_deref_mut() {
                    *out_nid = m_nid;
                }
                idx_a -= 1;
                *idx = ((idx_a as u32) as u64) | (idx_b as u64) << 32i32;
                return;
            }
            // scan areas before each reservation
            while idx_b >= 0 {
                let r: *mut memblock_region = unsafe {
                    (*type_b).regions.offset(idx_b as isize)
                };
                let r_start: u64 = if idx_b != 0 {
                    unsafe {
                        (*r.offset(-1 as isize)).base
                            .wrapping_add((*r.offset(-1 as isize)).size)
                    }
                } else {
                    0
                };
                let r_end: u64 = if (idx_b as u64) < unsafe { (*type_b).cnt } {
                    unsafe { (*r).base }
                } else {
                    PHYS_ADDR_MAX
                };
                // if idx_b advanced past idx_a,
                // break out to advance idx_a
                if r_end <= m_start {
                    break;
                }
                // if the two regions intersect, we're done
                if m_end > r_start {
                    if true {
                        *out_start = max!(m_start, r_start);
                    }
                    if true {
                        *out_end = min!(m_end, r_end);
                    }
                    if let Some(out_nid) = out_nid.as_deref_mut() {
                        *out_nid = m_nid;
                    }
                    if m_start >= r_start {
                        idx_a -= 1;
                    } else {
                        idx_b -= 1;
                    }
                    *idx = ((idx_a as u32) as u64) | (idx_b as u64) << 32i32;
                    return;
                }
                idx_b -= 1;
            }
        }
        idx_a -= 1;
    }
    // signal end of iteration
    *idx = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
}

/// Common iterator interface used to define for_each_mem_pfn_range().
fn __next_mem_pfn_range(
    idx: &mut i32,
    nid: i32,
    out_start_pfn: &mut u64,
    out_end_pfn: &mut u64,
    out_nid: Option<&mut i32>,
) {
    let mut out_nid = out_nid;
    let r#type: *mut memblock_type = unsafe { core::ptr::addr_of_mut!(memblock.memory) };
    let mut r: *mut memblock_region = core::ptr::null_mut();
    let mut r_nid: i32 = 0;
    loop {
        let __v1: i32 = *idx + 1;
        *idx = __v1;
        if (__v1 as u64) >= unsafe { (*r#type).cnt } {
            break;
        }
        r = unsafe { (*r#type).regions.offset(*idx as isize) };
        r_nid = memblock_get_region_node(r as *const memblock_region);
        if unsafe {
            PFN_UP!((*r).base) >= PFN_DOWN!((*r).base.wrapping_add((*r).size))
        } {
            continue;
        }
        if !numa_valid_node(nid) || nid == r_nid {
            break;
        }
    }
    if (*idx as u64) >= unsafe { (*r#type).cnt } {
        *idx = -1;
        return;
    }
    if true {
        *out_start_pfn = unsafe { PFN_UP!((*r).base) };
    }
    if true {
        *out_end_pfn = unsafe { PFN_DOWN!((*r).base.wrapping_add((*r).size)) };
    }
    if let Some(out_nid) = out_nid.as_deref_mut() {
        *out_nid = r_nid;
    }
}

/// memblock_set_node - set node ID on memblock regions
/// @base: base of area to set node ID for
/// @size: size of area to set node ID for
/// @type: memblock type to set node ID for
/// @nid: node ID to set
///
/// Set the nid of memblock @type regions in [@base, @base + @size) to @nid.
/// Regions which cross the area boundaries are split as necessary.
///
/// Return:
/// 0 on success, -errno on failure.
fn memblock_set_node(base: u64, size: u64, r#type: *mut memblock_type, nid: i32) -> i32 {
    0
}

fn memblock_prep_allocation(start: u64, size: u64, kmemleak_trace: bool) {
    // Skip kmemleak for those places like kasan_init() and
    // early_pgtable_alloc() due to high volume.
    if kmemleak_trace {
        kmemleak_alloc_phys(start, size, 0u32);
    }
    // Memblock allocated blocks are never reported as
    // leaks. This is because many of these blocks are
    // only referred via the physical address which is
    // not looked up by kmemleak.
    // Some Virtual Machine platforms, such as Intel TDX or AMD SEV-SNP,
    // require memory to be accepted before it can be used by the
    // guest.
    //
    // Accept the memory of the allocated buffer.
    accept_memory(start, size);
}

/// memblock_alloc_range_nid - allocate boot memory block
/// @size: size of memory block to be allocated in bytes
/// @align: alignment of the region and block's size
/// @start: the lower bound of the memory region to allocate (phys address)
/// @end: the upper bound of the memory region to allocate (phys address)
/// @nid: nid of the free area to find, %NUMA_NO_NODE for any node
/// @exact_nid: control the allocation fall back to other nodes
///
/// The allocation is performed from memory region limited by
/// memblock.current_limit if @end == %MEMBLOCK_ALLOC_ACCESSIBLE.
///
/// If the specified node can not hold the requested memory and @exact_nid
/// is false, the allocation falls back to any node in the system.
///
/// For systems with memory mirroring, the allocation is attempted first
/// from the regions with mirroring enabled and then retried from any
/// memory region.
///
/// In addition, function using kmemleak_alloc_phys for allocated boot
/// memory block, it is never reported as leaks.
///
/// Return:
/// Physical address of allocated memory block on success, %0 on failure.
fn memblock_alloc_range_nid(
    mut size: u64,
    mut align: u64,
    start: u64,
    end: u64,
    nid: i32,
    exact_nid: bool,
) -> u64 {
    let mut flags: u32 = choose_memblock_flags();
    let mut found: u64 = 0;
    // Detect any accidental use of these APIs after slab is ready, as at
    // this moment memblock may be deinitialized already and its
    // internal data may be destroyed (after execution of memblock_free_all)
    let mut __v0: i64;
    let __ret_warn_once: i32 = slab_is_available() as i32;
    if unlikely__2!(__ret_warn_once != 0 && !((unsafe { __warned }) != 0)) != 0 {
        unsafe {
            __warned = 1;
        }
        WARN_ON__3!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        let vaddr: *mut () = kzalloc_node!(size, GFP_NOWAIT!());
        return if !vaddr.is_null() { virt_to_phys(vaddr) } else { 0 };
    }
    if align == 0 {
        // Can't use WARNs this early in boot on powerpc
        dump_stack();
        align = SMP_CACHE_BYTES as u64;
    }
    '__slate_break_2: {
        loop {
            found = memblock_find_in_range_node(size, align, start, end, nid, flags);
            if found != 0
                && __memblock_reserve(found, size, nid, MEMBLOCK_RSRV_KERN) == 0 {
                break '__slate_break_2;
            }
            if numa_valid_node(nid) && !exact_nid {
                found = memblock_find_in_range_node(
                    size,
                    align,
                    start,
                    end,
                    NUMA_NO_NODE,
                    flags,
                );
                if found != 0 && memblock_reserve_kern(found, size) == 0 {
                    break '__slate_break_2;
                }
            }
            if flags & MEMBLOCK_MIRROR != 0 {
                flags &= !(MEMBLOCK_MIRROR as i32) as u32;
                pr_warn_ratelimited!(
                    c"Could not allocate %pap bytes of mirrored memory\n".as_ptr()
                        as *mut i8,
                    core::ptr::addr_of_mut!(size)
                );
                continue;
            }
            break;
        }
        return 0;
    }
    memblock_prep_allocation(found, size, end != (MEMBLOCK_ALLOC_NOLEAKTRACE as u64));
    found
}

static mut __warned: i32 = unsafe { core::mem::zeroed() };

/// memblock_phys_alloc_range - allocate a memory block inside specified range
/// @size: size of memory block to be allocated in bytes
/// @align: alignment of the region and block's size
/// @start: the lower bound of the memory region to allocate (physical address)
/// @end: the upper bound of the memory region to allocate (physical address)
///
/// Allocate @size bytes in the between @start and @end.
///
/// Return: physical address of the allocated memory block on success,
/// %0 on failure.
fn memblock_phys_alloc_range(
    size: u64,
    align: u64,
    mut start: u64,
    mut end: u64,
) -> u64 {
    unsafe {
        memblock_dbg!(
            c"%s: %llu bytes align=0x%llx from=%pa max_addr=%pa %pS\n".as_ptr()
                as *mut i8,
            c"memblock_phys_alloc_range".as_ptr() as *mut i8,
            size as u64,
            align as u64,
            core::ptr::addr_of_mut!(start),
            core::ptr::addr_of_mut!(end),
            (__slate_intrinsic_ded315013ea6523(const { 0 }) as u64) as *mut ()
        );
    }
    memblock_alloc_range_nid(size, align, start, end, NUMA_NO_NODE, false)
}

/// memblock_phys_alloc_try_nid - allocate a memory block from specified NUMA node
/// @size: size of memory block to be allocated in bytes
/// @align: alignment of the region and block's size
/// @nid: nid of the free area to find, %NUMA_NO_NODE for any node
///
/// Allocates memory block from the specified NUMA node. If the node
/// has no available memory, attempts to allocated from any node in the
/// system.
///
/// Return: physical address of the allocated memory block on success,
/// %0 on failure.
fn memblock_phys_alloc_try_nid(size: u64, align: u64, nid: i32) -> u64 {
    memblock_alloc_range_nid(
        size,
        align,
        0u64,
        MEMBLOCK_ALLOC_ACCESSIBLE as u64,
        nid,
        false,
    )
}

/// memblock_alloc_internal - allocate boot memory block
/// @size: size of memory block to be allocated in bytes
/// @align: alignment of the region and block's size
/// @min_addr: the lower bound of the memory region to allocate (phys address)
/// @max_addr: the upper bound of the memory region to allocate (phys address)
/// @nid: nid of the free area to find, %NUMA_NO_NODE for any node
/// @exact_nid: control the allocation fall back to other nodes
///
/// Allocates memory block using memblock_alloc_range_nid() and
/// converts the returned physical address to virtual.
///
/// The @min_addr limit is dropped if it can not be satisfied and the allocation
/// will fall back to memory below @min_addr. Other constraints, such
/// as node and mirrored memory will be handled again in
/// memblock_alloc_range_nid().
///
/// Return:
/// Virtual address of allocated memory block on success, NULL on failure.
fn memblock_alloc_internal(
    size: u64,
    align: u64,
    min_addr: u64,
    mut max_addr: u64,
    nid: i32,
    exact_nid: bool,
) -> *mut () {
    if max_addr > unsafe { memblock.current_limit } {
        max_addr = unsafe { memblock.current_limit };
    }
    let mut alloc: u64 = memblock_alloc_range_nid(
        size,
        align,
        min_addr,
        max_addr,
        nid,
        exact_nid,
    );
    // retry allocation without lower limit
    if alloc == 0 && min_addr != 0 {
        alloc = memblock_alloc_range_nid(size, align, 0u64, max_addr, nid, exact_nid);
    }
    if alloc == 0 {
        return core::ptr::null_mut::<()>();
    }
    phys_to_virt(alloc)
}

/// memblock_alloc_exact_nid_raw - allocate boot memory block on the exact node
/// without zeroing memory
/// @size: size of memory block to be allocated in bytes
/// @align: alignment of the region and block's size
/// @min_addr: the lower bound of the memory region from where the allocation
/// 	  is preferred (phys address)
/// @max_addr: the upper bound of the memory region from where the allocation
/// 	      is preferred (phys address), or %MEMBLOCK_ALLOC_ACCESSIBLE to
/// 	      allocate only from memory limited by memblock.current_limit value
/// @nid: nid of the free area to find, %NUMA_NO_NODE for any node
///
/// Public function, provides additional debug information (including caller
/// info), if enabled. Does not zero allocated memory.
///
/// Return:
/// Virtual address of allocated memory block on success, NULL on failure.
pub fn memblock_alloc_exact_nid_raw(
    size: u64,
    align: u64,
    mut min_addr: u64,
    mut max_addr: u64,
    nid: i32,
) -> *mut () {
    unsafe {
        memblock_dbg!(
            c"%s: %llu bytes align=0x%llx nid=%d from=%pa max_addr=%pa %pS\n".as_ptr()
                as *mut i8,
            c"memblock_alloc_exact_nid_raw".as_ptr() as *mut i8,
            size as u64,
            align as u64,
            nid,
            core::ptr::addr_of_mut!(min_addr),
            core::ptr::addr_of_mut!(max_addr),
            (__slate_intrinsic_ded315013ea6523(const { 0 }) as u64) as *mut ()
        );
    }
    memblock_alloc_internal(size, align, min_addr, max_addr, nid, true)
}

/// memblock_alloc_try_nid_raw - allocate boot memory block without zeroing
/// memory and without panicking
/// @size: size of memory block to be allocated in bytes
/// @align: alignment of the region and block's size
/// @min_addr: the lower bound of the memory region from where the allocation
/// 	  is preferred (phys address)
/// @max_addr: the upper bound of the memory region from where the allocation
/// 	      is preferred (phys address), or %MEMBLOCK_ALLOC_ACCESSIBLE to
/// 	      allocate only from memory limited by memblock.current_limit value
/// @nid: nid of the free area to find, %NUMA_NO_NODE for any node
///
/// Public function, provides additional debug information (including caller
/// info), if enabled. Does not zero allocated memory, does not panic if request
/// cannot be satisfied.
///
/// Return:
/// Virtual address of allocated memory block on success, NULL on failure.
pub fn memblock_alloc_try_nid_raw(
    size: u64,
    align: u64,
    mut min_addr: u64,
    mut max_addr: u64,
    nid: i32,
) -> *mut () {
    unsafe {
        memblock_dbg!(
            c"%s: %llu bytes align=0x%llx nid=%d from=%pa max_addr=%pa %pS\n".as_ptr()
                as *mut i8,
            c"memblock_alloc_try_nid_raw".as_ptr() as *mut i8,
            size as u64,
            align as u64,
            nid,
            core::ptr::addr_of_mut!(min_addr),
            core::ptr::addr_of_mut!(max_addr),
            (__slate_intrinsic_ded315013ea6523(const { 0 }) as u64) as *mut ()
        );
    }
    memblock_alloc_internal(size, align, min_addr, max_addr, nid, false)
}

/// memblock_alloc_hugetlb - allocate boot memory for HugeTLB pages
/// @size:      size of the memory to be allocated in bytes
/// @nid:       nid of the free memory to find, %NUMA_NO_NODE for any node
/// @exact_nid: only allocate from the specified nid. If %false, the specified
///             nid is tried first, and then all nodes are tried as fallback.
///
/// HugeTLB pages are always aligned by their size, so the alignment matches
/// @size. Since the memory is for userspace, mirrored memory is not used. The
/// memory is not zeroed. Does not panic if request cannot be satisfied.
///
/// Return:
/// Virtual address of allocated memory block on success, %NULL on failure.
fn memblock_alloc_hugetlb(size: u64, mut nid: i32, exact_nid: bool) -> *mut () {
    let mut flags: u32 = choose_memblock_flags();
    let mut addr: u64 = 0;
    let mut start: u64 = 0;
    let mut end: u64 = MEMBLOCK_ALLOC_ACCESSIBLE as u64;
    unsafe {
        memblock_dbg!(
            c"%s: %llu bytes, nid=%d, exact_nid=%d %pS\n".as_ptr() as *mut i8,
            c"memblock_alloc_hugetlb".as_ptr() as *mut i8,
            size as u64,
            nid,
            exact_nid as i32,
            (__slate_intrinsic_ded315013ea6523(const { 0 }) as u64) as *mut ()
        );
    }
    // Don't waste mirrored memory on HugeTLB pages.
    flags &= !(MEMBLOCK_MIRROR as i32) as u32;
    loop {
        addr = memblock_find_in_range_node(
            size,
            size,
            start,
            end,
            nid,
            flags,
        ); // HugeTLB pages are always aligned by their size.
        if addr == 0 {
            // Try all nodes if allowed.
            if numa_valid_node(nid) && !exact_nid {
                nid = NUMA_NO_NODE;
                // If a previous candidate overlapped with KHO scratch, it would
                // update start or end. Now that the search is opening to all
                // nodes, reset them.
                start = 0;
                end = MEMBLOCK_ALLOC_ACCESSIBLE as u64;
                continue;
            }
            // Found nothing... :-(
            return core::ptr::null_mut::<()>();
        }
        if kho_scratch_overlap(addr, size) {
            if memblock_bottom_up() {
                start = addr.wrapping_add(size);
            } else {
                end = addr;
            }
            continue;
        }
        break;
    }
    // HugeTLB pages can be preserved with KHO and no preserved memory can
    // be in scratch. So retry if found address overlaps with scratch.
    //
    // Scratch areas are normally not very large, so this shouldn't take too
    // many retries.
    if __memblock_reserve(
        addr,
        size,
        nid,
        ((MEMBLOCK_RSRV_KERN as i32) | (MEMBLOCK_RSRV_HUGETLB as i32)) as u32,
    ) != 0 {
        return core::ptr::null_mut::<()>();
    }
    memblock_prep_allocation(addr, size, true);
    phys_to_virt(addr)
}

/// memblock_alloc_try_nid - allocate boot memory block
/// @size: size of memory block to be allocated in bytes
/// @align: alignment of the region and block's size
/// @min_addr: the lower bound of the memory region from where the allocation
/// 	  is preferred (phys address)
/// @max_addr: the upper bound of the memory region from where the allocation
/// 	      is preferred (phys address), or %MEMBLOCK_ALLOC_ACCESSIBLE to
/// 	      allocate only from memory limited by memblock.current_limit value
/// @nid: nid of the free area to find, %NUMA_NO_NODE for any node
///
/// Public function, provides additional debug information (including caller
/// info), if enabled. This function zeroes the allocated memory.
///
/// Return:
/// Virtual address of allocated memory block on success, NULL on failure.
pub fn memblock_alloc_try_nid(
    size: u64,
    align: u64,
    mut min_addr: u64,
    mut max_addr: u64,
    nid: i32,
) -> *mut () {
    unsafe {
        memblock_dbg!(
            c"%s: %llu bytes align=0x%llx nid=%d from=%pa max_addr=%pa %pS\n".as_ptr()
                as *mut i8,
            c"memblock_alloc_try_nid".as_ptr() as *mut i8,
            size as u64,
            align as u64,
            nid,
            core::ptr::addr_of_mut!(min_addr),
            core::ptr::addr_of_mut!(max_addr),
            (__slate_intrinsic_ded315013ea6523(const { 0 }) as u64) as *mut ()
        );
    }
    let ptr: *mut () = memblock_alloc_internal(
        size,
        align,
        min_addr,
        max_addr,
        nid,
        false,
    );
    if !ptr.is_null() {
        unsafe { core::ptr::write_bytes(ptr as *mut u8, 0u8, size as usize) };
    }
    ptr
}

/// __memblock_alloc_or_panic - Try to allocate memory and panic on failure
/// @size: size of memory block to be allocated in bytes
/// @align: alignment of the region and block's size
/// @func: caller func name
///
/// This function attempts to allocate memory using memblock_alloc,
/// and in case of failure, it calls panic with the formatted message.
/// This function should not be used directly, please use the macro memblock_alloc_or_panic.
fn __memblock_alloc_or_panic(mut size: u64, align: u64, func: *const i8) -> *mut () {
    let addr: *mut () = memblock_alloc(size, align);
    if unlikely__2!(addr.is_null()) != 0 {
        unsafe {
            panic(
                c"%s: Failed to allocate %pap bytes\n".as_ptr(),
                func,
                core::ptr::addr_of_mut!(size),
            )
        };
    }
    addr
}

// Remaining API functions
fn memblock_phys_mem_size() -> u64 {
    unsafe { memblock.memory.total_size }
}

fn memblock_reserved_size() -> u64 {
    unsafe { memblock.reserved.total_size }
}

fn memblock_reserved_hugetlb_size(limit: u64, nid: i32) -> u64 {
    let mut total: u64 = 0;
    let mut r: *mut memblock_region = unsafe { memblock.reserved.regions };
    while r < unsafe { memblock.reserved.regions.add(memblock.reserved.cnt as usize) } {
        let mut size: u64 = unsafe { (*r).size };
        if (unsafe { (*r).base }) > limit {
            break;
        }
        if (unsafe { (*r).base.wrapping_add((*r).size) }) > limit {
            size = limit.wrapping_sub(unsafe { (*r).base });
        }
        if nid == memblock_get_region_node(r as *const memblock_region)
            || !numa_valid_node(nid) {
            if (unsafe { (*r).flags }) & MEMBLOCK_RSRV_HUGETLB != 0 {
                total = total.wrapping_add(size);
            }
        }
        r = unsafe { r.add(1) };
    }
    total
}

fn memblock_reserved_kern_size(limit: u64, nid: i32) -> u64 {
    let mut total: u64 = 0;
    let mut r: *mut memblock_region = unsafe { memblock.reserved.regions };
    while r < unsafe { memblock.reserved.regions.add(memblock.reserved.cnt as usize) } {
        let mut size: u64 = unsafe { (*r).size };
        if (unsafe { (*r).base }) > limit {
            break;
        }
        if (unsafe { (*r).base.wrapping_add((*r).size) }) > limit {
            size = limit.wrapping_sub(unsafe { (*r).base });
        }
        if nid == memblock_get_region_node(r as *const memblock_region)
            || !numa_valid_node(nid) {
            if (unsafe { (*r).flags }) & MEMBLOCK_RSRV_KERN != 0 {
                total = total.wrapping_add(size);
            }
        }
        r = unsafe { r.add(1) };
    }
    total
}

/// memblock_estimated_nr_free_pages - return estimated number of free pages
/// from memblock point of view
///
/// During bootup, subsystems might need a rough estimate of the number of free
/// pages in the whole system, before precise numbers are available from the
/// buddy. Especially with CONFIG_DEFERRED_STRUCT_PAGE_INIT, the numbers
/// obtained from the buddy might be very imprecise during bootup.
///
/// Return:
/// An estimated number of free pages from memblock point of view.
fn memblock_estimated_nr_free_pages() -> u64 {
    PHYS_PFN!(
        memblock_phys_mem_size()
            .wrapping_sub(
                memblock_reserved_kern_size(MEMBLOCK_ALLOC_ANYWHERE, NUMA_NO_NODE),
            )
    )
}

/// lowest address
pub fn memblock_start_of_DRAM() -> u64 {
    unsafe { (*memblock.memory.regions.add(0)).base }
}

pub fn memblock_end_of_DRAM() -> u64 {
    let idx: i32 = unsafe { memblock.memory.cnt.wrapping_sub(1) as i32 };
    unsafe {
        (*memblock.memory.regions.offset(idx as isize)).base
            .wrapping_add((*memblock.memory.regions.offset(idx as isize)).size)
    }
}

fn __find_max_addr(mut limit: u64) -> u64 {
    let mut max_addr: u64 = PHYS_ADDR_MAX;
    // translate the memory @limit size into the max address within one of
    // the memory memblock regions, if the @limit exceeds the total size
    // of those regions, max_addr will keep original value PHYS_ADDR_MAX
    let mut r: *mut memblock_region = unsafe { memblock.memory.regions };
    while r < unsafe { memblock.memory.regions.add(memblock.memory.cnt as usize) } {
        if limit <= unsafe { (*r).size } {
            max_addr = unsafe { (*r).base.wrapping_add(limit) };
            break;
        }
        limit = limit.wrapping_sub(unsafe { (*r).size });
        r = unsafe { r.add(1) };
    }
    max_addr
}

fn memblock_enforce_memory_limit(limit: u64) {
    if limit == 0 {
        return;
    }
    let max_addr: u64 = __find_max_addr(limit);
    // @limit exceeds the total size of the memory, do nothing
    if max_addr == PHYS_ADDR_MAX {
        return;
    }
    // truncate both memory and reserved regions
    memblock_remove_range(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        max_addr,
        PHYS_ADDR_MAX,
    );
    memblock_remove_range(
        unsafe { core::ptr::addr_of_mut!(memblock.reserved) },
        max_addr,
        PHYS_ADDR_MAX,
    );
}

fn memblock_cap_memory_range(base: u64, size: u64) {
    let mut start_rgn: i32 = 0;
    let mut end_rgn: i32 = 0;
    if size == 0 {
        return;
    }
    if (unsafe { (*memblock_memory).total_size }) == 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"%s: No memory registered yet\n".as_ptr(),
                c"memblock_cap_memory_range".as_ptr() as *mut i8,
            )
        };
        slate_support::__slate_flush_stdout();
        return;
    }
    let ret: i32 = memblock_isolate_range(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
        size,
        &mut start_rgn,
        &mut end_rgn,
    );
    if ret != 0 {
        return;
    }
    // remove all the MAP regions
    let mut i: i32 = unsafe { memblock.memory.cnt.wrapping_sub(1) as i32 };
    while i >= end_rgn {
        if !memblock_is_nomap(unsafe { memblock.memory.regions.offset(i as isize) }) {
            memblock_remove_region(
                unsafe { core::ptr::addr_of_mut!(memblock.memory) },
                i as u64,
            );
        }
        i -= 1;
    }
    i = start_rgn - 1;
    while i >= 0 {
        if !memblock_is_nomap(unsafe { memblock.memory.regions.offset(i as isize) }) {
            memblock_remove_region(
                unsafe { core::ptr::addr_of_mut!(memblock.memory) },
                i as u64,
            );
        }
        i -= 1;
    }
    // truncate the reserved regions
    memblock_remove_range(
        unsafe { core::ptr::addr_of_mut!(memblock.reserved) },
        0u64,
        base,
    );
    memblock_remove_range(
        unsafe { core::ptr::addr_of_mut!(memblock.reserved) },
        base.wrapping_add(size),
        PHYS_ADDR_MAX,
    );
}

fn memblock_mem_limit_remove_map(limit: u64) {
    if limit == 0 {
        return;
    }
    let max_addr: u64 = __find_max_addr(limit);
    // @limit exceeds the total size of the memory, do nothing
    if max_addr == PHYS_ADDR_MAX {
        return;
    }
    memblock_cap_memory_range(0u64, max_addr);
}

fn memblock_search(r#type: *mut memblock_type, addr: u64) -> i32 {
    let mut left: u32 = 0;
    let mut right: u32 = unsafe { (*r#type).cnt as u32 };
    loop {
        let mid: u32 = right.wrapping_add(left) / 2;
        if addr < unsafe { (*(*r#type).regions.add(mid as usize)).base } {
            right = mid;
        } else {
            if addr
                >= unsafe {
                    (*(*r#type).regions.add(mid as usize)).base
                        .wrapping_add((*(*r#type).regions.add(mid as usize)).size)
                } {
                left = mid.wrapping_add(1);
            } else {
                return mid as i32;
            }
        }
        if left >= right {
            break;
        }
    }
    -1
}

fn memblock_is_reserved(addr: u64) -> bool {
    memblock_search(unsafe { core::ptr::addr_of_mut!(memblock.reserved) }, addr) != -1
}

fn memblock_is_memory(addr: u64) -> bool {
    memblock_search(unsafe { core::ptr::addr_of_mut!(memblock.memory) }, addr) != -1
}

fn memblock_is_map_memory(addr: u64) -> bool {
    let i: i32 = memblock_search(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        addr,
    );
    if i == -1 {
        return false;
    }
    !memblock_is_nomap(unsafe { memblock.memory.regions.offset(i as isize) })
}

fn memblock_search_pfn_nid(pfn: u64, start_pfn: &mut u64, end_pfn: &mut u64) -> i32 {
    let r#type: *mut memblock_type = unsafe { core::ptr::addr_of_mut!(memblock.memory) };
    let mid: i32 = memblock_search(r#type, PFN_PHYS!(pfn));
    if mid == -1 {
        return NUMA_NO_NODE;
    }
    *start_pfn = unsafe { PFN_DOWN!((*(*r#type).regions.offset(mid as isize)).base) };
    *end_pfn = unsafe {
        PFN_DOWN!(
            (*(*r#type).regions.offset(mid as isize)).base
                .wrapping_add((*(*r#type).regions.offset(mid as isize)).size)
        )
    };
    memblock_get_region_node(
        unsafe { (*r#type).regions.offset(mid as isize) as *const memblock_region },
    )
}

/// memblock_is_region_memory - check if a region is a subset of memory
/// @base: base of region to check
/// @size: size of region to check
///
/// Check if the region [@base, @base + @size) is a subset of a memory block.
///
/// Return:
/// 0 if false, non-zero if true
fn memblock_is_region_memory(base: u64, mut size: u64) -> bool {
    let idx: i32 = memblock_search(
        unsafe { core::ptr::addr_of_mut!(memblock.memory) },
        base,
    );
    let end: u64 = base.wrapping_add(memblock_cap_size(base, &mut size));
    if idx == -1 {
        return false;
    }
    (unsafe {
        (*memblock.memory.regions.offset(idx as isize)).base
            .wrapping_add((*memblock.memory.regions.offset(idx as isize)).size)
    }) >= end
}

/// memblock_is_region_reserved - check if a region intersects reserved memory
/// @base: base of region to check
/// @size: size of region to check
///
/// Check if the region [@base, @base + @size) intersects a reserved
/// memory block.
///
/// Return:
/// True if they intersect, false if not.
fn memblock_is_region_reserved(base: u64, size: u64) -> bool {
    memblock_overlaps_region(
        unsafe { core::ptr::addr_of_mut!(memblock.reserved) },
        base,
        size,
    )
}

pub fn memblock_trim_memory(align: u64) {
    let mut r: *mut memblock_region = unsafe { memblock.memory.regions };
    while r < unsafe { memblock.memory.regions.add(memblock.memory.cnt as usize) } {
        let orig_start: u64 = unsafe { (*r).base };
        let orig_end: u64 = unsafe { (*r).base.wrapping_add((*r).size) };
        let start: u64 = round_up!(orig_start, align);
        let end: u64 = round_down!(orig_end, align);
        if !(start == orig_start && end == orig_end) {
            if start < end {
                unsafe {
                    (*r).base = start;
                    (*r).size = end.wrapping_sub(start);
                }
            } else {
                unsafe {
                    memblock_remove_region(
                        core::ptr::addr_of_mut!(memblock.memory),
                        (r.offset_from(memblock.memory.regions as *mut memblock_region)
                            as i64) as u64,
                    )
                };
                r = unsafe { r.sub(1) };
            }
        }
        r = unsafe { r.add(1) };
    }
}

fn memblock_set_current_limit(limit: u64) {
    unsafe {
        memblock.current_limit = limit;
    }
}

fn memblock_get_current_limit() -> u64 {
    unsafe { memblock.current_limit }
}

fn memblock_dump(r#type: *mut memblock_type) {
    let mut base: u64 = 0;
    let mut end: u64 = 0;
    let mut size: u64 = 0;
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c" %s.cnt  = 0x%lx\n".as_ptr(),
            (*r#type).name,
            (*r#type).cnt,
        )
    };
    slate_support::__slate_flush_stdout();
    let mut idx: i32 = 0;
    let mut rgn: *mut memblock_region = unsafe { (*r#type).regions.add(0) };
    while (idx as u64) < unsafe { (*r#type).cnt } {
        let mut nid_buf: __SlateAlign16<[i8; 32]> = __SlateAlign16(
            slate_support::__slate_chars(
                b"\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
            ),
        );
        base = unsafe { (*rgn).base };
        size = unsafe { (*rgn).size };
        end = base.wrapping_add(size).wrapping_sub(1);
        let flags: u32 = unsafe { (*rgn).flags };
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c" %s[%#x]\t[%pa-%pa], %pa bytes%s flags: %#x\n".as_ptr(),
                (*r#type).name,
                idx,
                core::ptr::addr_of_mut!(base),
                core::ptr::addr_of_mut!(end),
                core::ptr::addr_of_mut!(size),
                nid_buf.0.as_mut_ptr(),
                flags,
            )
        };
        slate_support::__slate_flush_stdout();
        idx += 1;
        rgn = unsafe { (*r#type).regions.offset(idx as isize) };
    }
}

fn __memblock_dump_all() {
    println!("MEMBLOCK configuration:");
    unsafe {
        slate_support::printf(
            c" memory size = %pa reserved size = %pa\n".as_ptr(),
            core::ptr::addr_of_mut!(memblock.memory.total_size),
            core::ptr::addr_of_mut!(memblock.reserved.total_size),
        )
    };
    slate_support::__slate_flush_stdout();
    memblock_dump(unsafe { core::ptr::addr_of_mut!(memblock.memory) });
    memblock_dump(unsafe { core::ptr::addr_of_mut!(memblock.reserved) });
}

fn memblock_dump_all() {
    if (unsafe { memblock_debug }) != 0 {
        __memblock_dump_all();
    }
}

pub fn memblock_allow_resize() {
    unsafe {
        memblock_can_resize = 1;
    }
}

#[unsafe(link_section = ".text.slate_distinct.memblock.early_memblock")]
extern "C-unwind" fn early_memblock(p: *mut i8) -> i32 {
    if !p.is_null()
        && !unsafe {
            (strstr(
                    p as *const core::ffi::c_char,
                    c"debug".as_ptr() as *const core::ffi::c_char,
                ) as *mut i8)
                .is_null()
        } {
        unsafe {
            memblock_debug = 1;
        }
    }
    0
}

static __setup_str_early_memblock: [i8; 9] = slate_support::__slate_chars(b"memblock\0");

#[unsafe(link_section = ".init.setup")]
static mut __setup_early_memblock: obs_kernel_param = {
    let mut __t0: obs_kernel_param = unsafe { core::mem::zeroed() };
    __t0.str = core::ptr::addr_of!(__setup_str_early_memblock) as *const i8;
    __t0.setup_func = Some(early_memblock);
    __t0.early = 1i32;
    __t0
};

fn free_memmap(start_pfn: u64, end_pfn: u64) {
    // Convert start_pfn/end_pfn to a struct page pointer.
    let start_pg: *mut page = unsafe {
        ((pfn_to_page!(start_pfn.wrapping_sub(1)) as *const u8).add(1) as *mut ())
            as *mut page
    };
    let end_pg: *mut page = unsafe {
        ((pfn_to_page!(end_pfn.wrapping_sub(1)) as *const u8).add(1) as *mut ())
            as *mut page
    };
    // Convert to physical addresses, and round start upwards and end
    // downwards.
    let pg: u64 = PAGE_ALIGN!(start_pg as u64);
    let pgend: u64 = PAGE_ALIGN_DOWN!(end_pg as u64);
    // If there are free pages between these, free the section of the
    // memmap array.
    if pg < pgend {
        memblock_phys_free(pg, pgend.wrapping_sub(pg));
    }
}

/// The mem_map array can get very big.  Free the unused area of the memory map.
fn free_unused_memmap() {
    let mut start: u64 = 0;
    let mut end: u64 = 0;
    let mut prev_end: u64 = 0;
    if IS_ENABLED!() == 0 || IS_ENABLED!() != 0 {
        return;
    }
    // This relies on each bank being in address order.
    // The banks are sorted previously in bootmem_init().
    let mut i: i32 = -1;
    {
        let __t0 = 1i32 << 0i32;
        __next_mem_pfn_range(&mut i, __t0, &mut start, &mut end, None)
    };
    while i >= 0 {
        // Align down here since many operations in VM subsystem
        // presume that there are no holes in the memory map inside
        // a pageblock
        start = pageblock_start_pfn!(start);
        // If we had a previous bank, and there is a space
        // between the current bank and the previous, free it.
        if prev_end != 0 && prev_end < start {
            free_memmap(prev_end, start);
        }
        // Align up here since many operations in VM subsystem
        // presume that there are no holes in the memory map inside
        // a pageblock
        prev_end = pageblock_align!(end);
        {
            let __t1 = 1i32 << 0i32;
            __next_mem_pfn_range(&mut i, __t1, &mut start, &mut end, None)
        };
    }
}

fn __free_pages_memory(mut start: u64, end: u64) {
    let mut order: i32 = 0;
    while start < end {
        // Free the pages in the largest chunks alignment allows.
        //
        // __ffs() behaviour is undefined for 0. start == 0 is
        // MAX_PAGE_ORDER-aligned, set order to MAX_PAGE_ORDER for
        // the case.
        if start != 0 {
            order = min_t!(i32, 10i32, __ffs(start));
        } else {
            order = MAX_PAGE_ORDER;
        }
        while start.wrapping_add(1u64 << order) > end {
            order -= 1;
        }
        memblock_free_pages(start, order as u32);
        start = start.wrapping_add(1u64 << order);
    }
}

fn __free_memory_core(start: u64, end: u64) -> u64 {
    let start_pfn: u64 = PFN_UP!(start);
    let mut end_pfn: u64 = PFN_DOWN!(end);
    if IS_ENABLED!() == 0 && end_pfn > unsafe { max_low_pfn } {
        end_pfn = unsafe { max_low_pfn };
    }
    if start_pfn >= end_pfn {
        return 0;
    }
    __free_pages_memory(start_pfn, end_pfn);
    end_pfn.wrapping_sub(start_pfn)
}

/// Initialised pages do not have PageReserved set. This function is called
/// for each reserved range and marks the pages PageReserved.
/// When deferred initialization of struct pages is enabled it also ensures
/// that struct pages are properly initialised.
fn memmap_init_reserved_range(start: u64, end: u64, nid: i32) {
    for pfn in PFN_DOWN!(start)..PFN_UP!(end) {
        let page: *mut page = pfn_to_page!(pfn) as *mut page;
        init_deferred_page(pfn, nid);
        // no need for atomic set_bit because the struct
        // page is not visible yet so nobody should
        // access it yet.
        __SetPageReserved!(page);
    }
}

fn memmap_init_reserved_pages() {
    let mut region: *mut memblock_region = core::ptr::null_mut();
    let mut start: u64 = 0;
    let mut end: u64 = 0;
    let mut nid: i32 = 0;
    // set nid on all reserved pages and also treat struct
    // pages for the NOMAP regions as PageReserved
    loop {
        let max_reserved: u64 = unsafe { memblock.reserved.max };
        region = unsafe { memblock.memory.regions };
        while region
            < unsafe { memblock.memory.regions.add(memblock.memory.cnt as usize) } {
            nid = memblock_get_region_node(region as *const memblock_region);
            start = unsafe { (*region).base };
            end = start.wrapping_add(unsafe { (*region).size });
            if memblock_is_nomap(region) {
                memmap_init_reserved_range(start, end, nid);
            }
            unsafe {
                memblock_set_node(
                    start,
                    (*region).size,
                    core::ptr::addr_of_mut!(memblock.reserved),
                    nid,
                )
            };
            region = unsafe { region.add(1) };
        }
        // 'max' is changed means memblock.reserved has been doubled its
        // array, which may result a new reserved region before current
        // 'start'. Now we should repeat the procedure to set its node id.
        if max_reserved == unsafe { memblock.reserved.max } {
            break;
        }
    }
    // initialize struct pages for reserved regions that don't have
    // the MEMBLOCK_RSRV_NOINIT flag set
    region = unsafe { memblock.reserved.regions };
    while region
        < unsafe { memblock.reserved.regions.add(memblock.reserved.cnt as usize) } {
        if !memblock_is_reserved_noinit(region) {
            nid = memblock_get_region_node(region as *const memblock_region);
            start = unsafe { (*region).base };
            end = start.wrapping_add(unsafe { (*region).size });
            if !numa_valid_node(nid) {
                nid = early_pfn_to_nid(PFN_DOWN!(start));
            }
            memmap_init_reserved_range(start, end, nid);
        }
        region = unsafe { region.add(1) };
    }
}

fn free_low_memory_core_early() -> u64 {
    let mut count: u64 = 0;
    let mut start: u64 = 0;
    let mut end: u64 = 0;
    memblock_clear_hotplug(0u64, 18446744073709551615u64);
    memmap_init_reserved_pages();
    // We need to use NUMA_NO_NODE instead of NODE_DATA(0)->node_id
    //  because in some case like Node0 doesn't have RAM installed
    //  low ram will be on Node1
    let mut i: u64 = 0;
    {
        let __t0 = unsafe { core::ptr::addr_of_mut!(memblock.memory) };
        let __t1 = unsafe { core::ptr::addr_of_mut!(memblock.reserved) };
        __next_mem_range(
            &mut i,
            -1i32,
            MEMBLOCK_NONE,
            __t0,
            __t1,
            &mut start,
            &mut end,
            None,
        )
    };
    while i != (9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) as u64) {
        count = count.wrapping_add(__free_memory_core(start, end));
        {
            let __t2 = unsafe { core::ptr::addr_of_mut!(memblock.memory) };
            let __t3 = unsafe { core::ptr::addr_of_mut!(memblock.reserved) };
            __next_mem_range(
                &mut i,
                -1i32,
                MEMBLOCK_NONE,
                __t2,
                __t3,
                &mut start,
                &mut end,
                None,
            )
        };
    }
    count
}

static mut reset_managed_pages_done: i32 = unsafe { core::mem::zeroed() };

fn reset_node_managed_pages(pgdat: *mut pglist_data) {
    let mut z: *mut zone = unsafe { (*pgdat).node_zones.as_mut_ptr() };
    while z
        < unsafe { (*pgdat).node_zones.as_mut_ptr().offset(MAX_NR_ZONES!() as isize) } {
        atomic_long_set(unsafe { core::ptr::addr_of_mut!((*z).managed_pages) }, 0i64);
        z = unsafe { z.add(1) };
    }
}

fn reset_all_zones_managed_pages() {
    if (unsafe { reset_managed_pages_done }) != 0 {
        return;
    }
    let mut pgdat: *mut pglist_data = first_online_pgdat();
    while !pgdat.is_null() {
        reset_node_managed_pages(pgdat);
        pgdat = next_online_pgdat(pgdat);
    }
    unsafe {
        reset_managed_pages_done = 1;
    }
}

/// memblock_free_all - release free pages to the buddy allocator
fn memblock_free_all() {
    free_unused_memmap();
    reset_all_zones_managed_pages();
    memblock_clear_kho_scratch_only();
    let pages: u64 = free_low_memory_core_early();
    totalram_pages_add(pages as i64);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct reserve_mem_table {
    name: [i8; 16],
    start: u64,
    size: u64,
}

static mut reserved_mem_table: __SlateAlign16<[reserve_mem_table; 8]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

static mut reserved_mem_count: i32 = unsafe { core::mem::zeroed() };

static mut reserve_mem_lock: i32 = unsafe { core::mem::zeroed() };

/// Add wildcard region with a lookup name
fn reserved_mem_add(start: u64, size: u64, name: *const i8) {
    let __v0: i32 = unsafe { reserved_mem_count };
    unsafe {
        reserved_mem_count = __v0 + 1;
    }
    let map: *mut reserve_mem_table = unsafe {
        (core::ptr::addr_of_mut!(reserved_mem_table.0) as *mut reserve_mem_table)
            .offset(__v0 as isize)
    };
    unsafe {
        (*map).start = start;
        (*map).size = size;
    }
    unsafe {
        strcpy(
            (*map).name.as_mut_ptr() as *mut core::ffi::c_char,
            name as *const core::ffi::c_char,
        ) as *mut i8
    };
}

fn reserve_mem_find_by_name_nolock(name: *const i8) -> *mut reserve_mem_table {
    let mut i: i32 = 0;
    while i < unsafe { reserved_mem_count } {
        let map: *mut reserve_mem_table = unsafe {
            (core::ptr::addr_of_mut!(reserved_mem_table.0) as *mut reserve_mem_table)
                .offset(i as isize)
        };
        if (unsafe { (*map).size }) != 0 {
            if (unsafe {
                strcmp(
                    name as *const core::ffi::c_char,
                    (*map).name.as_mut_ptr() as *const core::ffi::c_char,
                ) as i32
            }) == 0 {
                return map;
            }
        }
        i += 1;
    }
    core::ptr::null_mut::<reserve_mem_table>()
}

/// reserve_mem_find_by_name - Find reserved memory region with a given name
/// @name: The name that is attached to a reserved memory region
/// @start: If found, holds the start address
/// @size: If found, holds the size of the address.
///
/// @start and @size are only updated if @name is found.
///
/// Returns: 1 if found or 0 if not found.
fn reserve_mem_find_by_name(name: *const i8, start: &mut u64, size: &mut u64) -> i32 {
    dummy_mutex_guard(core::ptr::addr_of_mut!(reserve_mem_lock));
    let map: *mut reserve_mem_table = reserve_mem_find_by_name_nolock(name);
    if map.is_null() {
        return 0;
    }
    *start = unsafe { (*map).start };
    *size = unsafe { (*map).size };
    1
}

/// reserve_mem_release_by_name - Release reserved memory region with a given name
/// @name: The name that is attached to a reserved memory region
///
/// Forcibly release the pages in the reserved memory region so that those memory
/// can be used as free memory. After released the reserved region size becomes 0.
///
/// Returns: 1 if released or 0 if not found.
fn reserve_mem_release_by_name(name: *const i8) -> i32 {
    let mut buf: __SlateAlign16<[i8; 28]> = __SlateAlign16([0i8; 28]);
    dummy_mutex_guard(core::ptr::addr_of_mut!(reserve_mem_lock));
    let map: *mut reserve_mem_table = reserve_mem_find_by_name_nolock(name);
    if map.is_null() {
        return 0;
    }
    let start: *mut () = phys_to_virt(unsafe { (*map).start });
    let end: *mut () = unsafe {
        (start as *const u8).add((*map).size as usize) as *mut ()
    };
    unsafe {
        snprintf(
            buf.0.as_mut_ptr() as *mut core::ffi::c_char,
            (core::mem::size_of::<[i8; 28]>() as u64) as usize,
            c"reserve_mem:%s".as_ptr() as *const core::ffi::c_char,
            name,
        ) as i32
    };
    free_reserved_area(start, end, 0i32, buf.0.as_mut_ptr() as *const i8);
    unsafe {
        (*map).size = 0;
    }
    1
}

fn reserve_mem_kho_revive(name: *const i8, size: u64, align: u64) -> bool {
    false
}

/// Parse reserve_mem=nn:align:name
#[unsafe(link_section = ".text.slate_distinct.memblock.reserve_mem")]
extern "C-unwind" fn reserve_mem(mut p: *mut i8) -> i32 {
    let mut start: u64 = 0;
    let mut tmp: u64 = 0;
    if !p.is_null() {
        // Check if there's room for more reserved memory
        if (unsafe { reserved_mem_count }) >= RESERVE_MEM_MAX_ENTRIES {
            println!("reserve_mem: no more room for reserved memory");
            return -(slate_support::EBUSY as i32);
        }
        let oldp: *mut i8 = p;
        let size: u64 = memparse(p as *const i8, &mut p);
        if !(size == 0 || p == oldp) {
            if (unsafe { *p as i32 }) == (b':' as i32) {
                let mut align: u64 = memparse(unsafe { p.add(1) as *const i8 }, &mut p);
                if (unsafe { *p as i32 }) == (b':' as i32) {
                    // memblock_phys_alloc() doesn't like a zero size align,
                    // but it is OK for this command to have it.
                    if align < (SMP_CACHE_BYTES as u64) {
                        align = SMP_CACHE_BYTES as u64;
                    }
                    let name: *mut i8 = unsafe { p.add(1) };
                    let len: i32 = unsafe {
                        (strlen(name as *const core::ffi::c_char) as u64) as i32
                    };
                    // name needs to have length but not too big
                    if !(len == 0 || len >= RESERVE_MEM_NAME_SIZE) {
                        // Make sure that name has text
                        p = name;
                        while (unsafe { *p }) != 0 {
                            if !unsafe { isspace!(*p) } {
                                break;
                            }
                            p = unsafe { p.add(1) };
                        }
                        if (unsafe { *p }) != 0 {
                            // Make sure the name is not already used
                            if reserve_mem_find_by_name(
                                name as *const i8,
                                &mut start,
                                &mut tmp,
                            ) != 0 {
                                let _ = std::io::Write::flush(&mut std::io::stdout());
                                unsafe {
                                    slate_support::printf(
                                        c"reserve_mem: name \"%s\" was already used\n".as_ptr(),
                                        name,
                                    )
                                };
                                slate_support::__slate_flush_stdout();
                                return -(slate_support::EBUSY as i32);
                            }
                            // Pick previous allocations up from KHO if available
                            if reserve_mem_kho_revive(name as *const i8, size, align) {
                                return 1;
                            }
                            // TODO: Allocation must be outside of scratch region
                            start = memblock_phys_alloc(size, align);
                            if start == 0 {
                                println!("reserve_mem: memblock allocation failed");
                                return -(slate_support::ENOMEM as i32);
                            }
                            reserved_mem_add(start, size, name as *const i8);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    println!("reserve_mem: empty or malformed parameter");
    -(slate_support::EINVAL as i32)
}

static __setup_str_reserve_mem: [i8; 13] = slate_support::__slate_chars(
    b"reserve_mem=\0",
);

#[unsafe(link_section = ".init.setup")]
static mut __setup_reserve_mem: obs_kernel_param = {
    let mut __t0: obs_kernel_param = unsafe { core::mem::zeroed() };
    __t0.str = core::ptr::addr_of!(__setup_str_reserve_mem) as *const i8;
    __t0.setup_func = Some(reserve_mem);
    __t0.early = 0i32;
    __t0
};
