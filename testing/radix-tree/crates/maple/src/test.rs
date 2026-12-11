
//! SPDX-License-Identifier: GPL-2.0
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! Original kernel header comment:
//!
//! Kernel pointers have redundant information, so we can use a
//! scheme where we can return either an error code or a normal
//! pointer with the same return value.
//!
//! This should be a per-architecture thing, to allow different
//! error and pointer decisions.
//!
//! Userspace note:
//! The same principle works for userspace, because 'error' pointers
//! fall down to the unused hole far from user space, as described
//! in Documentation/arch/x86/x86_64/mm.rst for x86_64 arch:
//!
//! 0000000000000000 - 00007fffffffffff (=47 bits) user space, different per mm hole caused by [48:63] sign extension
//! ffffffffffe00000 - ffffffffffffffff (=2 MB) unused hole
//!
//! It should be the same case for other architectures, because
//! this code is used in generic kernel code.
//! ffz - find first zero in word.
//! @word: The word to search
//!
//! Undefined if no zero exists, so code should check against ~0UL first.
//! Compile time versions of __arch_hweightN()
//! Caller can reclaim
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! SPDX-License-Identifier: GPL-2.0
//! Getting something that works in C and CPP for an arg that may or may
//! not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
//! we match on the placeholder define, insert the "0," for arg1 and generate
//! the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
//! When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
//! the last step cherry picks the 2nd arg, we get a zero.
//! Keep unconverted code working
use crate::__slate_types::__SlateRecord_test_maple_tree_c_752 as __SlateRecord_find_h_42;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__SlateRecord_xarray_h_1175;
use crate::__slate_types::__SlateRecord_xarray_h_1180;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::list_head;
use crate::__slate_types::list_lru;
use crate::__slate_types::rcu_head;
use crate::__slate_types::xa_node;
use crate::__slate_types::xa_state;
use crate::__slate_types::xarray;
use crate::__slate_unit_xarray_shared::xa_erase;
use crate::__slate_unit_xarray_shared::xas_find;
use crate::__slate_unit_xarray_shared::xas_find_marked;
use crate::__slate_unit_xarray_shared::xas_pause;
use crate::__slate_unit_xarray_shared::xas_set_mark;
use crate::__slate_unit_xarray_shared::xas_store;
use crate::__slate_unit_radix_tree::entry_to_node;
use crate::__slate_unit_radix_tree::radix_tree_delete;
use crate::__slate_unit_radix_tree::radix_tree_gang_lookup;
use crate::__slate_unit_radix_tree::radix_tree_insert;
use crate::__slate_unit_radix_tree::radix_tree_lookup;
use crate::__slate_unit_radix_tree::radix_tree_tag_clear;
use crate::__slate_unit_radix_tree::radix_tree_tag_get;
use crate::__slate_unit_radix_tree::radix_tree_tag_set;
use crate::__slate_unit_radix_tree::shift_maxindex;
use crate::__slate_unit_find_bit::_find_next_bit;

// This returns a constant expression while determining if an argument is
// a constant expression, most importantly without evaluating the argument.
// Glory to Martin Uecker <Martin.Uecker@med.uni-goettingen.de>
// Similar to statically_true() but produces a constant expression
//
// To be used in conjunction with macros, such as BUILD_BUG_ON_ZERO(),
// which require their input to be a constant expression and for which
// statically_true() would otherwise fail.
//
// This is a trade-off: const_true() requires all its operands to be
// compile time constants. Else, it would always returns false even on
// the most trivial cases like:
//
//   true || non_const_var
//
// On the opposite, statically_true() is able to fold more complex
// tautologies and will return true on expressions such as:
//
//   !(non_const_var * 8 % 4)
//
// For the general case, statically_true() is better.
// For simplicity and code hygiene, the fallback code below insists on
// a, b and *d having the same type (similar to the min() and max()
// macros), whereas gcc's type-generic overflow checkers accept
// different types. Hence we don't just make check_add_overflow an
// alias for __builtin_add_overflow, but add type checks similar to
// below.
// IS_BUILTIN(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y', 0
// otherwise. For boolean options, this is equivalent to
// IS_ENABLED(CONFIG_FOO).
// IS_MODULE(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'm', 0
// otherwise.  CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1" in
// autoconf.h.
// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
// 0 otherwise.  Note that CONFIG_FOO=y results in "#define CONFIG_FOO 1" in
// autoconf.h, while CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1".
macro_rules! BITS_PER_TYPE {
    ($type:ty) => {
        (core::mem::size_of::<$type>() as u64).wrapping_mul(8)
    };
}

macro_rules! BITS_TO_LONGS {
    ($nr:expr) => {
        DIV_ROUND_UP__2!($nr, (core::mem::size_of::<i64>() as u64).wrapping_mul(8))
    };
}

macro_rules! BIT_WORD {
    ($nr:expr) => {
        ($nr) / ((8i32 * 8i32) as u64)
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO {
    () => {
        __BUILD_BUG_ON_ZERO_MSG!()
    };
}

macro_rules! DIV_ROUND_UP__2 {
    ($n:expr, $d:expr) => {
        $n.wrapping_add($d).wrapping_sub(1) / $d
    };
}

macro_rules! GENMASK_INPUT_CHECK {
    () => {
        BUILD_BUG_ON_ZERO!()
    };
}

/// Generate a mask for the specified type @t. Additional checks are made to
/// guarantee the value returned fits in that type, relying on
/// -Wshift-count-overflow compiler check to detect incompatible arguments.
/// For example, all these create build errors or warnings:
///
/// - GENMASK(15, 20): wrong argument order
/// - GENMASK(72, 15): doesn't fit unsigned long
/// - GENMASK_U32(33, 15): doesn't fit in a u32
macro_rules! GENMASK_TYPE {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK!() as $t)
            .wrapping_add(
                type_max!($t) << $l
                    & type_max!($t)
                        >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub($h),
            )
    };
}

macro_rules! GENMASK {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE!(u64, $h, $l)
    };
}

const RADIX_TREE_ENTRY_MASK: u64 = 3u64;

const RADIX_TREE_INTERNAL_NODE: u64 = 2u64;

const RADIX_TREE_MAP_SIZE: u64 = 1u64 << 3i32;

const RADIX_TREE_MAX_TAGS: i32 = 3i32;

macro_rules! XA_CHUNK_MASK {
    () => {
        (1u64 << 3i32).wrapping_sub(1)
    };
}

const XA_CHUNK_SIZE: u64 = 1u64 << 3i32;

macro_rules! XA_NODE_BUG_ON__3 {
    () => {};
}

macro_rules! __BUILD_BUG_ON_ZERO_MSG {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_42>() as i32
    };
}

macro_rules! __type_half_max {
    ($type:ty) => {
        (1i32 as $type)
            << 8u64
                .wrapping_mul(core::mem::size_of::<$type>() as u64)
                .wrapping_sub(1)
                .wrapping_sub((is_signed_type!($type) as i32) as $type)
    };
}

macro_rules! bitop {
    ($nr:expr, $addr:expr) => {
        _test_bit(($nr) as u64, ($addr) as *const u64)
    };
}

macro_rules! call_rcu {
    ($x:expr, $y:expr) => {
        trace_call_rcu($x, $y);
    };
}

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
macro_rules! container_of__2 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            let __mptr: *const rcu_head = ($ptr) as *const rcu_head;
            __v = unsafe {
                (__mptr as *mut i8)
                    .sub((core::mem::offset_of!($type, rcu_head) as u64) as usize)
                    as *mut $type
            };
            __v
        }
    };
}

/// We need to compute the minimum and maximum values representable in a given
/// type. These macros may also be useful elsewhere. It would seem more obvious
/// to do something like:
///
/// #define type_min(T) (T)(is_signed_type(T) ? (T)1 << (8*sizeof(T)-1) : 0)
/// #define type_max(T) (T)(is_signed_type(T) ? ((T)1 << (8*sizeof(T)-1)) - 1 : ~(T)0)
///
/// Unfortunately, the middle expressions, strictly speaking, have
/// undefined behaviour, and at least some versions of gcc warn about
/// the type_max expression (but not if -fsanitize=undefined is in
/// effect; in that case, the warning is deferred to runtime...).
///
/// The slightly excessive casting in type_min is to make sure the
/// macros also produce sensible values for the exotic type _Bool. [The
/// overflow checkers only almost work for _Bool, but that's
/// a-feature-not-a-bug, since people shouldn't be doing arithmetic on
/// _Bools. Besides, the gcc builtins don't allow _Bool* as third
/// argument.]
///
/// Idea stolen from
/// https://mail-index.netbsd.org/tech-misc/2007/02/05/0000.html -
/// credit to Christian Biere.
macro_rules! is_signed_type {
    ($type:ty) => {
        (-1i32 as $type) < (1i32 as $type)
    };
}

macro_rules! spin_lock_irq {
    ($x:expr) => {
        unsafe { pthread_mutex_lock($x) };
    };
}

macro_rules! spin_unlock_irq {
    ($x:expr) => {
        unsafe { pthread_mutex_unlock($x) };
    };
}

macro_rules! test_bit {
    ($nr:expr, $addr:expr) => {
        bitop!($nr, $addr)
    };
}

macro_rules! type_max {
    ($T:ty) => {
        __type_half_max!($T).wrapping_sub(1).wrapping_add(__type_half_max!($T))
    };
}

macro_rules! unlikely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

macro_rules! xa_lock_irq {
    ($xa:expr) => {
        unsafe {
            spin_lock_irq!(core::ptr::addr_of_mut!((*$xa).xa_lock));
        }
    };
}

macro_rules! xa_unlock_irq {
    ($xa:expr) => {
        unsafe {
            spin_unlock_irq!(core::ptr::addr_of_mut!((*$xa).xa_lock));
        }
    };
}

macro_rules! xas_lock_irq {
    ($xas:expr) => {
        unsafe {
            xa_lock_irq!((*$xas).xa);
        }
    };
}

macro_rules! xas_unlock_irq {
    ($xas:expr) => {
        unsafe {
            xa_unlock_irq!((*$xas).xa);
        }
    };
}

unsafe extern "C" {
    static mut kmalloc_verbose: i32;
    fn index(arg0: *const i8, arg1: i32) -> *mut i8;
    fn pthread_mutex_lock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
    fn pthread_mutex_unlock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
    fn urcu_memb_call_rcu(
        arg0: *mut rcu_head,
        arg1: Option<unsafe extern "C-unwind" fn(*mut rcu_head)>,
    );
    fn urcu_memb_barrier();
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn root_tag_get(arg0: *mut xarray, arg1: u32) -> i32;
    fn node_maxindex(arg0: *mut xa_node) -> u64;
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_f217c4720f04f6db(arg0: u64) -> bool;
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

#[inline(always)]
fn _test_bit(nr: u64, addr: *const u64) -> bool {
    1
        & (unsafe { core::ptr::read_volatile(addr.add(BIT_WORD!(nr) as usize)) })
            >> (nr & ((8i32 * 8i32 - 1i32) as u64)) != 0
}

fn cmm_seq_cst_fence_after_atomic(mo: u32) {
    match mo {
        CMM_SEQ_CST_FENCE => {
            unsafe {
                core::arch::asm!("lock; addl $0,0(%rsp)", options(nostack, att_syntax));
            }
        }
        _ => {}
    }
}

fn cmm_to_c11(mo: i32) -> i32 {
    if mo == (CMM_SEQ_CST_FENCE as i32) {
        return CMM_SEQ_CST as i32;
    }
    mo
}

const CMM_CONSUME: u32 = 1;

const CMM_SEQ_CST: u32 = 5;

const CMM_SEQ_CST_FENCE: u32 = 6;

use slate_support::malloc;
use slate_support::free;

fn find_next_bit(addr: *const u64, size: u64, offset: u64) -> u64 {
    if (unsafe { __slate_intrinsic_f217c4720f04f6db(size) })
        && size <= ((8i32 * 8i32) as u64) && size > 0 {
        if unlikely!(offset >= size) != 0 {
            return size;
        }
        let val: u64 = (unsafe { *addr }) & GENMASK!(size.wrapping_sub(1), offset);
        return if val != 0 { __ffs(val) as u64 } else { size };
    }
    _find_next_bit(addr, size, offset)
}

fn xa_is_value(entry: *const ()) -> bool {
    (entry as u64) & 1 != 0
}

fn xa_is_internal(entry: *const ()) -> bool {
    (entry as u64) & 3 == 2
}

fn xa_empty(xa: *const xarray) -> bool {
    unsafe { (*xa).xa_head.is_null() }
}

fn xa_entry(xa: *const xarray, node: *const xa_node, offset: u32) -> *mut () {
    XA_NODE_BUG_ON__3!();
    let mut __v0: *mut ();
    let mut __v1: *const *mut ();
    __v1 = unsafe { (*node).slots.as_ptr().add(offset as usize) };
    let _value: *mut () = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    __v0
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
// XA_STATE() - Declare an XArray operation state.
// @name: Name of this operation state (usually xas).
// @array: Array to operate on.
// @index: Initial index of interest.
//
// Declare and initialise an xa_state on the stack.
fn xas_not_node(node: *mut xa_node) -> bool {
    (node as u64) & 3 != 0 || node.is_null()
}

fn xas_next_entry(xas: *mut xa_state, max: u64) -> *mut () {
    let node: *mut xa_node = unsafe { (*xas).xa_node };
    let mut entry: *mut () = core::ptr::null_mut();
    if unlikely!(
        xas_not_node(node) || (unsafe { (*node).shift }) != 0
            || (unsafe { (*xas).xa_offset as u64 })
                != (unsafe { (*xas).xa_index }) & XA_CHUNK_MASK!()
    ) != 0 {
        return xas_find(xas, max);
    }
    loop {
        if unlikely!((unsafe { (*xas).xa_index }) >= max) != 0 {
            return xas_find(xas, max);
        }
        if unlikely!((unsafe { (*xas).xa_offset as u64 }) == XA_CHUNK_MASK!()) != 0 {
            return xas_find(xas, max);
        }
        entry = xa_entry(
            unsafe { (*xas).xa as *const xarray },
            node as *const xa_node,
            ((unsafe { (*xas).xa_offset as i32 }) + 1) as u32,
        );
        if unlikely!(xa_is_internal(entry as *const ())) != 0 {
            return xas_find(xas, max);
        }
        unsafe {
            (*xas).xa_offset = (((*xas).xa_offset as i32) + 1) as u8;
            (*xas).xa_index = (*xas).xa_index.wrapping_add(1);
        }
        if !entry.is_null() {
            break;
        }
    }
    entry
}

fn xas_find_chunk(xas: &xa_state, advance: bool, mark: u32) -> u32 {
    let addr: *mut u64 = unsafe {
        (*(*(*xas).xa_node).__slate_anon_8.marks
                .as_mut_ptr()
                .add((mark as u32) as usize))
            .as_mut_ptr()
    };
    let mut offset: u32 = (*xas).xa_offset as u32;
    if advance {
        offset = offset.wrapping_add(1);
    }
    if XA_CHUNK_SIZE == ((8i32 * 8i32) as u64) {
        if (offset as u64) < XA_CHUNK_SIZE {
            let data: u64 = (unsafe { *addr }) & !0u64 << offset;
            if data != 0 {
                return __ffs(data);
            }
        }
        return XA_CHUNK_SIZE as u32;
    }
    find_next_bit(addr as *const u64, XA_CHUNK_SIZE, offset as u64) as u32
}

fn xas_next_marked(xas: &mut xa_state, max: u64, mark: u32) -> *mut () {
    let node: *mut xa_node = (*xas).xa_node;
    if unlikely!(xas_not_node(node) || (unsafe { (*node).shift }) != 0) != 0 {
        return xas_find_marked(xas as *mut xa_state, max, mark);
    }
    let offset: u32 = xas_find_chunk(xas, true, mark);
    (*xas).xa_offset = offset as u8;
    (*xas).xa_index = ((*xas).xa_index & !XA_CHUNK_MASK!()).wrapping_add(offset as u64);
    if (*xas).xa_index > max {
        return core::ptr::null_mut::<()>();
    }
    if (offset as u64) == XA_CHUNK_SIZE {
        return xas_find_marked(xas as *mut xa_state, max, mark);
    }
    let entry: *mut () = xa_entry(
        (*xas).xa as *const xarray,
        node as *const xa_node,
        offset,
    );
    if entry.is_null() {
        return xas_find_marked(xas as *mut xa_state, max, mark);
    }
    entry
}

// xas_for_each() - Iterate over a range of an XArray.
// @xas: XArray operation state.
// @entry: Entry retrieved from the array.
// @max: Maximum index to retrieve from array.
//
// The loop body will be executed for each entry present in the xarray
// between the current xas position and @max.  @entry will be set to
// the entry retrieved from the xarray.  It is safe to delete entries
// from the array in the loop body.  You should hold either the RCU lock
// or the xa_lock while iterating.  If you need to drop the lock, call
// xas_pause() first.
// xas_for_each_marked() - Iterate over a range of an XArray.
// @xas: XArray operation state.
// @entry: Entry retrieved from the array.
// @max: Maximum index to retrieve from array.
// @mark: Mark to search for.
//
// The loop body will be executed for each marked entry in the xarray
// between the current xas position and @max.  @entry will be set to
// the entry retrieved from the xarray.  It is safe to delete entries
// from the array in the loop body.  You should hold either the RCU lock
// or the xa_lock while iterating.  If you need to drop the lock, call
// xas_pause() first.
fn radix_tree_is_internal_node(ptr: *mut ()) -> bool {
    (ptr as u64) & RADIX_TREE_ENTRY_MASK == RADIX_TREE_INTERNAL_NODE
}

fn trace_call_rcu(
    head: *mut rcu_head,
    func: Option<unsafe extern "C-unwind" fn(*mut rcu_head)>,
) {
    if (unsafe { kmalloc_verbose }) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"Delaying free of %p to slab\n".as_ptr(),
                (head as *mut i8).sub(24),
            )
        };
        slate_support::__slate_flush_stdout();
    }
    unsafe { urcu_memb_call_rcu(head, func) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct item {
    rcu_head: rcu_head,
    index: u64,
    order: u32,
}

fn item_tag_set(root: *mut xarray, index: u64, tag: i32) -> *mut item {
    radix_tree_tag_set(root, index, tag as u32) as *mut item
}

fn item_tag_clear(root: *mut xarray, index: u64, tag: i32) -> *mut item {
    radix_tree_tag_clear(root, index, tag as u32) as *mut item
}

fn item_tag_get(root: *mut xarray, index: u64, tag: i32) -> i32 {
    radix_tree_tag_get(root as *const xarray, index, tag as u32)
}

fn item_create(index: u64, order: u32) -> *mut item {
    let ret: *mut item = unsafe {
        (malloc((core::mem::size_of::<item>() as u64) as usize) as *mut ()) as *mut item
    };
    unsafe {
        (*ret).index = index;
        (*ret).order = order;
    }
    ret
}

fn item_insert(root: *mut xarray, index: u64) -> i32 {
    let item: *mut item = item_create(index, 0u32);
    let err: i32 = radix_tree_insert(root, unsafe { (*item).index }, item as *mut ());
    if err != 0 {
        unsafe { free(item as *mut core::ffi::c_void) };
    }
    err
}

fn item_sanity(item: *mut item, index: u64) {
    assert!(!radix_tree_is_internal_node(item as *mut ()));
    assert!((unsafe { (*item).order }) < ((8i32 * 8i32) as u32));
    let mask: u64 = (1u64 << unsafe { (*item).order }).wrapping_sub(1);
    assert!((unsafe { (*item).index }) | mask == index | mask);
}

fn item_free(item: *mut item, index: u64) {
    item_sanity(item, index);
    unsafe { free(item as *mut core::ffi::c_void) };
}

fn item_delete(root: *mut xarray, index: u64) -> i32 {
    let item: *mut item = radix_tree_delete(root, index) as *mut item;
    if item.is_null() {
        return 0;
    }
    item_free(item, index);
    1
}

#[unsafe(link_section = ".text.slate_distinct.test.item_free_rcu")]
extern "C-unwind" fn item_free_rcu(head: *mut rcu_head) {
    let item: *mut item = container_of__2!(head, item);
    unsafe { free(item as *mut core::ffi::c_void) };
}

fn item_delete_rcu(xa: *mut xarray, index: u64) -> i32 {
    let item: *mut item = xa_erase(xa, index) as *mut item;
    if !item.is_null() {
        item_sanity(item, index);
        unsafe {
            call_rcu!(core::ptr::addr_of_mut!((*item).rcu_head), Some(item_free_rcu));
        }
        return 1;
    }
    0
}

fn item_check_present(root: *mut xarray, index: u64) {
    let item: *mut item = radix_tree_lookup(root as *const xarray, index) as *mut item;
    assert!(!item.is_null());
    item_sanity(item, index);
}

fn item_lookup(root: *mut xarray, index: u64) -> *mut item {
    radix_tree_lookup(root as *const xarray, index) as *mut item
}

fn item_check_absent(root: *mut xarray, index: u64) {
    let item: *mut item = radix_tree_lookup(root as *const xarray, index) as *mut item;
    assert!(item.is_null());
}

/// Scan only the passed (start, start+nr] for present items
fn item_gang_check_present(
    root: *mut xarray,
    start: u64,
    nr: u64,
    chunk: i32,
    hop: i32,
) {
    let __v0: u64 = chunk as u64;
    let mut items: Vec<*mut item> = {
        let mut __slate_vla: Vec<*mut item> = Vec::with_capacity(__v0 as usize);
        unsafe { __slate_vla.as_mut_ptr().write_bytes(0u8, __v0 as usize) };
        __slate_vla
    };
    let mut into: u64 = 0;
    while into < nr {
        let mut nr_to_find: i32 = chunk;
        if (nr_to_find as u64) > nr.wrapping_sub(into) {
            nr_to_find = nr.wrapping_sub(into) as i32;
        }
        let nfound: i32 = radix_tree_gang_lookup(
            root as *const xarray,
            (items.as_mut_ptr() as *mut [*mut item; 0]) as *mut *mut (),
            start.wrapping_add(into),
            nr_to_find as u32,
        ) as i32;
        assert!(nfound == nr_to_find);
        for i in 0..nfound {
            assert!(
                (unsafe {
                    (*(*((items.as_mut_ptr() as *mut [*mut item; 0]) as *mut *mut item)
                        .offset(i as isize))).index
                }) == start.wrapping_add(into).wrapping_add(i as u64)
            );
        }
        into = into.wrapping_add(hop as u64);
    }
}

/// Scan the entire tree, only expecting present items (start, start+nr]
fn item_full_scan(root: *mut xarray, start: u64, nr: u64, chunk: i32) {
    let __v0: u64 = chunk as u64;
    let mut items: Vec<*mut item> = {
        let mut __slate_vla: Vec<*mut item> = Vec::with_capacity(__v0 as usize);
        unsafe { __slate_vla.as_mut_ptr().write_bytes(0u8, __v0 as usize) };
        __slate_vla
    };
    let mut into: u64 = 0;
    let mut this_index: u64 = start;
    let mut nfound: i32 = 0;
    // 	printf("%s(0x%08lx, 0x%08lx, %d)\n", __FUNCTION__, start, nr, chunk);
    loop {
        let __v2: i32 = radix_tree_gang_lookup(
            root as *const xarray,
            (items.as_mut_ptr() as *mut [*mut item; 0]) as *mut *mut (),
            into,
            chunk as u32,
        ) as i32;
        nfound = __v2;
        if __v2 == 0 {
            break;
        }
        // 		printf("At 0x%08lx, nfound=%d\n", into, nfound);
        for i in 0..nfound {
            assert!(
                (unsafe {
                    (*(*((items.as_mut_ptr() as *mut [*mut item; 0]) as *mut *mut item)
                        .offset(i as isize))).index
                }) == this_index
            );
            this_index = this_index.wrapping_add(1);
        }
        // 		printf("Found 0x%08lx->0x%08lx\n",
        //
        // 			items[0]->index, items[nfound-1]->index);
        into = this_index;
    }
    if chunk != 0 {
        assert!(this_index == start.wrapping_add(nr));
    }
    nfound = radix_tree_gang_lookup(
        root as *const xarray,
        (items.as_mut_ptr() as *mut [*mut item; 0]) as *mut *mut (),
        this_index,
        chunk as u32,
    ) as i32;
    assert!(nfound == 0);
}

/// Use the same pattern as tag_pages_for_writeback() in mm/page-writeback.c
fn tag_tagged_items(
    xa: *mut xarray,
    start: u64,
    end: u64,
    mut batch: u32,
    iftag: u32,
    thentag: u32,
) -> i32 {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = start;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut tagged: u32 = 0;
    if batch == 0 {
        batch = 1;
    }
    xas_lock_irq!(core::ptr::addr_of_mut!(xas));
    let mut item: *mut item = xas_find_marked(core::ptr::addr_of_mut!(xas), end, iftag)
        as *mut item;
    while !item.is_null() {
        xas_set_mark(core::ptr::addr_of_mut!(xas) as *const xa_state, thentag);
        let __v0: u32 = tagged.wrapping_add(1);
        tagged = __v0;
        if __v0 % batch == 0 {
            xas_pause(&mut xas);
            xas_unlock_irq!(core::ptr::addr_of_mut!(xas));
            unsafe { urcu_memb_barrier() };
            xas_lock_irq!(core::ptr::addr_of_mut!(xas));
        }
        item = xas_next_marked(&mut xas, end, iftag) as *mut item;
    }
    xas_unlock_irq!(core::ptr::addr_of_mut!(xas));
    tagged as i32
}

fn verify_node(mut slot: *mut xa_node, tag: u32, tagged: i32) -> i32 {
    let mut anyset: i32 = 0;
    slot = entry_to_node(slot as *mut ());
    // Verify consistency at this level
    let mut i: i32 = 0;
    while (i as u64) < BITS_TO_LONGS!(1u64 << 3i32) {
        if (unsafe {
            *(*(*slot).__slate_anon_8.tags.as_mut_ptr().add(tag as usize))
                .as_mut_ptr()
                .offset(i as isize)
        }) != 0 {
            anyset = 1;
            break;
        }
        i += 1;
    }
    if tagged != anyset {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"tag: %u, shift %u, tagged: %d, anyset: %d\n".as_ptr(),
                tag,
                (*slot).shift as i32,
                tagged,
                anyset,
            )
        };
        slate_support::__slate_flush_stdout();
        for j in 0..RADIX_TREE_MAX_TAGS {
            print!("tag {}: ", j);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            i = 0;
            while (i as u64) < BITS_TO_LONGS!(1u64 << 3i32) {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%016lx ".as_ptr(),
                        *(*(*slot).__slate_anon_8.tags.as_mut_ptr().offset(j as isize))
                            .as_mut_ptr()
                            .offset(i as isize),
                    )
                };
                slate_support::__slate_flush_stdout();
                i += 1;
            }
            println!("");
        }
        return 1;
    }
    assert!(tagged == anyset);
    // Go for next level
    if (unsafe { (*slot).shift as i32 }) > 0 {
        i = 0;
        while (i as u64) < RADIX_TREE_MAP_SIZE {
            if !unsafe { (*(*slot).slots.as_mut_ptr().offset(i as isize)).is_null() } {
                if (unsafe {
                    verify_node(
                        *(*slot).slots.as_mut_ptr().offset(i as isize) as *mut xa_node,
                        tag,
                        test_bit!(
                            i,
                            (*(*slot).__slate_anon_8.tags.as_mut_ptr().add(tag as usize))
                                .as_mut_ptr()
                        ) as i32,
                    )
                }) != 0 {
                    println!("Failure at off {}", i);
                    for j in 0..RADIX_TREE_MAX_TAGS {
                        print!("tag {}: ", j);
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                        i = 0;
                        while (i as u64) < BITS_TO_LONGS!(1u64 << 3i32) {
                            let _ = std::io::Write::flush(&mut std::io::stdout());
                            unsafe {
                                slate_support::printf(
                                    c"%016lx ".as_ptr(),
                                    *(*(*slot).__slate_anon_8.tags
                                            .as_mut_ptr()
                                            .offset(j as isize))
                                        .as_mut_ptr()
                                        .offset(i as isize),
                                )
                            };
                            slate_support::__slate_flush_stdout();
                            i += 1;
                        }
                        println!("");
                    }
                    return 1;
                }
            }
            i += 1;
        }
    }
    0
}

fn verify_tag_consistency(root: &xarray, tag: u32) {
    let node: *mut xa_node = (*root).xa_head as *mut xa_node;
    if !radix_tree_is_internal_node(node as *mut ()) {
        return;
    }
    verify_node(
        node,
        tag,
        ((unsafe { root_tag_get((root as *const xarray) as *mut xarray, tag) }) != 0)
            as i32,
    );
}

fn item_kill_tree(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut entry: *mut () = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    );
    while !entry.is_null() {
        if !xa_is_value(entry as *const ()) {
            item_free(entry as *mut item, xas.xa_index);
        }
        xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>());
        entry = xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
    }
    assert!(xa_empty(xa as *const xarray));
}

fn tree_verify_min_height(root: &xarray, maxindex: i32) {
    let mut node: *mut xa_node = (*root).xa_head as *mut xa_node;
    if !radix_tree_is_internal_node(node as *mut ()) {
        assert!(maxindex == 0);
        return;
    }
    node = entry_to_node(node as *mut ());
    assert!((maxindex as u64) <= unsafe { node_maxindex(node) });
    let shift: u32 = unsafe { (*node).shift as u32 };
    if shift > 0 {
        assert!((maxindex as u64) > shift_maxindex(shift.wrapping_sub(3)));
    } else {
        assert!(maxindex > 0);
    }
}
