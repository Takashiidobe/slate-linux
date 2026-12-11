
//! SPDX-License-Identifier: GPL-2.0-or-later
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! container_of - cast a member of a structure out to the containing structure
//! @ptr:	the pointer to the member.
//! @type:	the type of the container struct this is embedded in.
//! @member:	the name of the member within the struct.
//! ffz - find first zero in word.
//! @word: The word to search
//!
//! Undefined if no zero exists, so code should check against ~0UL first.
//! Compile time versions of __arch_hweightN()
//! Getting something that works in C and CPP for an arg that may or may
//! not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
//! we match on the placeholder define, insert the "0," for arg1 and generate
//! the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
//! When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
//! the last step cherry picks the 2nd arg, we get a zero.
//! Caller can reclaim
//! This counts to 15. Any more, it will return 16th argument.
//! 64 bit
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! Allocated nodes are mutable until they have been inserted into the tree,
//! at which time they cannot change their type until they have been removed
//! from the tree and an RCU grace period has passed.
//!
//! Removed nodes have their ->parent set to point to themselves.  RCU readers
//! check ->parent before relying on the value that they loaded from the
//! slots array.  This lets us reuse the slots array for the RCU head.
//!
//! Nodes in the tree point to their parent unless bit 0 is set.
//!
//! 64bit sizes
//! DUPLICATE typedef definitions from kernel source that have to be declared
//! ahead of all other headers.
use crate::__slate_types::__SlateRecord_atomic_h_29;
use crate::__slate_types::__SlateRecord_dup_h_36;
use crate::__slate_types::__SlateRecord_dup_h_469;
use crate::__slate_types::__SlateRecord_dup_h_470;
use crate::__slate_types::__SlateRecord_dup_h_476;
use crate::__slate_types::__SlateRecord_dup_h_480;
use crate::__slate_types::__SlateRecord_dup_h_542;
use crate::__slate_types::__SlateRecord_dup_h_543;
use crate::__slate_types::__SlateRecord_dup_h_558;
use crate::__slate_types::__SlateRecord_dup_h_625;
use crate::__slate_types::__SlateRecord_dup_h_88;
use crate::__slate_types::__SlateRecord_maple_tree_h_103;
use crate::__slate_types::__SlateRecord_maple_tree_h_105;
use crate::__slate_types::__SlateRecord_maple_tree_h_162;
use crate::__slate_types::__SlateRecord_maple_tree_h_167;
use crate::__slate_types::__SlateRecord_maple_tree_h_178;
use crate::__slate_types::__SlateRecord_maple_tree_h_180;
use crate::__slate_types::__SlateRecord_maple_tree_h_261;
use crate::__slate_types::__SlateRecord_maple_tree_h_324;
use crate::__slate_types::__SlateRecord_maple_tree_h_325;
use crate::__slate_types::__SlateRecord_maple_tree_h_329;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__SlateRecord_slab_h_127;
use crate::__slate_types::__SlateRecord_types_h_84;
use crate::__slate_types::__SlateRecord_find_h_42 as __SlateRecord_vma_h_302;
use crate::__slate_types::__SlateRecord_vma_internal_h_40;
use crate::__slate_types::__SlateRecord_vma_internal_h_44;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::address_space;
use crate::__slate_types::anon_vma;
use crate::__slate_types::anon_vma_chain;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::file;
use crate::__slate_types::file_operations;
use crate::__slate_types::kmem_cache;
use crate::__slate_types::list_head;
use crate::__slate_types::ma_state;
use crate::__slate_types::maple_arange_64;
use crate::__slate_types::maple_copy;
use crate::__slate_types::maple_enode;
use crate::__slate_types::maple_metadata;
use crate::__slate_types::maple_node;
use crate::__slate_types::maple_pnode;
use crate::__slate_types::maple_range_64;
use crate::__slate_types::maple_tree;
use crate::__slate_types::mm_struct;
use crate::__slate_types::mmap_action;
use crate::__slate_types::page;
use crate::__slate_types::pgprot;
use crate::__slate_types::rb_node;
use crate::__slate_types::rb_root;
use crate::__slate_types::rb_root_cached;
use crate::__slate_types::rcu_head;
use crate::__slate_types::refcount_struct;
use crate::__slate_types::slab_sheaf;
use crate::__slate_types::task_struct;
use crate::__slate_types::vm_area_desc;
use crate::__slate_types::vm_area_struct;
use crate::__slate_types::vm_fault;
use crate::__slate_types::vm_operations_struct;
use crate::__slate_types::vm_userfaultfd_ctx;
use crate::__slate_types::vma_iterator;
use crate::attach_vma;
use crate::vm_area_alloc;
use crate::vm_area_free;
use crate::__slate_unit_maple_shim::mt_dump;
use crate::__slate_unit_maple_shim::mtree_destroy;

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
// otherwise.
// Atomic compare and exchange.  Compare OLD with MEM, if identical,
// store NEW in MEM.  Return the initial value in MEM.  Success is
// indicated by comparing RETURN with OLD.
macro_rules! BITS_PER_TYPE {
    ($type:ty) => {
        (core::mem::size_of::<$type>() as u64).wrapping_mul(8)
    };
}

macro_rules! BUG_ON {
    ($cond:expr) => {
        assert!(!$cond);
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__3 {
    () => {
        __BUILD_BUG_ON_ZERO_MSG__3!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__3 {
    () => {
        BUILD_BUG_ON_ZERO__3!()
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
macro_rules! GENMASK_TYPE__3 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__3!() as $t)
            .wrapping_add(
                type_max!($t) << $l
                    & type_max!($t)
                        >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub(($h) as $t),
            )
    };
}

macro_rules! GENMASK__3 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__3!(u64, $h, $l)
    };
}

/// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
/// 0 otherwise.
macro_rules! IS_ENABLED {
    () => {
        __or!()
    };
}

macro_rules! MAS_WARN_ON {
    ($__mas:expr, $__x:expr) => {
        let mut __v: i64;
        let ret: i32 = !(!$__x) as i32;
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"__mas_set_range".as_ptr() as *mut i8,
                    797i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { mas_dump(($__mas) as *const ma_state) };
            unsafe { mt_dump((*$__mas).tree as *const maple_tree, mt_dump_hex) };
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v = !(!(ret != 0)) as i64;
    };
}

const PAGE_SHIFT: i32 = 12i32;

macro_rules! READ_ONCE {
    ($x:expr) => {
        {
            let mut __v: i32;
            let mut __u: __SlateRecord_atomic_h_29 = {
                let mut __t: __SlateRecord_atomic_h_29 = unsafe { core::mem::zeroed() };
                __t.__c = [0i8];
                __t
            };
            __read_once_size(
                core::ptr::addr_of!($x) as *const (),
                unsafe { __u.__c.as_mut_ptr() as *mut () },
                core::mem::size_of::<i32>() as i32,
            );
            __v = unsafe { __u.__val };
            __v
        }
    };
}

macro_rules! REFCOUNT_WARN {
    ($cond:expr) => {
        BUG_ON!($cond);
    };
}

macro_rules! WARN_ON {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"./include/dup.h".as_ptr() as *mut i8,
                1197i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__2 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"./include/dup.h".as_ptr() as *mut i8,
                1202i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__3 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"./../../../mm/vma.h".as_ptr() as *mut i8,
                277i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! __BUILD_BUG_ON_ZERO_MSG__3 {
    () => {
        core::mem::size_of::<__SlateRecord_vma_h_302>() as i32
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

macro_rules! ____or {
    () => {
        1i32
    };
}

macro_rules! ___or {
    () => {
        ____or!()
    };
}

macro_rules! __or {
    () => {
        ___or!()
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

macro_rules! dump_stack {
    () => {
        panic!("assertion failed: 0");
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

macro_rules! type_max {
    ($T:ty) => {
        __type_half_max!($T).wrapping_sub(1).wrapping_add(__type_half_max!($T))
    };
}

macro_rules! unlikely__2 {
    ($x:expr) => {
        !(!(($x) != 0)) as i64
    };
}

macro_rules! unlikely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

unsafe extern "C" {
    static mut maple_tree_tests_run: __SlateRecord_types_h_84;
    static mut maple_tree_tests_passed: __SlateRecord_types_h_84;
    #[link_name = "memcpy"]
    fn __builtin_memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn index(arg0: *const i8, arg1: i32) -> *mut i8;
    fn __cmpxchg_wrong_size();
    fn mas_find(arg0: *mut ma_state, arg1: u64) -> *mut ();
    fn mas_dump(arg0: *const ma_state);
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
}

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
#[inline(always)]
fn __read_once_size(p: *const (), res: *mut (), size: i32) {
    match size {
        1 => {
            unsafe {
                *(res as *mut u8) = core::ptr::read_volatile(p as *mut u8);
            }
        }
        2 => {
            unsafe {
                *(res as *mut u16) = core::ptr::read_volatile(p as *mut u16);
            }
        }
        4 => {
            unsafe {
                *(res as *mut u32) = core::ptr::read_volatile(p as *mut u32);
            }
        }
        8 => {
            unsafe {
                *(res as *mut u64) = core::ptr::read_volatile(p as *mut u64);
            }
        }
        _ => {
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (p as *const ()) as *const u8,
                    res as *mut u8,
                    size as usize,
                )
            };
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            }
        }
    }
}

fn atomic_read(v: *const __SlateRecord_types_h_84) -> i32 {
    unsafe { READ_ONCE!((*v).counter) }
}

fn atomic_inc(v: *mut __SlateRecord_types_h_84) {
    unsafe {
        core::arch::asm!(
            "\n\tlock; incl ({0:r})",
            in(reg) core::ptr::addr_of_mut!((*v).counter),
            options(nostack, att_syntax),
        );
    }
}

#[inline(always)]
fn atomic_cmpxchg(v: *mut __SlateRecord_types_h_84, old: i32, new: i32) -> i32 {
    let mut __v0: i32;
    let mut __ret: i32 = 0;
    let __old: i32 = old;
    let __new: i32 = new;
    match (const { core::mem::size_of::<i32>() }) as u64 {
        1 => {
            let __ptr: *mut u8 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u8
            };
            unsafe {
                core::arch::asm!(
                    "\n\tlock; cmpxchgb {1:e},({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        2 => {
            let __ptr: *mut u16 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u16
            };
            unsafe {
                core::arch::asm!(
                    "\n\tlock; cmpxchgw {1:e},({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        4 => {
            let __ptr: *mut u32 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u32
            };
            unsafe {
                core::arch::asm!(
                    "\n\tlock; cmpxchgl {1:e},({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        8 => {
            let __ptr: *mut u64 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u64
            };
            unsafe {
                core::arch::asm!(
                    "\n\tlock; cmpxchgq {1:e},({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        _ => {
            unsafe { __cmpxchg_wrong_size() };
        }
    }
    __v0 = __ret;
    __v0
}

fn INIT_LIST_HEAD(list: *mut list_head) {
    unsafe {
        (*list).next = list;
        (*list).prev = list;
    }
}

fn __list_add(new: *mut list_head, prev: *mut list_head, next: *mut list_head) {
    unsafe {
        (*next).prev = new;
        (*new).next = next;
        (*new).prev = prev;
        (*prev).next = new;
    }
}

fn list_add(new: *mut list_head, head: *mut list_head) {
    __list_add(new, head, unsafe { (*head).next });
}

// 256 bytes including ->parent
// 256 bytes
// 240 bytes
fn mas_is_active(mas: *mut ma_state) -> bool {
    (unsafe { (*mas).status }) == ma_active
}

#[inline(always)]
fn mas_reset(mas: *mut ma_state) {
    unsafe {
        (*mas).status = ma_start;
        (*mas).node = core::ptr::null_mut::<maple_enode>();
    }
}

fn __mas_set_range(mas: *mut ma_state, start: u64, last: u64) {
    // Ensure the range starts within the current slot
    MAS_WARN_ON!(
        mas,
        mas_is_active(mas)
            && ((unsafe { (*mas).index }) > start || (unsafe { (*mas).last }) < start)
    );
    unsafe {
        (*mas).index = start;
        (*mas).last = last;
    }
}

fn mas_set_range(mas: *mut ma_state, start: u64, last: u64) {
    mas_reset(mas);
    __mas_set_range(mas, start, last);
}

fn mas_set(mas: *mut ma_state, index: u64) {
    mas_set_range(mas, index, index);
}

fn refcount_read(r: *const refcount_struct) -> u32 {
    atomic_read(unsafe { core::ptr::addr_of!((*r).refs) }) as u32
}

fn refcount_sub_and_test(i: u32, r: *mut refcount_struct) -> bool {
    let mut new: u32 = 0;
    let mut val: u32 = atomic_read(
        unsafe { core::ptr::addr_of_mut!((*r).refs) as *const __SlateRecord_types_h_84 },
    ) as u32;
    loop {
        if unlikely!(val == 2147483647u32.wrapping_mul(2u32).wrapping_add(1)) != 0 {
            return false;
        }
        new = val.wrapping_sub(i);
        if new > val {
            REFCOUNT_WARN!(new > val);
            return false;
        }
        let old: u32 = atomic_cmpxchg(
            unsafe { core::ptr::addr_of_mut!((*r).refs) },
            val as i32,
            new as i32,
        ) as u32;
        if old == val {
            break;
        }
        val = old;
    }
    new == 0
}

fn refcount_dec_and_test(r: *mut refcount_struct) -> bool {
    refcount_sub_and_test(1u32, r)
}

const ma_active: u32 = 0;

const ma_start: u32 = 1;

const mt_dump_hex: u32 = 1;

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

fn vma_assert_write_locked(vma: *mut vm_area_struct) {}

#[unsafe(no_mangle)]
static vma_dummy_vm_ops: __SlateConst<vm_operations_struct> = __SlateConst(
    unsafe { core::mem::zeroed() },
);

// VMA basic access permission flags
// max locked-in-memory address space
fn vma_next(vmi: *mut vma_iterator) -> *mut vm_area_struct {
    // Uses mas_find() to get the first VMA when the iterator starts.
    // Calling mas_next() could skip the first entry.
    unsafe {
        mas_find(
            core::ptr::addr_of_mut!((*vmi).mas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        ) as *mut vm_area_struct
    }
}

fn vma_is_attached(vma: *mut vm_area_struct) -> bool {
    refcount_read(
        unsafe { core::ptr::addr_of_mut!((*vma).vm_refcnt) as *const refcount_struct },
    ) != 0
}

fn vma_assert_attached(vma: *mut vm_area_struct) {
    let __ret_warn_once: i32 = !vma_is_attached(vma) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__1197 }) != 0)) != 0 {
        unsafe {
            __warned__1197 = 1;
        }
        WARN_ON!(1i32);
    }
    (__ret_warn_once != 0) as i64;
}

static mut __warned__1197: i32 = unsafe { core::mem::zeroed() };

fn vma_assert_detached(vma: *mut vm_area_struct) {
    let __ret_warn_once: i32 = vma_is_attached(vma) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__1202 }) != 0)) != 0 {
        unsafe {
            __warned__1202 = 1;
        }
        WARN_ON__2!(1i32);
    }
    (__ret_warn_once != 0) as i64;
}

static mut __warned__1202: i32 = unsafe { core::mem::zeroed() };

fn vma_mark_detached(vma: *mut vm_area_struct) {
    vma_assert_write_locked(vma);
    vma_assert_attached(vma);
    // We are the only writer, so no need to use vma_refcount_put().
    if unlikely!(
        !refcount_dec_and_test(unsafe { core::ptr::addr_of_mut!((*vma).vm_refcnt) })
    ) != 0 {
        // Reader must have temporarily raised vm_refcnt but it will
        // drop it without using the vma since vma is write-locked.
    }
}

// These are defined in vma.h, but sadly vm_stat_account() is referenced by
// kernel/fork.c, so we have to these broadly available there, and temporarily
// define them here to resolve the dependency cycle.
fn vma_iter_set(vmi: *mut vma_iterator, addr: u64) {
    mas_set(unsafe { core::ptr::addr_of_mut!((*vmi).mas) }, addr);
}

fn vma_is_anonymous(vma: *const vm_area_struct) -> bool {
    unsafe { (*vma).vm_ops.is_null() }
}

// Defined in vma.h, so temporarily define here to avoid circular dependency.
fn vma_assert_can_modify(vma: *mut vm_area_struct) {
    if vma_is_attached(vma) {
        vma_assert_write_locked(vma);
    }
}

fn assert_sane_pgoff(vma: *mut vm_area_struct, pgoff: u64) {
    // nommu doesn't set a virtual pgoff for anon VMAs.
    if IS_ENABLED!() == 0 {
        return;
    }
    // File-backed VMAs have arbitrary page offset (either page offset into
    // file or for pfnmap the PFN of the start of the range or drivers may
    // set arbitrary page offset).
    if !vma_is_anonymous(vma as *const vm_area_struct) {
        return;
    }
    // MAP_PRIVATE-/dev/zero is anon, non-NULL vm_file, but has file pgoff.
    if !unsafe { (*vma).vm_file.is_null() } {
        return;
    }
    // If faulted in, could have been remapped.
    if !unsafe { (*vma).anon_vma.is_null() } {
        return;
    }
    // OK this is really an anon VMA - expect virtual page offset.
    let __ret_warn_once: i32 = (pgoff
        != (unsafe { (*vma).__slate_anon_0.__slate_anon_0.vm_start }) >> PAGE_SHIFT)
        as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__277 }) != 0)) != 0 {
        unsafe {
            __warned__277 = 1;
        }
        WARN_ON__3!(1i32);
    }
    (__ret_warn_once != 0) as i64;
}

static mut __warned__277: i32 = unsafe { core::mem::zeroed() };

fn vma_set_pgoff(vma: *mut vm_area_struct, pgoff: u64) {
    vma_assert_can_modify(vma);
    assert_sane_pgoff(vma, pgoff);
    unsafe {
        (*vma).vm_pgoff = pgoff;
    }
}

fn __vma_set_anon_pgoff(vma: *mut vm_area_struct, pgoff: u64) {
    unsafe {
        (*vma).__vm_anon_pgoff_hi = (pgoff >> 32i32) as u32;
        (*vma).__vm_anon_pgoff_lo = (pgoff & GENMASK__3!(31i32, 0i32)) as u32;
    }
}

fn vma_set_anon_pgoff(vma: *mut vm_area_struct, pgoff: u64) {
    vma_assert_can_modify(vma);
    __vma_set_anon_pgoff(vma, pgoff);
}

#[unsafe(no_mangle)]
static mut fail_prealloc: bool = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
static mut dummy_anon_vma: anon_vma = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
static mut __current: task_struct = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
static mut mmap_min_addr: u64 = 65536;

#[unsafe(no_mangle)]
static mut dac_mmap_min_addr: u64 = 65536;

#[unsafe(no_mangle)]
static mut stack_guard_gap: u64 = 256u64 << 12i32;

pub fn alloc_vma(
    mm: *mut mm_struct,
    start: u64,
    end: u64,
    pgoff: u64,
    vma_flags: __SlateRecord_vma_internal_h_44,
) -> *mut vm_area_struct {
    let vma: *mut vm_area_struct = vm_area_alloc(mm);
    if vma.is_null() {
        return core::ptr::null_mut::<vm_area_struct>();
    }
    unsafe {
        (*vma).__slate_anon_0.__slate_anon_0.vm_start = start;
        (*vma).__slate_anon_0.__slate_anon_0.vm_end = end;
    }
    vma_set_pgoff(vma, pgoff);
    vma_set_anon_pgoff(vma, start >> PAGE_SHIFT);
    unsafe {
        (*vma).__slate_anon_3.flags = vma_flags;
    }
    vma_assert_detached(vma);
    vma
}

pub fn detach_free_vma(vma: *mut vm_area_struct) {
    vma_mark_detached(vma);
    vm_area_free(vma);
}

pub fn alloc_and_link_vma(
    mm: *mut mm_struct,
    start: u64,
    end: u64,
    pgoff: u64,
    vma_flags: __SlateRecord_vma_internal_h_44,
) -> *mut vm_area_struct {
    let vma: *mut vm_area_struct = alloc_vma(mm, start, end, pgoff, vma_flags);
    if vma.is_null() {
        return core::ptr::null_mut::<vm_area_struct>();
    }
    if attach_vma(mm, vma) != 0 {
        detach_free_vma(vma);
        return core::ptr::null_mut::<vm_area_struct>();
    }
    // Reset this counter which we use to track whether writes have
    // begun. Linking to the tree will have caused this to be incremented,
    // which means we will get a false positive otherwise.
    unsafe {
        (*vma).vm_lock_seq = 2147483647u32.wrapping_mul(2u32).wrapping_add(1);
    }
    vma
}

pub fn reset_dummy_anon_vma() {
    unsafe {
        dummy_anon_vma.was_cloned = false;
        dummy_anon_vma.was_unlinked = false;
    }
}

pub fn cleanup_mm(mm: *mut mm_struct, vmi: *mut vma_iterator) -> i32 {
    let mut count: i32 = 0;
    unsafe {
        fail_prealloc = false;
    }
    reset_dummy_anon_vma();
    vma_iter_set(vmi, 0u64);
    loop {
        let __v0: *mut vm_area_struct = vma_next(vmi);
        let vma: *mut vm_area_struct = __v0;
        if __v0.is_null() {
            break;
        }
        detach_free_vma(vma);
        count += 1;
    }
    mtree_destroy(unsafe { core::ptr::addr_of_mut!((*mm).mm_mt) });
    unsafe {
        (*mm).map_count = 0;
    }
    count
}

pub fn vma_write_started(vma: *mut vm_area_struct) -> bool {
    let seq: i32 = unsafe { (*vma).vm_lock_seq as i32 };
    // We reset after each check.
    unsafe {
        (*vma).vm_lock_seq = 2147483647u32.wrapping_mul(2u32).wrapping_add(1);
    }
    // The vma_start_write() stub simply increments this value.
    seq > -1
}

pub fn __vma_set_dummy_anon_vma(
    vma: *mut vm_area_struct,
    avc: *mut anon_vma_chain,
    anon_vma: *mut anon_vma,
) {
    unsafe {
        (*vma).anon_vma = anon_vma;
    }
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*vma).anon_vma_chain) });
    unsafe {
        list_add(
            core::ptr::addr_of_mut!((*avc).same_vma),
            core::ptr::addr_of_mut!((*vma).anon_vma_chain),
        )
    };
    unsafe {
        (*avc).anon_vma = (*vma).anon_vma;
    }
}

pub fn vma_set_dummy_anon_vma(vma: *mut vm_area_struct, avc: *mut anon_vma_chain) {
    __vma_set_dummy_anon_vma(vma, avc, core::ptr::addr_of_mut!(dummy_anon_vma));
}

pub fn get_current() -> *mut task_struct {
    core::ptr::addr_of_mut!(__current)
}

pub fn rlimit(limit: u32) -> u64 {
    -1i32 as u64
}
