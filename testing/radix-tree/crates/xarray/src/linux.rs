
//! SPDX-License-Identifier: GPL-2.0
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
//! We need to compute the minimum and maximum values representable in a given
//! type. These macros may also be useful elsewhere. It would seem more obvious
//! to do something like:
//!
//! #define type_min(T) (T)(is_signed_type(T) ? (T)1 << (8*sizeof(T)-1) : 0)
//! #define type_max(T) (T)(is_signed_type(T) ? ((T)1 << (8*sizeof(T)-1)) - 1 : ~(T)0)
//!
//! Unfortunately, the middle expressions, strictly speaking, have
//! undefined behaviour, and at least some versions of gcc warn about
//! the type_max expression (but not if -fsanitize=undefined is in
//! effect; in that case, the warning is deferred to runtime...).
//!
//! The slightly excessive casting in type_min is to make sure the
//! macros also produce sensible values for the exotic type _Bool. [The
//! overflow checkers only almost work for _Bool, but that's
//! a-feature-not-a-bug, since people shouldn't be doing arithmetic on
//! _Bools. Besides, the gcc builtins don't allow _Bool* as third
//! argument.]
//!
//! Idea stolen from
//! https://mail-index.netbsd.org/tech-misc/2007/02/05/0000.html -
//! credit to Christian Biere.
//! Generate a mask for the specified type @t. Additional checks are made to
//! guarantee the value returned fits in that type, relying on
//! -Wshift-count-overflow compiler check to detect incompatible arguments.
//! For example, all these create build errors or warnings:
//!
//! - GENMASK(15, 20): wrong argument order
//! - GENMASK(72, 15): doesn't fit unsigned long
//! - GENMASK_U32(33, 15): doesn't fit in a u32
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! ffz - find first zero in word.
//! @word: The word to search
//!
//! Undefined if no zero exists, so code should check against ~0UL first.
//! Compile time versions of __arch_hweightN()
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
//! SPDX-License-Identifier: GPL-2.0
//! Getting something that works in C and CPP for an arg that may or may
//! not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
//! we match on the placeholder define, insert the "0," for arg1 and generate
//! the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
//! When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
//! the last step cherry picks the 2nd arg, we get a zero.
//! Keep unconverted code working
use crate::__slate_types::__SlateRecord_pthreadtypes_h_32;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__SlateRecord_slab_h_127;
use crate::__slate_types::__SlateRecord_x86_h_50;
use crate::__slate_types::__SlateRecord_x86_h_51;
use crate::__slate_types::__SlateRecord_x86_h_52;
use crate::__slate_types::__SlateRecord_x86_h_53;
use crate::__slate_types::__SlateRecord_xarray_h_1175;
use crate::__slate_types::__SlateRecord_xarray_h_1180;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::kmem_cache;
use crate::__slate_types::kmem_cache_args;
use crate::__slate_types::list_head;
use crate::__slate_types::list_lru;
use crate::__slate_types::rcu_head;
use crate::__slate_types::slab_sheaf;
use crate::__slate_types::xa_node;
use crate::__slate_types::xarray;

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
// Caller can reclaim
// IS_BUILTIN(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y', 0
// otherwise. For boolean options, this is equivalent to
// IS_ENABLED(CONFIG_FOO).
// IS_MODULE(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'm', 0
// otherwise.  CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1" in
// autoconf.h.
// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
// 0 otherwise.  Note that CONFIG_FOO=y results in "#define CONFIG_FOO 1" in
// autoconf.h, while CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1".
// The bottom two bits of the slot determine how the remaining bits in the
// slot are interpreted:
//
// 00 - data pointer
// 10 - internal entry
// x1 - value entry
//
// The internal entry may be a pointer to the next level in the tree, a
// sibling entry, or an indicator that the entry in this slot has been moved
// to another location in the tree and the lookup should be restarted.  While
// NULL fits the 'data pointer' pattern, it means that there is no entry in
// the tree for this index (no matter what level of the tree it is found at).
// This means that storing a NULL entry in the tree is the same as deleting
// the entry from the tree.
macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

const POISON_FREE: i32 = 0x6bi32;

macro_rules! SLAB_PANIC {
    () => {
        __SLAB_FLAG_BIT!(_SLAB_PANIC as i32)
    };
}

macro_rules! UL {
    () => {
        _UL!()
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

macro_rules! __SLAB_FLAG_BIT {
    ($nr:expr) => {
        1u32 << $nr
    };
}

macro_rules! kmem_cache_create {
    ($__name:expr, $__object_size:expr, $__args:expr, $__VA_ARGS____0:expr) => {
        __kmem_cache_create(
            ($__name) as *const i8,
            ($__object_size) as u32,
            ($__args) as u32,
            $__VA_ARGS____0,
            None,
        )
    };
}

macro_rules! max__2 {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u32;
            let mut _max1: u32 = $x;
            let mut _max2: u32 = $y;
            core::ptr::addr_of_mut!(_max1) == core::ptr::addr_of_mut!(_max2);
            __v = if _max1 > _max2 { _max1 } else { _max2 };
            __v
        }
    };
}

unsafe extern "C" {
    static mut kmalloc_verbose: i32;
    fn pthread_mutex_init(
        arg0: *mut __SlateRecord_pthreadtypes_h_67,
        arg1: *const __SlateRecord_pthreadtypes_h_32,
    ) -> i32;
    fn pthread_mutex_lock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
    fn pthread_mutex_unlock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
}

fn kmem_cache_alloc(cachep: *mut kmem_cache, flags: i32) -> *mut () {
    kmem_cache_alloc_lru(cachep, core::ptr::null_mut::<list_lru>(), flags)
}

fn __kmem_cache_default_args(
    name: &i8,
    size: u32,
    args: &kmem_cache_args,
    flags: u32,
) -> *mut kmem_cache {
    let kmem_default_args: kmem_cache_args = kmem_cache_args {
        ..kmem_cache_args::ZERO
    };
    __kmem_cache_create_args(name as *const i8, size, &kmem_default_args, flags)
}

fn __kmem_cache_create(
    name: *const i8,
    size: u32,
    align: u32,
    flags: u32,
    ctor: Option<unsafe extern "C-unwind" fn(*mut ())>,
) -> *mut kmem_cache {
    let kmem_args: kmem_cache_args = kmem_cache_args {
        align: align,
        ctor: ctor,
        ..kmem_cache_args::ZERO
    };
    __kmem_cache_create_args(name, size, &kmem_args, flags)
}

#[unsafe(no_mangle)]
static mut preempt_count: i32 = unsafe { core::mem::zeroed() };

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const _SLAB_PANIC: u32 = 2;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[inline(always)]
fn __uatomic_inc(addr: *mut (), len: i32) {
    match len {
        1 => {
            unsafe {
                core::arch::asm!(
                    "lock; incb ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_50,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        2 => {
            unsafe {
                core::arch::asm!(
                    "lock; incw ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_51,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        4 => {
            unsafe {
                core::arch::asm!(
                    "lock; incl ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_52,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        8 => {
            unsafe {
                core::arch::asm!(
                    "lock; incq ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_53,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        _ => {}
    }
    return;
}

#[inline(always)]
fn __uatomic_dec(addr: *mut (), len: i32) {
    match len {
        1 => {
            unsafe {
                core::arch::asm!(
                    "lock; decb ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_50,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        2 => {
            unsafe {
                core::arch::asm!(
                    "lock; decw ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_51,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        4 => {
            unsafe {
                core::arch::asm!(
                    "lock; decl ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_52,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        8 => {
            unsafe {
                core::arch::asm!(
                    "lock; decq ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_53,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        _ => {}
    }
    return;
}

use slate_support::malloc;
use slate_support::calloc;
use slate_support::free;
use slate_support::posix_memalign;

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
#[unsafe(no_mangle)]
static mut test_verbose: i32 = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
static mut nr_allocated: i32 = unsafe { core::mem::zeroed() };

pub fn kmem_cache_set_callback(
    cachep: *mut kmem_cache,
    callback: Option<unsafe extern "C-unwind" fn(*mut ())>,
) {
    unsafe {
        (*cachep).callback = callback;
    }
}

pub fn kmem_cache_set_private(cachep: *mut kmem_cache, private: *mut ()) {
    unsafe {
        (*cachep).private = private;
    }
}

pub fn kmem_cache_set_non_kernel(cachep: *mut kmem_cache, val: u32) {
    unsafe {
        (*cachep).non_kernel = val;
    }
}

pub fn kmem_cache_get_alloc(cachep: *mut kmem_cache) -> u64 {
    unsafe { ((*cachep).size as u64).wrapping_mul((*cachep).nr_allocated) }
}

#[unsafe(no_mangle)]
extern "C-unwind" fn kmem_cache_nr_allocated(cachep: *mut kmem_cache) -> u64 {
    unsafe { (*cachep).nr_allocated }
}

#[unsafe(no_mangle)]
extern "C-unwind" fn kmem_cache_nr_tallocated(cachep: *mut kmem_cache) -> u64 {
    unsafe { (*cachep).nr_tallocated }
}

pub fn kmem_cache_zero_nr_tallocated(cachep: *mut kmem_cache) {
    unsafe {
        (*cachep).nr_tallocated = 0;
    }
}

pub fn kmem_cache_alloc_lru(
    cachep: *mut kmem_cache,
    lru: *mut list_lru,
    gfp: i32,
) -> *mut () {
    let mut p: *mut () = core::ptr::null_mut();
    if unsafe { (*cachep).exec_callback } {
        if (unsafe { (*cachep).callback }) != None {
            unsafe { (*cachep).callback.unwrap()((*cachep).private) };
        }
        unsafe {
            (*cachep).exec_callback = false;
        }
    }
    if (gfp as u32) & ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32) as u32) == 0 {
        if (unsafe { (*cachep).non_kernel }) == 0 {
            if (unsafe { (*cachep).callback }) != None {
                unsafe {
                    (*cachep).exec_callback = true;
                }
            }
            return core::ptr::null_mut::<()>();
        }
        unsafe {
            (*cachep).non_kernel = (*cachep).non_kernel.wrapping_sub(1);
        }
    }
    unsafe { pthread_mutex_lock(core::ptr::addr_of_mut!((*cachep).lock)) };
    if (unsafe { (*cachep).nr_objs }) != 0 {
        let node: *mut xa_node = unsafe { (*cachep).objs as *mut xa_node };
        unsafe {
            (*cachep).nr_objs -= 1;
            (*cachep).objs = (*node).parent as *mut ();
        }
        unsafe { pthread_mutex_unlock(core::ptr::addr_of_mut!((*cachep).lock)) };
        unsafe {
            (*node).parent = core::ptr::null_mut::<xa_node>();
        }
        p = node as *mut ();
    } else {
        unsafe { pthread_mutex_unlock(core::ptr::addr_of_mut!((*cachep).lock)) };
        if (unsafe { (*cachep).align }) != 0 {
            if (unsafe {
                posix_memalign(
                    core::ptr::addr_of_mut!(p) as *mut *mut core::ffi::c_void,
                    (*cachep).align as usize,
                    (*cachep).size as usize,
                ) as i32
            }) < 0 {
                return core::ptr::null_mut::<()>();
            }
        } else {
            p = unsafe { malloc((*cachep).size as usize) as *mut () };
        }
        if (unsafe { (*cachep).ctor }) != None {
            unsafe { (*cachep).ctor.unwrap()(p) };
        } else {
            if (gfp as u32) & ((BIT!(___GFP_ZERO_BIT as i32) as u32) as u32) != 0 {
                unsafe {
                    core::ptr::write_bytes(p as *mut u8, 0u8, (*cachep).size as usize)
                };
            }
        }
    }
    __uatomic_inc(
        unsafe { core::ptr::addr_of_mut!((*cachep).nr_allocated) as *mut () },
        core::mem::size_of::<u64>() as i32,
    );
    __uatomic_inc(
        core::ptr::addr_of_mut!(nr_allocated) as *mut (),
        core::mem::size_of::<i32>() as i32,
    );
    __uatomic_inc(
        unsafe { core::ptr::addr_of_mut!((*cachep).nr_tallocated) as *mut () },
        core::mem::size_of::<u64>() as i32,
    );
    if (unsafe { kmalloc_verbose }) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe { slate_support::printf(c"Allocating %p from slab\n".as_ptr(), p) };
        slate_support::__slate_flush_stdout();
    }
    p
}

fn __kmem_cache_free_locked(cachep: *mut kmem_cache, objp: *mut ()) {
    assert!(!objp.is_null());
    if (unsafe { (*cachep).nr_objs }) > 10 || (unsafe { (*cachep).align }) != 0 {
        unsafe {
            core::ptr::write_bytes(
                objp as *mut u8,
                POISON_FREE as u8,
                (*cachep).size as usize,
            )
        };
        unsafe { free(objp as *mut core::ffi::c_void) };
    } else {
        let node: *mut xa_node = objp as *mut xa_node;
        unsafe {
            (*cachep).nr_objs += 1;
            (*node).parent = (*cachep).objs as *mut xa_node;
            (*cachep).objs = node as *mut ();
        }
    }
}

fn kmem_cache_free_locked(cachep: *mut kmem_cache, objp: *mut ()) {
    __uatomic_dec(
        core::ptr::addr_of_mut!(nr_allocated) as *mut (),
        core::mem::size_of::<i32>() as i32,
    );
    __uatomic_dec(
        unsafe { core::ptr::addr_of_mut!((*cachep).nr_allocated) as *mut () },
        core::mem::size_of::<u64>() as i32,
    );
    if (unsafe { kmalloc_verbose }) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe { slate_support::printf(c"Freeing %p to slab\n".as_ptr(), objp) };
        slate_support::__slate_flush_stdout();
    }
    __kmem_cache_free_locked(cachep, objp);
}

pub fn kmem_cache_free(cachep: *mut kmem_cache, objp: *mut ()) {
    unsafe { pthread_mutex_lock(core::ptr::addr_of_mut!((*cachep).lock)) };
    kmem_cache_free_locked(cachep, objp);
    unsafe { pthread_mutex_unlock(core::ptr::addr_of_mut!((*cachep).lock)) };
}

pub fn kmem_cache_free_bulk(cachep: *mut kmem_cache, size: u64, list: *mut *mut ()) {
    if (unsafe { kmalloc_verbose }) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"Bulk free %p[0-%zu]\n".as_ptr(),
                list,
                size.wrapping_sub(1),
            )
        };
        slate_support::__slate_flush_stdout();
    }
    if unsafe { (*cachep).exec_callback } {
        if (unsafe { (*cachep).callback }) != None {
            unsafe { (*cachep).callback.unwrap()((*cachep).private) };
        }
        unsafe {
            (*cachep).exec_callback = false;
        }
    }
    unsafe { pthread_mutex_lock(core::ptr::addr_of_mut!((*cachep).lock)) };
    let mut i: i32 = 0;
    while (i as u64) < size {
        kmem_cache_free_locked(cachep, unsafe { *list.offset(i as isize) });
        i += 1;
    }
    unsafe { pthread_mutex_unlock(core::ptr::addr_of_mut!((*cachep).lock)) };
}

fn kmem_cache_shrink(cachep: &kmem_cache) {}

fn kmem_cache_alloc_bulk(
    cachep: *mut kmem_cache,
    gfp: u32,
    mut size: u64,
    p: *mut *mut (),
) -> bool {
    let mut i: u64 = 0;
    if (unsafe { kmalloc_verbose }) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe { slate_support::printf(c"Bulk alloc %zu\n".as_ptr(), size) };
        slate_support::__slate_flush_stdout();
    }
    unsafe { pthread_mutex_lock(core::ptr::addr_of_mut!((*cachep).lock)) };
    if (unsafe { (*cachep).nr_objs as u64 }) >= size {
        i = 0;
        while i < size {
            if gfp & ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32) as u32) == 0 {
                if (unsafe { (*cachep).non_kernel }) == 0 {
                    break;
                }
                unsafe {
                    (*cachep).non_kernel = (*cachep).non_kernel.wrapping_sub(1);
                }
            }
            let node: *mut xa_node = unsafe { (*cachep).objs as *mut xa_node };
            unsafe {
                (*cachep).nr_objs -= 1;
                (*cachep).objs = (*node).parent as *mut ();
                *p.add(i as usize) = node as *mut ();
                (*node).parent = core::ptr::null_mut::<xa_node>();
            }
            i = i.wrapping_add(1);
        }
        unsafe { pthread_mutex_unlock(core::ptr::addr_of_mut!((*cachep).lock)) };
    } else {
        unsafe { pthread_mutex_unlock(core::ptr::addr_of_mut!((*cachep).lock)) };
        i = 0;
        while i < size {
            if gfp & ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32) as u32) == 0 {
                if (unsafe { (*cachep).non_kernel }) == 0 {
                    break;
                }
                unsafe {
                    (*cachep).non_kernel = (*cachep).non_kernel.wrapping_sub(1);
                }
            }
            if (unsafe { (*cachep).align }) != 0 {
                if (unsafe {
                    posix_memalign(
                        p.add(i as usize) as *mut *mut core::ffi::c_void,
                        (*cachep).align as usize,
                        (*cachep).size as usize,
                    ) as i32
                }) < 0 {
                    break;
                }
            } else {
                unsafe {
                    *p.add(i as usize) = malloc((*cachep).size as usize) as *mut ();
                }
                if unsafe { (*p.add(i as usize)).is_null() } {
                    break;
                }
            }
            if (unsafe { (*cachep).ctor }) != None {
                unsafe { (*cachep).ctor.unwrap()(*p.add(i as usize)) };
            } else {
                if gfp & ((BIT!(___GFP_ZERO_BIT as i32) as u32) as u32) != 0 {
                    unsafe {
                        core::ptr::write_bytes(
                            *p.add(i as usize) as *mut u8,
                            0u8,
                            (*cachep).size as usize,
                        )
                    };
                }
            }
            i = i.wrapping_add(1);
        }
    }
    if i < size {
        size = i;
        unsafe { pthread_mutex_lock(core::ptr::addr_of_mut!((*cachep).lock)) };
        i = 0;
        while i < size {
            __kmem_cache_free_locked(cachep, unsafe { *p.add(i as usize) });
            i = i.wrapping_add(1);
        }
        unsafe { pthread_mutex_unlock(core::ptr::addr_of_mut!((*cachep).lock)) };
        if (unsafe { (*cachep).callback }) != None {
            unsafe {
                (*cachep).exec_callback = true;
            }
        }
        return false;
    }
    i = 0;
    while i < size {
        __uatomic_inc(
            core::ptr::addr_of_mut!(nr_allocated) as *mut (),
            core::mem::size_of::<i32>() as i32,
        );
        __uatomic_inc(
            unsafe { core::ptr::addr_of_mut!((*cachep).nr_allocated) as *mut () },
            core::mem::size_of::<u64>() as i32,
        );
        __uatomic_inc(
            unsafe { core::ptr::addr_of_mut!((*cachep).nr_tallocated) as *mut () },
            core::mem::size_of::<u64>() as i32,
        );
        if (unsafe { kmalloc_verbose }) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Allocating %p from slab\n".as_ptr(),
                    *p.add(i as usize),
                )
            };
            slate_support::__slate_flush_stdout();
        }
        i = i.wrapping_add(1);
    }
    true
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn __kmem_cache_create_args(
    name: *const i8,
    size: u32,
    args: &kmem_cache_args,
    flags: u32,
) -> *mut kmem_cache {
    let ret: *mut kmem_cache = unsafe {
        (malloc((core::mem::size_of::<kmem_cache>() as u64) as usize) as *mut ())
            as *mut kmem_cache
    };
    unsafe {
        pthread_mutex_init(
            core::ptr::addr_of_mut!((*ret).lock),
            core::ptr::null::<__SlateRecord_pthreadtypes_h_32>(),
        )
    };
    unsafe {
        (*ret).size = size;
        (*ret).align = (*args).align;
        (*ret).sheaf_capacity = (*args).sheaf_capacity;
        (*ret).nr_objs = 0;
        (*ret).nr_allocated = 0;
        (*ret).nr_tallocated = 0;
        (*ret).objs = core::ptr::null_mut::<()>();
        (*ret).ctor = (*args).ctor;
        (*ret).non_kernel = 0;
        (*ret).exec_callback = false;
        (*ret).callback = None;
        (*ret).private = core::ptr::null_mut::<()>();
    }
    ret
}

pub fn kmem_cache_prefill_sheaf(
    s: *mut kmem_cache,
    gfp: u32,
    size: u32,
) -> *mut slab_sheaf {
    if unsafe { (*s).exec_callback } {
        if (unsafe { (*s).callback }) != None {
            unsafe { (*s).callback.unwrap()((*s).private) };
        }
        unsafe {
            (*s).exec_callback = false;
        }
    }
    let capacity: u32 = unsafe { max__2!(size, (*s).sheaf_capacity) };
    let sheaf: *mut slab_sheaf = unsafe {
        (calloc(
            1u64 as usize,
            32u64
                .wrapping_add(
                    (core::mem::size_of::<*mut ()>() as u64)
                        .wrapping_mul(capacity as u64),
                ) as usize,
        ) as *mut ()) as *mut slab_sheaf
    };
    if sheaf.is_null() {
        return core::ptr::null_mut::<slab_sheaf>();
    }
    unsafe {
        (*sheaf).cache = s;
        (*sheaf).__slate_anon_0.capacity = capacity;
        (*sheaf).size = size;
    }
    if !kmem_cache_alloc_bulk(
        s,
        gfp,
        size as u64,
        unsafe { core::ptr::addr_of_mut!((*sheaf).objects) as *mut *mut () },
    ) {
        unsafe { free(sheaf as *mut core::ffi::c_void) };
        return core::ptr::null_mut::<slab_sheaf>();
    }
    sheaf
}

pub fn kmem_cache_refill_sheaf(
    s: *mut kmem_cache,
    gfp: u32,
    sheafp: *mut *mut slab_sheaf,
    size: u32,
) -> i32 {
    let mut sheaf: *mut slab_sheaf = unsafe { *sheafp };
    if (unsafe { (*sheaf).size }) >= size {
        return 0;
    }
    if size > unsafe { (*sheaf).__slate_anon_0.capacity } {
        sheaf = kmem_cache_prefill_sheaf(s, gfp, size);
        if sheaf.is_null() {
            return -(slate_support::ENOMEM as i32);
        }
        kmem_cache_return_sheaf(s, gfp, unsafe { *sheafp });
        unsafe {
            *sheafp = sheaf;
        }
        return 0;
    }
    if !kmem_cache_alloc_bulk(
        s,
        gfp,
        size.wrapping_sub(unsafe { (*sheaf).size }) as u64,
        unsafe {
            (core::ptr::addr_of_mut!((*sheaf).objects) as *mut *mut ())
                .add((*sheaf).size as usize)
        },
    ) {
        return -(slate_support::ENOMEM as i32);
    }
    unsafe {
        (*sheaf).size = size;
    }
    0
}

pub fn kmem_cache_return_sheaf(s: *mut kmem_cache, gfp: u32, sheaf: *mut slab_sheaf) {
    if (unsafe { (*sheaf).size }) != 0 {
        unsafe {
            kmem_cache_free_bulk(
                s,
                (*sheaf).size as u64,
                (core::ptr::addr_of_mut!((*sheaf).objects) as *mut *mut ()).add(0),
            )
        };
    }
    unsafe { free(sheaf as *mut core::ffi::c_void) };
}

pub fn kmem_cache_alloc_from_sheaf(
    s: *mut kmem_cache,
    gfp: u32,
    sheaf: *mut slab_sheaf,
) -> *mut () {
    if (unsafe { (*sheaf).size }) == 0 {
        println!("Nothing left in sheaf!");
        return core::ptr::null_mut::<()>();
    }
    let __v0: u32 = unsafe { (*sheaf).size.wrapping_sub(1) };
    unsafe {
        (*sheaf).size = __v0;
    }
    let obj: *mut () = unsafe {
        *(core::ptr::addr_of_mut!((*sheaf).objects) as *mut *mut ()).add(__v0 as usize)
    };
    unsafe {
        *(core::ptr::addr_of_mut!((*sheaf).objects) as *mut *mut ())
            .add((*sheaf).size as usize) = core::ptr::null_mut::<()>();
    }
    obj
}

/// Test the test infrastructure for kem_cache_alloc/free and bulk counterparts.
pub fn test_kmem_cache_bulk() {
    let mut list: __SlateAlign16<[*mut (); 12]> = __SlateAlign16([0 as *mut (); 12]);
    // Testing the bulk allocators without aligned kmem_cache to force the
    // bulk alloc/free to reuse
    unsafe {
        test_cache = kmem_cache_create!(
            c"test_cache".as_ptr() as *mut i8,
            256i32,
            0i32,
            SLAB_PANIC!()
        );
    }
    for i in 0i32..5i32 {
        list.0[i as usize] = kmem_cache_alloc(
            unsafe { test_cache },
            ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32) as u32) as i32,
        );
    }
    for i in 0i32..5i32 {
        kmem_cache_free(unsafe { test_cache }, list.0[i as usize]);
    }
    assert!((unsafe { (*test_cache).nr_objs }) == 5);
    kmem_cache_alloc_bulk(
        unsafe { test_cache },
        (BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32) as u32,
        5u64,
        list.0.as_mut_ptr(),
    );
    kmem_cache_free_bulk(unsafe { test_cache }, 5u64, list.0.as_mut_ptr());
    for i in 0i32..12i32 {
        list.0[i as usize] = kmem_cache_alloc(
            unsafe { test_cache },
            ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32) as u32) as i32,
        );
    }
    for i in 0i32..12i32 {
        kmem_cache_free(unsafe { test_cache }, list.0[i as usize]);
    }
    // The last free will not be kept around
    assert!((unsafe { (*test_cache).nr_objs }) == 11);
    // Aligned caches will immediately free
    unsafe {
        test_cache2 = kmem_cache_create!(
            c"test_cache2".as_ptr() as *mut i8,
            128i32,
            128i32,
            SLAB_PANIC!()
        );
    }
    kmem_cache_alloc_bulk(
        unsafe { test_cache2 },
        (BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32) as u32,
        10u64,
        list.0.as_mut_ptr(),
    );
    kmem_cache_free_bulk(unsafe { test_cache2 }, 10u64, list.0.as_mut_ptr());
    assert!((unsafe { (*test_cache2).nr_objs }) == 0);
}

static mut test_cache: *mut kmem_cache = unsafe { core::mem::zeroed() };

static mut test_cache2: *mut kmem_cache = unsafe { core::mem::zeroed() };
