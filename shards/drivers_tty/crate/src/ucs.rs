
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
//! SPDX-License-Identifier: GPL-2.0
//!
//! ucs.c - Universal Character Set processing
//! &a[0] degrades to a pointer: a different type from an array
//! kcsan_check_read - check regular read access for races
//!
//! @ptr: address of access
//! @size: size of access
//! static_assert - check integer constant expression at build time
//! @expr: expression to be checked
//!
//! static_assert() is a wrapper for the C11 _Static_assert, with a
//! little macro magic to make the message optional (defaulting to the
//! stringification of the tested expression).
//!
//! Contrary to BUILD_BUG_ON(), static_assert() can be used at global
//! scope, but requires the expression to be an integer constant
//! expression (i.e., it is not enough that __builtin_constant_p() is
//! true for expr).
//!
//! Also note that BUILD_BUG_ON() fails the build if the condition is
//! true, while static_assert() fails the build if the expression is
//! false.
// This header exists to force full rebuild when the compiler is upgraded.
//
// When fixdep scans this, it will find this string "CONFIG_CC_VERSION_TEXT"
// and add dependency on include/config/CC_VERSION_TEXT, which is touched
// by Kconfig when the version string from the compiler changes.
// Additional tree-wide dependencies start here.
// If any of the GCC plugins change, we need to rebuild everything that
// was built with them, as they may have changed their behavior and those
// behaviors may need to be synchronized across all translation units.
// If the randstruct seed itself changes (whether for GCC plugins or
// Clang), the entire tree needs to be rebuilt since the randomization of
// structures may change between compilation units if not.
// If any external changes affect Clang's integer wrapping sanitizer
// behavior, a full rebuild is needed as the coverage for wrapping types
// may have changed, which may impact the expected behaviors that should
// not differ between compilation units.
// The use of "&&" / "||" is limited in certain expressions.
// The following enable to calculate "and" / "or" with macro expansion only.
// Helper macros to use CONFIG_ options in C/CPP expressions. Note that
// these only work with boolean and tristate options.
// Getting something that works in C and CPP for an arg that may or may
// not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
// we match on the placeholder define, insert the "0," for arg1 and generate
// the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
// When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
// the last step cherry picks the 2nd arg, we get a zero.
// IS_BUILTIN(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y', 0
// otherwise. For boolean options, this is equivalent to
// IS_ENABLED(CONFIG_FOO).
// IS_MODULE(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'm', 0
// otherwise.  CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1" in
// autoconf.h.
// IS_REACHABLE(CONFIG_FOO) evaluates to 1 if the currently compiled
// code can call a function defined in code compiled based on CONFIG_FOO.
// This is similar to IS_ENABLED(), but returns false when invoked from
// built-in code when CONFIG_FOO is set to 'm'.
// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
// 0 otherwise.  Note that CONFIG_FOO=y results in "#define CONFIG_FOO 1" in
// autoconf.h, while CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1".
// __has_builtin is supported on gcc >= 10, clang >= 3 and icc >= 21.
// In the meantime, to support gcc < 10, we implement __has_builtin
// by hand.
// Indirect macros required for expanded argument pasting, eg. __LINE__.
// C23 introduces "auto" as a standard way to define type-inferred
// variables, but "auto" has been a (useless) keyword even since K&R C,
// so it has always been "namespace reserved."
//
// Until at some future time we require C23 support, we need the gcc
// extension __auto_type, but there is no reason to put that elsewhere
// in the source code.
// nothing
// sparse defines __CHECKER__; see Documentation/dev-tools/sparse.rst
//
// address spaces
// other
// Attributes
// Note: users of __always_inline currently do not write "inline" themselves,
// which seems to be required by gcc to apply the attribute according
// to its docs (and also "warning: always_inline function might not be
// inlinable [-Wattributes]" is emitted).
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-always_005finline-function-attribute
// clang: mentioned
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-cold-function-attribute
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Label-Attributes.html#index-cold-label-attribute
//
// When -falign-functions=N is in use, we must avoid the cold attribute as
// GCC drops the alignment for cold functions. Worse, GCC can implicitly mark
// callees of cold functions as cold themselves, so it's not sufficient to add
// __function_aligned here as that will not ensure that callees are correctly
// aligned.
//
// See:
//
//   https://lore.kernel.org/lkml/Y77%2FqVgvaJidFpYt@FVFF77S0Q05N
//   https://gcc.gnu.org/bugzilla/show_bug.cgi?id=88345#c9
// On x86-64 and arm64 targets, __preserve_most changes the calling convention
// of a function to make the code in the caller as unintrusive as possible. This
// convention behaves identically to the C calling convention on how arguments
// and return values are passed, but uses a different set of caller- and callee-
// saved registers.
//
// The purpose is to alleviates the burden of saving and recovering a large
// register set before and after the call in the caller.  This is beneficial for
// rarely taken slow paths, such as error-reporting functions that may be called
// from hot paths.
//
// Note: This may conflict with instrumentation inserted on function entry which
// does not use __preserve_most or equivalent convention (if in assembly). Since
// function tracing assumes the normal C calling convention, where the attribute
// is supported, __preserve_most implies notrace.  It is recommended to restrict
// use of the attribute to functions that should or already disable tracing.
//
// Optional: not supported by gcc.
//
// clang: https://clang.llvm.org/docs/AttributeReference.html#preserve-most
// Compiler specific macros.
// Some architectures need to provide custom definitions of macros provided
// by linux/compiler-*.h, and can do so using asm/compiler.h. We include that
// conditionally rather than using an asm-generic wrapper in order to avoid
// build failures if any C compilation, which will include this file via an
// -include argument in c_flags, occurs prior to the asm-generic wrappers being
// generated.
// it doesn't make sense on ARM (currently the only user of __naked)
// to trace naked functions because then mcount is called without
// stack and frame pointer being set up and there is no chance to
// restore the lr register to the value before mcount was called.
// Prefer gnu_inline, so that extern inline functions do not emit an
// externally visible function. This makes extern inline behave as per gnu89
// semantics rather than c99. This prevents multiple symbol definition errors
// of extern inline functions at link time.
// A lot of inline functions can cause havoc with function tracing.
// gcc provides both __inline__ and __inline as alternate spellings of
// the inline keyword, though the latter is undocumented. New kernel
// code should only use the inline spelling, but some existing code
// uses __inline__. Since we #define inline above, to ensure
// __inline__ has the same semantics, we need this #define.
//
// However, the spelling __inline is strictly reserved for referring
// to the bare keyword.
// GCC does not warn about unused static inline functions for -Wunused-function.
// Suppress the warning in clang as well by using __maybe_unused, but enable it
// for W=2 build. This will allow clang to find unused functions.
// Rather then using noinline to prevent stack consumption, use
// noinline_for_stack instead.  For documentation reasons.
// Use noinline_for_tracing for functions that should not be inlined.
// For tracing reasons.
// Sanitizer helper attributes: Because using __always_inline and
// __no_sanitize_* conflict, provide helper attributes that will either expand
// to __no_sanitize_* in compilation units where instrumentation is enabled
// (__SANITIZE_*__), or __always_inline in compilation units without
// instrumentation (__SANITIZE_*__ undefined).
//
// The assume attribute is used to indicate that a certain condition is
// assumed to be true. If this condition is violated at runtime, the behavior
// is undefined. Compilers may or may not use this indication to generate
// optimized code.
//
// Note that the clang documentation states that optimizers may react
// differently to this attribute, and this may even have a negative
// performance impact. Therefore this attribute should be used with care.
//
// Optional: only supported since gcc >= 13
// Optional: only supported since clang >= 19
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Statement-Attributes.html#index-assume-statement-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#id13
// Optional: only supported since gcc >= 15
// Optional: only supported since clang >= 18
//
//   gcc: https://gcc.gnu.org/bugzilla/show_bug.cgi?id=108896
// clang: https://clang.llvm.org/docs/AttributeReference.html#counted-by-counted-by-or-null-sized-by-sized-by-or-null
//
// __bdos on clang < 19.1.2 can erroneously return 0:
// https://github.com/llvm/llvm-project/pull/110497
//
// __bdos on clang < 19.1.3 can be off by 4:
// https://github.com/llvm/llvm-project/pull/112636
// Runtime track number of objects pointed to by a pointer member for use by
// CONFIG_FORTIFY_SOURCE and CONFIG_UBSAN_BOUNDS.
//
// Optional: only supported since gcc >= 16
// Optional: only supported since clang >= 22
//
//   gcc: https://gcc.gnu.org/pipermail/gcc-patches/2025-April/681727.html
// clang: https://clang.llvm.org/docs/AttributeReference.html#counted-by-counted-by-or-null-sized-by-sized-by-or-null
// Optional: only supported since gcc >= 15
// Optional: not supported by Clang
//
// gcc: https://gcc.gnu.org/bugzilla/show_bug.cgi?id=117178
// Apply __counted_by() when the Endianness matches to increase test coverage.
// This designates the minimum number of elements a passed array parameter must
// have. For example:
//
//     void some_function(u8 param[at_least 7]);
//
// If a caller passes an array with fewer than 7 elements, the compiler will
// emit a warning.
// Section for code which can't be instrumented at all
// The __cpuidle section is used twofold:
//
//  1) the original use -- identifying if a CPU is 'stuck' in idle state based
//     on it's instruction pointer. See cpu_in_idle().
//
//  2) supressing instrumentation around where cpuidle disables RCU; where the
//     function isn't strictly required for #1, this is interchangeable with
//     noinstr.
// The below symbols may be defined for one or more, but not ALL, of the above
// compilers. We don't consider that to be an error, so set them to nothing.
// For example, some of them are for compiler specific plugins.
// Any place that could be marked with the "alloc_size" attribute is also
// a place to be marked with the "malloc" attribute, except those that may
// be performing a _reallocation_, as that may alias the existing pointer.
// For these, use __realloc_size().
// When the size of an allocated object is needed, use the best available
// mechanism to find it. (For cases where sizeof() cannot be used.)
//
// Optional: only supported since gcc >= 12
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Object-Size-Checking.html
// clang: https://clang.llvm.org/docs/LanguageExtensions.html#evaluating-object-size
// Determine if an attribute has been applied to a variable.
// Using __annotated needs to check for __annotated being available,
// or negative tests may fail when annotation cannot be checked. For
// example, see the definition of __is_cstr().
// __flex_counter() - Get pointer to counter member for the given
//                    flexible array, if it was annotated with __counted_by()
// @FAM: Pointer to flexible array member of an addressable struct instance
//
// For example, with:
//
// 	struct foo {
// 		int counter;
// 		short array[] __counted_by(counter);
// 	} *p;
//
// __flex_counter(p->array) will resolve to &p->counter.
//
// Note that Clang may not allow this to be assigned to a separate
// variable; it must be used directly.
//
// If p->array is unannotated, this returns (void *)NULL.
// Some versions of gcc do not mark 'asm goto' volatile:
//
//  https://gcc.gnu.org/bugzilla/show_bug.cgi?id=103979
//
// We do it here by hand, because it doesn't hurt.
// Clang has trouble with constraints with multiple
// alternative behaviors ("g" , "rm" and "=rm").
// Use __typeof_unqual__() when available.
// Are two types/vars the same type (ignoring qualifiers)?
// __unqual_scalar_typeof(x) - Declare an unqualified scalar type, leaving
// 			       non-scalar types unchanged.
// __signed_scalar_typeof(x) - Declare a signed scalar type, leaving
// 			       non-scalar types unchanged.
// Is this type a native word size -- useful for atomic operations
// #ifdef __OPTIMIZE__ is only a good approximation; for instance "make
// CFLAGS_foo.o=-Og" defines __OPTIMIZE__, does not elide the conditional code
// and can break compilation with wrong error message(s). Combine with
// -U__OPTIMIZE__ when needed.
// 									 * __noreturn is needed to give the compiler enough			 * information to avoid certain possibly-uninitialized			 * warnings (regardless of the build failing).
// compiletime_assert - break build and emit msg if condition is false
// @condition: a compile-time constant condition to check
// @msg:       a message to emit if condition is false
//
// In tradition of POSIX assert, this macro will break the build if the
// supplied condition is *false*, emitting the supplied error message if the
// compiler has support to do so.
// Helpers for emitting diagnostics in pragmas.
// Useful shorthand for "is this condition known at compile-time?"
//
// Note that the condition may involve non-constant values,
// but the compiler may know enough about the details of the
// values to determine that the condition is statically true.
// Skipped when running bindgen due to a libclang issue;
// see https://github.com/rust-lang/rust-bindgen/issues/2244.
// Annotating a function/variable with __retain tells the compiler to place
// the object in its own section and set the flag SHF_GNU_RETAIN. This flag
// instructs the linker to retain the object during garbage-cleanup or LTO
// phases.
//
// Note that the __used macro is also used to prevent functions or data
// being optimized out, but operates at the compiler/IR-level and may still
// allow unintended removal of objects during linking.
//
// Optional: only supported since gcc >= 11, clang >= 13
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-retain-function-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#retain
/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__2 {
    () => {
        ((core::mem::size_of::<[ucs_width32; 167]>() as u64)
                / (core::mem::size_of::<ucs_width32>() as u64))
            .wrapping_add(__must_be_array__10!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__10 {
    () => {
        ((core::mem::size_of::<[ucs_recomposition; 71]>() as u64)
                / (core::mem::size_of::<ucs_recomposition>() as u64))
            .wrapping_add(__must_be_array__41!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__19 {
    () => {
        ((core::mem::size_of::<[ucs_width16; 262]>() as u64)
                / (core::mem::size_of::<ucs_width16>() as u64))
            .wrapping_add(__must_be_array__17!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__20 {
    () => {
        ((core::mem::size_of::<[ucs_page_desc; 48]>() as u64)
                / (core::mem::size_of::<ucs_page_desc>() as u64))
            .wrapping_add(__must_be_array__13!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__28 {
    () => {
        ((core::mem::size_of::<[ucs_width16; 262]>() as u64)
                / (core::mem::size_of::<ucs_width16>() as u64))
            .wrapping_add(__must_be_array__12!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__36 {
    () => {
        ((core::mem::size_of::<[ucs_width32; 167]>() as u64)
                / (core::mem::size_of::<ucs_width32>() as u64))
            .wrapping_add(__must_be_array__3!() as u64)
    };
}

const UCS_CP_SHIFT: i32 = 12i32;

macro_rules! UCS_IS_BMP {
    ($cp:expr) => {
        ($cp) <= 0xffff
    };
}

const UCS_NONBMP_BMP_BITS: i32 = 8i32;

const UCS_NONBMP_W2_FLAG: u32 = 1u32 << 11i32;

const UCS_PAGE_ENTRY_RANGE_MARKER: i32 = 0i32;

const UCS_RECOMPOSE_MAX_BASE: i32 = 0x0443i32;

const UCS_RECOMPOSE_MAX_MARK: i32 = 0x0327i32;

const UCS_RECOMPOSE_MIN_BASE: i32 = 0x0041i32;

const UCS_RECOMPOSE_MIN_MARK: i32 = 0x0300i32;

macro_rules! __must_be_array__3 {
    () => {
        core::mem::size_of::<__SlateRecord_ucs_c_134>() as i32
    };
}

macro_rules! __must_be_array__10 {
    () => {
        core::mem::size_of::<__SlateRecord_ucs_c_130>() as i32
    };
}

macro_rules! __must_be_array__12 {
    () => {
        core::mem::size_of::<__SlateRecord_ucs_c_118>() as i32
    };
}

macro_rules! __must_be_array__13 {
    () => {
        core::mem::size_of::<__SlateRecord_ucs_c_278>() as i32
    };
}

macro_rules! __must_be_array__17 {
    () => {
        core::mem::size_of::<__SlateRecord_ucs_c_114>() as i32
    };
}

macro_rules! __must_be_array__41 {
    () => {
        core::mem::size_of::<__SlateRecord_ucs_c_196>() as i32
    };
}

/// Optional: only supported since gcc >= 15, clang >= 19
///
///   gcc: https://gcc.gnu.org/onlinedocs/gcc/Other-Builtins.html#index-_005f_005fbuiltin_005fcounted_005fby_005fref
/// clang: https://clang.llvm.org/docs/LanguageExtensions.html#builtin-counted-by-ref
#[inline(always)]
fn __inline_bsearch(
    key: *const (),
    mut base: *const (),
    mut num: u64,
    size: u64,
    cmp: Option<unsafe extern "C" fn(*const (), *const ()) -> i32>,
) -> *mut () {
    let mut pivot: *const u8 = core::ptr::null();
    let mut result: i32 = 0;
    while num > 0 {
        pivot = unsafe {
            ((base as *const u8)
                .wrapping_offset((num >> 1i32).wrapping_mul(size) as isize) as *const ())
                as *const u8
        };
        result = unsafe { cmp.unwrap()(key, pivot as *const ()) };
        if result == 0 {
            return pivot as *mut ();
        }
        if result > 0 {
            base = pivot.wrapping_offset(size as isize) as *const ();
            num = num.wrapping_sub(1);
        }
        num >>= 1i32;
    }
    core::ptr::null_mut::<()>()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ucs_width16 {
    first: u16,
    last: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_ucs_c_114 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_ucs_c_118 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_ucs_c_130 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_ucs_c_134 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ucs_width32 {
    first: u32,
    last: u32,
}

static ucs_bmp_ranges: __SlateAlign16<[ucs_width16; 262]> = __SlateAlign16(
    [
        ucs_width16 {
            first: 0x00adu16,
            last: 0x00adu16,
        },
        ucs_width16 {
            first: 0x0300u16,
            last: 0x036fu16,
        },
        ucs_width16 {
            first: 0x0483u16,
            last: 0x0489u16,
        },
        ucs_width16 {
            first: 0x0591u16,
            last: 0x05bdu16,
        },
        ucs_width16 {
            first: 0x05bfu16,
            last: 0x05bfu16,
        },
        ucs_width16 {
            first: 0x05c1u16,
            last: 0x05c2u16,
        },
        ucs_width16 {
            first: 0x05c4u16,
            last: 0x05c5u16,
        },
        ucs_width16 {
            first: 0x05c7u16,
            last: 0x05c7u16,
        },
        ucs_width16 {
            first: 0x0600u16,
            last: 0x0605u16,
        },
        ucs_width16 {
            first: 0x0610u16,
            last: 0x061au16,
        },
        ucs_width16 {
            first: 0x061cu16,
            last: 0x061cu16,
        },
        ucs_width16 {
            first: 0x064bu16,
            last: 0x065fu16,
        },
        ucs_width16 {
            first: 0x0670u16,
            last: 0x0670u16,
        },
        ucs_width16 {
            first: 0x06d6u16,
            last: 0x06ddu16,
        },
        ucs_width16 {
            first: 0x06dfu16,
            last: 0x06e4u16,
        },
        ucs_width16 {
            first: 0x06e7u16,
            last: 0x06e8u16,
        },
        ucs_width16 {
            first: 0x06eau16,
            last: 0x06edu16,
        },
        ucs_width16 {
            first: 0x070fu16,
            last: 0x070fu16,
        },
        ucs_width16 {
            first: 0x0711u16,
            last: 0x0711u16,
        },
        ucs_width16 {
            first: 0x0730u16,
            last: 0x074au16,
        },
        ucs_width16 {
            first: 0x07a6u16,
            last: 0x07b0u16,
        },
        ucs_width16 {
            first: 0x07ebu16,
            last: 0x07f3u16,
        },
        ucs_width16 {
            first: 0x07fdu16,
            last: 0x07fdu16,
        },
        ucs_width16 {
            first: 0x0816u16,
            last: 0x0819u16,
        },
        ucs_width16 {
            first: 0x081bu16,
            last: 0x0823u16,
        },
        ucs_width16 {
            first: 0x0825u16,
            last: 0x0827u16,
        },
        ucs_width16 {
            first: 0x0829u16,
            last: 0x082du16,
        },
        ucs_width16 {
            first: 0x0859u16,
            last: 0x085bu16,
        },
        ucs_width16 {
            first: 0x0890u16,
            last: 0x0891u16,
        },
        ucs_width16 {
            first: 0x0897u16,
            last: 0x089fu16,
        },
        ucs_width16 {
            first: 0x08cau16,
            last: 0x0903u16,
        },
        ucs_width16 {
            first: 0x093au16,
            last: 0x093cu16,
        },
        ucs_width16 {
            first: 0x093eu16,
            last: 0x094fu16,
        },
        ucs_width16 {
            first: 0x0951u16,
            last: 0x0957u16,
        },
        ucs_width16 {
            first: 0x0962u16,
            last: 0x0963u16,
        },
        ucs_width16 {
            first: 0x0981u16,
            last: 0x0983u16,
        },
        ucs_width16 {
            first: 0x09bcu16,
            last: 0x09bcu16,
        },
        ucs_width16 {
            first: 0x09beu16,
            last: 0x09c4u16,
        },
        ucs_width16 {
            first: 0x09c7u16,
            last: 0x09c8u16,
        },
        ucs_width16 {
            first: 0x09cbu16,
            last: 0x09cdu16,
        },
        ucs_width16 {
            first: 0x09d7u16,
            last: 0x09d7u16,
        },
        ucs_width16 {
            first: 0x09e2u16,
            last: 0x09e3u16,
        },
        ucs_width16 {
            first: 0x09feu16,
            last: 0x09feu16,
        },
        ucs_width16 {
            first: 0x0a01u16,
            last: 0x0a03u16,
        },
        ucs_width16 {
            first: 0x0a3cu16,
            last: 0x0a3cu16,
        },
        ucs_width16 {
            first: 0x0a3eu16,
            last: 0x0a42u16,
        },
        ucs_width16 {
            first: 0x0a47u16,
            last: 0x0a48u16,
        },
        ucs_width16 {
            first: 0x0a4bu16,
            last: 0x0a4du16,
        },
        ucs_width16 {
            first: 0x0a51u16,
            last: 0x0a51u16,
        },
        ucs_width16 {
            first: 0x0a70u16,
            last: 0x0a71u16,
        },
        ucs_width16 {
            first: 0x0a75u16,
            last: 0x0a75u16,
        },
        ucs_width16 {
            first: 0x0a81u16,
            last: 0x0a83u16,
        },
        ucs_width16 {
            first: 0x0abcu16,
            last: 0x0abcu16,
        },
        ucs_width16 {
            first: 0x0abeu16,
            last: 0x0ac5u16,
        },
        ucs_width16 {
            first: 0x0ac7u16,
            last: 0x0ac9u16,
        },
        ucs_width16 {
            first: 0x0acbu16,
            last: 0x0acdu16,
        },
        ucs_width16 {
            first: 0x0ae2u16,
            last: 0x0ae3u16,
        },
        ucs_width16 {
            first: 0x0afau16,
            last: 0x0affu16,
        },
        ucs_width16 {
            first: 0x0b01u16,
            last: 0x0b03u16,
        },
        ucs_width16 {
            first: 0x0b3cu16,
            last: 0x0b3cu16,
        },
        ucs_width16 {
            first: 0x0b3eu16,
            last: 0x0b44u16,
        },
        ucs_width16 {
            first: 0x0b47u16,
            last: 0x0b48u16,
        },
        ucs_width16 {
            first: 0x0b4bu16,
            last: 0x0b4du16,
        },
        ucs_width16 {
            first: 0x0b55u16,
            last: 0x0b57u16,
        },
        ucs_width16 {
            first: 0x0b62u16,
            last: 0x0b63u16,
        },
        ucs_width16 {
            first: 0x0b82u16,
            last: 0x0b82u16,
        },
        ucs_width16 {
            first: 0x0bbeu16,
            last: 0x0bc2u16,
        },
        ucs_width16 {
            first: 0x0bc6u16,
            last: 0x0bc8u16,
        },
        ucs_width16 {
            first: 0x0bcau16,
            last: 0x0bcdu16,
        },
        ucs_width16 {
            first: 0x0bd7u16,
            last: 0x0bd7u16,
        },
        ucs_width16 {
            first: 0x0c00u16,
            last: 0x0c04u16,
        },
        ucs_width16 {
            first: 0x0c3cu16,
            last: 0x0c3cu16,
        },
        ucs_width16 {
            first: 0x0c3eu16,
            last: 0x0c44u16,
        },
        ucs_width16 {
            first: 0x0c46u16,
            last: 0x0c48u16,
        },
        ucs_width16 {
            first: 0x0c4au16,
            last: 0x0c4du16,
        },
        ucs_width16 {
            first: 0x0c55u16,
            last: 0x0c56u16,
        },
        ucs_width16 {
            first: 0x0c62u16,
            last: 0x0c63u16,
        },
        ucs_width16 {
            first: 0x0c81u16,
            last: 0x0c83u16,
        },
        ucs_width16 {
            first: 0x0cbcu16,
            last: 0x0cbcu16,
        },
        ucs_width16 {
            first: 0x0cbeu16,
            last: 0x0cc4u16,
        },
        ucs_width16 {
            first: 0x0cc6u16,
            last: 0x0cc8u16,
        },
        ucs_width16 {
            first: 0x0ccau16,
            last: 0x0ccdu16,
        },
        ucs_width16 {
            first: 0x0cd5u16,
            last: 0x0cd6u16,
        },
        ucs_width16 {
            first: 0x0ce2u16,
            last: 0x0ce3u16,
        },
        ucs_width16 {
            first: 0x0cf3u16,
            last: 0x0cf3u16,
        },
        ucs_width16 {
            first: 0x0d00u16,
            last: 0x0d03u16,
        },
        ucs_width16 {
            first: 0x0d3bu16,
            last: 0x0d3cu16,
        },
        ucs_width16 {
            first: 0x0d3eu16,
            last: 0x0d44u16,
        },
        ucs_width16 {
            first: 0x0d46u16,
            last: 0x0d48u16,
        },
        ucs_width16 {
            first: 0x0d4au16,
            last: 0x0d4du16,
        },
        ucs_width16 {
            first: 0x0d57u16,
            last: 0x0d57u16,
        },
        ucs_width16 {
            first: 0x0d62u16,
            last: 0x0d63u16,
        },
        ucs_width16 {
            first: 0x0d81u16,
            last: 0x0d83u16,
        },
        ucs_width16 {
            first: 0x0dcau16,
            last: 0x0dcau16,
        },
        ucs_width16 {
            first: 0x0dcfu16,
            last: 0x0dd4u16,
        },
        ucs_width16 {
            first: 0x0dd6u16,
            last: 0x0dd6u16,
        },
        ucs_width16 {
            first: 0x0dd8u16,
            last: 0x0ddfu16,
        },
        ucs_width16 {
            first: 0x0df2u16,
            last: 0x0df3u16,
        },
        ucs_width16 {
            first: 0x0e31u16,
            last: 0x0e31u16,
        },
        ucs_width16 {
            first: 0x0e34u16,
            last: 0x0e3au16,
        },
        ucs_width16 {
            first: 0x0e47u16,
            last: 0x0e4eu16,
        },
        ucs_width16 {
            first: 0x0eb1u16,
            last: 0x0eb1u16,
        },
        ucs_width16 {
            first: 0x0eb4u16,
            last: 0x0ebcu16,
        },
        ucs_width16 {
            first: 0x0ec8u16,
            last: 0x0eceu16,
        },
        ucs_width16 {
            first: 0x0f18u16,
            last: 0x0f19u16,
        },
        ucs_width16 {
            first: 0x0f35u16,
            last: 0x0f35u16,
        },
        ucs_width16 {
            first: 0x0f37u16,
            last: 0x0f37u16,
        },
        ucs_width16 {
            first: 0x0f39u16,
            last: 0x0f39u16,
        },
        ucs_width16 {
            first: 0x0f3eu16,
            last: 0x0f3fu16,
        },
        ucs_width16 {
            first: 0x0f71u16,
            last: 0x0f84u16,
        },
        ucs_width16 {
            first: 0x0f86u16,
            last: 0x0f87u16,
        },
        ucs_width16 {
            first: 0x0f8du16,
            last: 0x0f97u16,
        },
        ucs_width16 {
            first: 0x0f99u16,
            last: 0x0fbcu16,
        },
        ucs_width16 {
            first: 0x0fc6u16,
            last: 0x0fc6u16,
        },
        ucs_width16 {
            first: 0x102bu16,
            last: 0x103eu16,
        },
        ucs_width16 {
            first: 0x1056u16,
            last: 0x1059u16,
        },
        ucs_width16 {
            first: 0x105eu16,
            last: 0x1060u16,
        },
        ucs_width16 {
            first: 0x1062u16,
            last: 0x1064u16,
        },
        ucs_width16 {
            first: 0x1067u16,
            last: 0x106du16,
        },
        ucs_width16 {
            first: 0x1071u16,
            last: 0x1074u16,
        },
        ucs_width16 {
            first: 0x1082u16,
            last: 0x108du16,
        },
        ucs_width16 {
            first: 0x108fu16,
            last: 0x108fu16,
        },
        ucs_width16 {
            first: 0x109au16,
            last: 0x109du16,
        },
        ucs_width16 {
            first: 0x1100u16,
            last: 0x115fu16,
        },
        ucs_width16 {
            first: 0x135du16,
            last: 0x135fu16,
        },
        ucs_width16 {
            first: 0x1712u16,
            last: 0x1715u16,
        },
        ucs_width16 {
            first: 0x1732u16,
            last: 0x1734u16,
        },
        ucs_width16 {
            first: 0x1752u16,
            last: 0x1753u16,
        },
        ucs_width16 {
            first: 0x1772u16,
            last: 0x1773u16,
        },
        ucs_width16 {
            first: 0x17b4u16,
            last: 0x17d3u16,
        },
        ucs_width16 {
            first: 0x17ddu16,
            last: 0x17ddu16,
        },
        ucs_width16 {
            first: 0x180bu16,
            last: 0x180fu16,
        },
        ucs_width16 {
            first: 0x1885u16,
            last: 0x1886u16,
        },
        ucs_width16 {
            first: 0x18a9u16,
            last: 0x18a9u16,
        },
        ucs_width16 {
            first: 0x1920u16,
            last: 0x192bu16,
        },
        ucs_width16 {
            first: 0x1930u16,
            last: 0x193bu16,
        },
        ucs_width16 {
            first: 0x1a17u16,
            last: 0x1a1bu16,
        },
        ucs_width16 {
            first: 0x1a55u16,
            last: 0x1a5eu16,
        },
        ucs_width16 {
            first: 0x1a60u16,
            last: 0x1a7cu16,
        },
        ucs_width16 {
            first: 0x1a7fu16,
            last: 0x1a7fu16,
        },
        ucs_width16 {
            first: 0x1ab0u16,
            last: 0x1aceu16,
        },
        ucs_width16 {
            first: 0x1b00u16,
            last: 0x1b04u16,
        },
        ucs_width16 {
            first: 0x1b34u16,
            last: 0x1b44u16,
        },
        ucs_width16 {
            first: 0x1b6bu16,
            last: 0x1b73u16,
        },
        ucs_width16 {
            first: 0x1b80u16,
            last: 0x1b82u16,
        },
        ucs_width16 {
            first: 0x1ba1u16,
            last: 0x1badu16,
        },
        ucs_width16 {
            first: 0x1be6u16,
            last: 0x1bf3u16,
        },
        ucs_width16 {
            first: 0x1c24u16,
            last: 0x1c37u16,
        },
        ucs_width16 {
            first: 0x1cd0u16,
            last: 0x1cd2u16,
        },
        ucs_width16 {
            first: 0x1cd4u16,
            last: 0x1ce8u16,
        },
        ucs_width16 {
            first: 0x1cedu16,
            last: 0x1cedu16,
        },
        ucs_width16 {
            first: 0x1cf4u16,
            last: 0x1cf4u16,
        },
        ucs_width16 {
            first: 0x1cf7u16,
            last: 0x1cf9u16,
        },
        ucs_width16 {
            first: 0x1dc0u16,
            last: 0x1dffu16,
        },
        ucs_width16 {
            first: 0x200bu16,
            last: 0x200fu16,
        },
        ucs_width16 {
            first: 0x202au16,
            last: 0x202eu16,
        },
        ucs_width16 {
            first: 0x2060u16,
            last: 0x2064u16,
        },
        ucs_width16 {
            first: 0x2066u16,
            last: 0x206fu16,
        },
        ucs_width16 {
            first: 0x20d0u16,
            last: 0x20f0u16,
        },
        ucs_width16 {
            first: 0x231au16,
            last: 0x231bu16,
        },
        ucs_width16 {
            first: 0x2329u16,
            last: 0x232au16,
        },
        ucs_width16 {
            first: 0x23e9u16,
            last: 0x23ecu16,
        },
        ucs_width16 {
            first: 0x23f0u16,
            last: 0x23f0u16,
        },
        ucs_width16 {
            first: 0x23f3u16,
            last: 0x23f3u16,
        },
        ucs_width16 {
            first: 0x25fdu16,
            last: 0x25feu16,
        },
        ucs_width16 {
            first: 0x2614u16,
            last: 0x2615u16,
        },
        ucs_width16 {
            first: 0x2630u16,
            last: 0x2637u16,
        },
        ucs_width16 {
            first: 0x2640u16,
            last: 0x2640u16,
        },
        ucs_width16 {
            first: 0x2642u16,
            last: 0x2642u16,
        },
        ucs_width16 {
            first: 0x2648u16,
            last: 0x2653u16,
        },
        ucs_width16 {
            first: 0x267fu16,
            last: 0x267fu16,
        },
        ucs_width16 {
            first: 0x268au16,
            last: 0x268fu16,
        },
        ucs_width16 {
            first: 0x2693u16,
            last: 0x2693u16,
        },
        ucs_width16 {
            first: 0x26a1u16,
            last: 0x26a1u16,
        },
        ucs_width16 {
            first: 0x26a7u16,
            last: 0x26a7u16,
        },
        ucs_width16 {
            first: 0x26aau16,
            last: 0x26abu16,
        },
        ucs_width16 {
            first: 0x26bdu16,
            last: 0x26beu16,
        },
        ucs_width16 {
            first: 0x26c4u16,
            last: 0x26c5u16,
        },
        ucs_width16 {
            first: 0x26ceu16,
            last: 0x26ceu16,
        },
        ucs_width16 {
            first: 0x26d4u16,
            last: 0x26d4u16,
        },
        ucs_width16 {
            first: 0x26eau16,
            last: 0x26eau16,
        },
        ucs_width16 {
            first: 0x26f2u16,
            last: 0x26f3u16,
        },
        ucs_width16 {
            first: 0x26f5u16,
            last: 0x26f5u16,
        },
        ucs_width16 {
            first: 0x26fau16,
            last: 0x26fau16,
        },
        ucs_width16 {
            first: 0x26fdu16,
            last: 0x26fdu16,
        },
        ucs_width16 {
            first: 0x2705u16,
            last: 0x2705u16,
        },
        ucs_width16 {
            first: 0x270au16,
            last: 0x270bu16,
        },
        ucs_width16 {
            first: 0x2728u16,
            last: 0x2728u16,
        },
        ucs_width16 {
            first: 0x274cu16,
            last: 0x274cu16,
        },
        ucs_width16 {
            first: 0x274eu16,
            last: 0x274eu16,
        },
        ucs_width16 {
            first: 0x2753u16,
            last: 0x2755u16,
        },
        ucs_width16 {
            first: 0x2757u16,
            last: 0x2757u16,
        },
        ucs_width16 {
            first: 0x2795u16,
            last: 0x2797u16,
        },
        ucs_width16 {
            first: 0x27b0u16,
            last: 0x27b0u16,
        },
        ucs_width16 {
            first: 0x27bfu16,
            last: 0x27bfu16,
        },
        ucs_width16 {
            first: 0x2b1bu16,
            last: 0x2b1cu16,
        },
        ucs_width16 {
            first: 0x2b50u16,
            last: 0x2b50u16,
        },
        ucs_width16 {
            first: 0x2b55u16,
            last: 0x2b55u16,
        },
        ucs_width16 {
            first: 0x2cefu16,
            last: 0x2cf1u16,
        },
        ucs_width16 {
            first: 0x2d7fu16,
            last: 0x2d7fu16,
        },
        ucs_width16 {
            first: 0x2de0u16,
            last: 0x2dffu16,
        },
        ucs_width16 {
            first: 0x2e80u16,
            last: 0x2e99u16,
        },
        ucs_width16 {
            first: 0x2e9bu16,
            last: 0x2ef3u16,
        },
        ucs_width16 {
            first: 0x2f00u16,
            last: 0x2fd5u16,
        },
        ucs_width16 {
            first: 0x2ff0u16,
            last: 0x3029u16,
        },
        ucs_width16 {
            first: 0x302au16,
            last: 0x302fu16,
        },
        ucs_width16 {
            first: 0x3030u16,
            last: 0x303eu16,
        },
        ucs_width16 {
            first: 0x3041u16,
            last: 0x3096u16,
        },
        ucs_width16 {
            first: 0x3099u16,
            last: 0x309au16,
        },
        ucs_width16 {
            first: 0x309bu16,
            last: 0x30ffu16,
        },
        ucs_width16 {
            first: 0x3105u16,
            last: 0x312fu16,
        },
        ucs_width16 {
            first: 0x3131u16,
            last: 0x318eu16,
        },
        ucs_width16 {
            first: 0x3190u16,
            last: 0x31e5u16,
        },
        ucs_width16 {
            first: 0x31efu16,
            last: 0x321eu16,
        },
        ucs_width16 {
            first: 0x3220u16,
            last: 0x3247u16,
        },
        ucs_width16 {
            first: 0x3250u16,
            last: 42124u16,
        },
        ucs_width16 {
            first: 42128u16,
            last: 42182u16,
        },
        ucs_width16 {
            first: 42607u16,
            last: 42610u16,
        },
        ucs_width16 {
            first: 42612u16,
            last: 42621u16,
        },
        ucs_width16 {
            first: 42654u16,
            last: 42655u16,
        },
        ucs_width16 {
            first: 42736u16,
            last: 42737u16,
        },
        ucs_width16 {
            first: 43010u16,
            last: 43010u16,
        },
        ucs_width16 {
            first: 43014u16,
            last: 43014u16,
        },
        ucs_width16 {
            first: 43019u16,
            last: 43019u16,
        },
        ucs_width16 {
            first: 43043u16,
            last: 43047u16,
        },
        ucs_width16 {
            first: 43052u16,
            last: 43052u16,
        },
        ucs_width16 {
            first: 43136u16,
            last: 43137u16,
        },
        ucs_width16 {
            first: 43188u16,
            last: 43205u16,
        },
        ucs_width16 {
            first: 43232u16,
            last: 43249u16,
        },
        ucs_width16 {
            first: 43263u16,
            last: 43263u16,
        },
        ucs_width16 {
            first: 43302u16,
            last: 43309u16,
        },
        ucs_width16 {
            first: 43335u16,
            last: 43347u16,
        },
        ucs_width16 {
            first: 43360u16,
            last: 43388u16,
        },
        ucs_width16 {
            first: 43392u16,
            last: 43395u16,
        },
        ucs_width16 {
            first: 43443u16,
            last: 43456u16,
        },
        ucs_width16 {
            first: 43493u16,
            last: 43493u16,
        },
        ucs_width16 {
            first: 43561u16,
            last: 43574u16,
        },
        ucs_width16 {
            first: 43587u16,
            last: 43587u16,
        },
        ucs_width16 {
            first: 43596u16,
            last: 43597u16,
        },
        ucs_width16 {
            first: 43643u16,
            last: 43645u16,
        },
        ucs_width16 {
            first: 43696u16,
            last: 43696u16,
        },
        ucs_width16 {
            first: 43698u16,
            last: 43700u16,
        },
        ucs_width16 {
            first: 43703u16,
            last: 43704u16,
        },
        ucs_width16 {
            first: 43710u16,
            last: 43711u16,
        },
        ucs_width16 {
            first: 43713u16,
            last: 43713u16,
        },
        ucs_width16 {
            first: 43755u16,
            last: 43759u16,
        },
        ucs_width16 {
            first: 43765u16,
            last: 43766u16,
        },
        ucs_width16 {
            first: 44003u16,
            last: 44010u16,
        },
        ucs_width16 {
            first: 44012u16,
            last: 44013u16,
        },
        ucs_width16 {
            first: 44032u16,
            last: 55203u16,
        },
        ucs_width16 {
            first: 63744u16,
            last: 64255u16,
        },
        ucs_width16 {
            first: 64286u16,
            last: 64286u16,
        },
        ucs_width16 {
            first: 65024u16,
            last: 65039u16,
        },
        ucs_width16 {
            first: 65040u16,
            last: 65049u16,
        },
        ucs_width16 {
            first: 65056u16,
            last: 65071u16,
        },
        ucs_width16 {
            first: 65072u16,
            last: 65106u16,
        },
        ucs_width16 {
            first: 65108u16,
            last: 65126u16,
        },
        ucs_width16 {
            first: 65128u16,
            last: 65131u16,
        },
        ucs_width16 {
            first: 65279u16,
            last: 65279u16,
        },
        ucs_width16 {
            first: 65281u16,
            last: 65376u16,
        },
        ucs_width16 {
            first: 65504u16,
            last: 65510u16,
        },
        ucs_width16 {
            first: 65529u16,
            last: 65531u16,
        },
    ],
);

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_ucs_c_196 {}

static ucs_nonbmp_ranges: __SlateAlign16<[ucs_width32; 167]> = __SlateAlign16(
    [
        ucs_width32 {
            first: (0x101fdi32 as u32) << 12i32,
            last: (0x101fdi32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x102e0i32 as u32) << 12i32,
            last: (0x102e0i32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10376i32 as u32) << 12i32,
            last: (0x1037ai32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10a01i32 as u32) << 12i32,
            last: (0x10a03i32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10a05i32 as u32) << 12i32,
            last: (0x10a06i32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10a0ci32 as u32) << 12i32,
            last: (0x10a0fi32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10a38i32 as u32) << 12i32,
            last: (0x10a3ai32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10a3fi32 as u32) << 12i32,
            last: (0x10a3fi32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10ae5i32 as u32) << 12i32,
            last: (0x10ae6i32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10d24i32 as u32) << 12i32,
            last: (0x10d27i32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10d69i32 as u32) << 12i32,
            last: (0x10d6di32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10eabi32 as u32) << 12i32,
            last: (0x10eaci32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10efci32 as u32) << 12i32,
            last: (0x10effi32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10f46i32 as u32) << 12i32,
            last: (0x10f50i32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x10f82i32 as u32) << 12i32,
            last: (0x10f85i32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x11000i32 as u32) << 12i32,
            last: (0x11002i32 as u32) << 12i32 | 0b00001000u32,
        },
        ucs_width32 {
            first: (0x11038i32 as u32) << 12i32,
            last: (0x11046i32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x11070i32 as u32) << 12i32,
            last: (0x11070i32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x11073i32 as u32) << 12i32,
            last: (0x11074i32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x1107fi32 as u32) << 12i32,
            last: (0x11082i32 as u32) << 12i32 | 0b10000000u32,
        },
        ucs_width32 {
            first: (0x110b0i32 as u32) << 12i32,
            last: (0x110bai32 as u32) << 12i32 | 0b01111111u32,
        },
        ucs_width32 {
            first: (0x110bdi32 as u32) << 12i32,
            last: (0x110bdi32 as u32) << 12i32 | 0b10111110u32,
        },
        ucs_width32 {
            first: (0x110c2i32 as u32) << 12i32,
            last: (0x110c2i32 as u32) << 12i32 | 0b11111111u32,
        },
        ucs_width32 {
            first: (0x110cdi32 as u32) << 12i32,
            last: (0x110cdi32 as u32) << 12i32 | 0b11111111u32,
        },
        ucs_width32 {
            first: (0x11100i32 as u32) << 12i32,
            last: (0x11102i32 as u32) << 12i32 | 0b00111111u32,
        },
        ucs_width32 {
            first: (0x11127i32 as u32) << 12i32,
            last: (0x11134i32 as u32) << 12i32 | 0b11011110u32,
        },
        ucs_width32 {
            first: (0x11145i32 as u32) << 12i32,
            last: (0x11146i32 as u32) << 12i32 | 0b11111110u32,
        },
        ucs_width32 {
            first: (0x11173i32 as u32) << 12i32,
            last: (0x11173i32 as u32) << 12i32 | 0b00000001u32,
        },
        ucs_width32 {
            first: (0x11180i32 as u32) << 12i32,
            last: (0x11182i32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x111b3i32 as u32) << 12i32,
            last: (0x111c0i32 as u32) << 12i32 | 0b00000001u32,
        },
        ucs_width32 {
            first: (0x111c9i32 as u32) << 12i32,
            last: (0x111cci32 as u32) << 12i32 | 0b00000000u32,
        },
        ucs_width32 {
            first: (0x111cei32 as u32) << 12i32,
            last: (0x111cfi32 as u32) << 12i32 | 0b10100110u32,
        },
        ucs_width32 {
            first: (0x1122ci32 as u32) << 12i32,
            last: (0x11237i32 as u32) << 12i32 | 0b00011011u32,
        },
        ucs_width32 {
            first: (0x1123ei32 as u32) << 12i32,
            last: (0x1123ei32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11241i32 as u32) << 12i32,
            last: (0x11241i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x112dfi32 as u32) << 12i32,
            last: (0x112eai32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11300i32 as u32) << 12i32,
            last: (0x11303i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1133bi32 as u32) << 12i32,
            last: (0x1133ci32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1133ei32 as u32) << 12i32,
            last: (0x11344i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11347i32 as u32) << 12i32,
            last: (0x11348i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1134bi32 as u32) << 12i32,
            last: (0x1134di32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11357i32 as u32) << 12i32,
            last: (0x11357i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11362i32 as u32) << 12i32,
            last: (0x11363i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11366i32 as u32) << 12i32,
            last: (0x1136ci32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11370i32 as u32) << 12i32,
            last: (0x11374i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x113b8i32 as u32) << 12i32,
            last: (0x113c0i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x113c2i32 as u32) << 12i32,
            last: (0x113c2i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x113c5i32 as u32) << 12i32,
            last: (0x113c5i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x113c7i32 as u32) << 12i32,
            last: (0x113cai32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x113cci32 as u32) << 12i32,
            last: (0x113d0i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x113d2i32 as u32) << 12i32,
            last: (0x113d2i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x113e1i32 as u32) << 12i32,
            last: (0x113e2i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11435i32 as u32) << 12i32,
            last: (0x11446i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1145ei32 as u32) << 12i32,
            last: (0x1145ei32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x114b0i32 as u32) << 12i32,
            last: (0x114c3i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x115afi32 as u32) << 12i32,
            last: (0x115b5i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x115b8i32 as u32) << 12i32,
            last: (0x115c0i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x115dci32 as u32) << 12i32,
            last: (0x115ddi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11630i32 as u32) << 12i32,
            last: (0x11640i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x116abi32 as u32) << 12i32,
            last: (0x116b7i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1171di32 as u32) << 12i32,
            last: (0x1172bi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1182ci32 as u32) << 12i32,
            last: (0x1183ai32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11930i32 as u32) << 12i32,
            last: (0x11935i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11937i32 as u32) << 12i32,
            last: (0x11938i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1193bi32 as u32) << 12i32,
            last: (0x1193ei32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11940i32 as u32) << 12i32,
            last: (0x11940i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11942i32 as u32) << 12i32,
            last: (0x11943i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x119d1i32 as u32) << 12i32,
            last: (0x119d7i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x119dai32 as u32) << 12i32,
            last: (0x119e0i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x119e4i32 as u32) << 12i32,
            last: (0x119e4i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11a01i32 as u32) << 12i32,
            last: (0x11a0ai32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11a33i32 as u32) << 12i32,
            last: (0x11a39i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11a3bi32 as u32) << 12i32,
            last: (0x11a3ei32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11a47i32 as u32) << 12i32,
            last: (0x11a47i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11a51i32 as u32) << 12i32,
            last: (0x11a5bi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11a8ai32 as u32) << 12i32,
            last: (0x11a99i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11c2fi32 as u32) << 12i32,
            last: (0x11c36i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11c38i32 as u32) << 12i32,
            last: (0x11c3fi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11c92i32 as u32) << 12i32,
            last: (0x11ca7i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11ca9i32 as u32) << 12i32,
            last: (0x11cb6i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11d31i32 as u32) << 12i32,
            last: (0x11d36i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11d3ai32 as u32) << 12i32,
            last: (0x11d3ai32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11d3ci32 as u32) << 12i32,
            last: (0x11d3di32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11d3fi32 as u32) << 12i32,
            last: (0x11d45i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11d47i32 as u32) << 12i32,
            last: (0x11d47i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11d8ai32 as u32) << 12i32,
            last: (0x11d8ei32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11d90i32 as u32) << 12i32,
            last: (0x11d91i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11d93i32 as u32) << 12i32,
            last: (0x11d97i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11ef3i32 as u32) << 12i32,
            last: (0x11ef6i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11f00i32 as u32) << 12i32,
            last: (0x11f01i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11f03i32 as u32) << 12i32,
            last: (0x11f03i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11f34i32 as u32) << 12i32,
            last: (0x11f3ai32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11f3ei32 as u32) << 12i32,
            last: (0x11f42i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x11f5ai32 as u32) << 12i32,
            last: (0x11f5ai32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x13430i32 as u32) << 12i32,
            last: (0x13440i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x13447i32 as u32) << 12i32,
            last: (0x13455i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1611ei32 as u32) << 12i32,
            last: (0x1612fi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x16af0i32 as u32) << 12i32,
            last: (0x16af4i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x16b30i32 as u32) << 12i32,
            last: (0x16b36i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x16f4fi32 as u32) << 12i32,
            last: (0x16f4fi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x16f51i32 as u32) << 12i32,
            last: (0x16f87i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x16f8fi32 as u32) << 12i32,
            last: (0x16f92i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x16fe0i32 as u32) << 12i32,
            last: (0x16fe3i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x16fe4i32 as u32) << 12i32,
            last: (0x16fe4i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x16ff0i32 as u32) << 12i32,
            last: (0x16ff1i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x17000i32 as u32) << 12i32,
            last: (0x187f7i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x18800i32 as u32) << 12i32,
            last: (0x18cd5i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x18cffi32 as u32) << 12i32,
            last: (0x18d08i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1aff0i32 as u32) << 12i32,
            last: (0x1aff3i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1aff5i32 as u32) << 12i32,
            last: (0x1affbi32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1affdi32 as u32) << 12i32,
            last: (0x1affei32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1b000i32 as u32) << 12i32,
            last: (0x1b122i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1b132i32 as u32) << 12i32,
            last: (0x1b132i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1b150i32 as u32) << 12i32,
            last: (0x1b152i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1b155i32 as u32) << 12i32,
            last: (0x1b155i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1b164i32 as u32) << 12i32,
            last: (0x1b167i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1b170i32 as u32) << 12i32,
            last: (0x1b2fbi32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1bc9di32 as u32) << 12i32,
            last: (0x1bc9ei32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1bca0i32 as u32) << 12i32,
            last: (0x1bca3i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1cf00i32 as u32) << 12i32,
            last: (0x1cf2di32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1cf30i32 as u32) << 12i32,
            last: (0x1cf46i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1d165i32 as u32) << 12i32,
            last: (0x1d169i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1d16di32 as u32) << 12i32,
            last: (0x1d182i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1d185i32 as u32) << 12i32,
            last: (0x1d18bi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1d1aai32 as u32) << 12i32,
            last: (0x1d1adi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1d242i32 as u32) << 12i32,
            last: (0x1d244i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1d300i32 as u32) << 12i32,
            last: (0x1d356i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1d360i32 as u32) << 12i32,
            last: (0x1d376i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1da00i32 as u32) << 12i32,
            last: (0x1da36i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1da3bi32 as u32) << 12i32,
            last: (0x1da6ci32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1da75i32 as u32) << 12i32,
            last: (0x1da75i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1da84i32 as u32) << 12i32,
            last: (0x1da84i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1da9bi32 as u32) << 12i32,
            last: (0x1da9fi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1daa1i32 as u32) << 12i32,
            last: (0x1daafi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e000i32 as u32) << 12i32,
            last: (0x1e006i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e008i32 as u32) << 12i32,
            last: (0x1e018i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e01bi32 as u32) << 12i32,
            last: (0x1e021i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e023i32 as u32) << 12i32,
            last: (0x1e024i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e026i32 as u32) << 12i32,
            last: (0x1e02ai32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e08fi32 as u32) << 12i32,
            last: (0x1e08fi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e130i32 as u32) << 12i32,
            last: (0x1e136i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e2aei32 as u32) << 12i32,
            last: (0x1e2aei32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e2eci32 as u32) << 12i32,
            last: (0x1e2efi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e4eci32 as u32) << 12i32,
            last: (0x1e4efi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e5eei32 as u32) << 12i32,
            last: (0x1e5efi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e8d0i32 as u32) << 12i32,
            last: (0x1e8d6i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1e944i32 as u32) << 12i32,
            last: (0x1e94ai32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1f000i32 as u32) << 12i32,
            last: (0x1f02fi32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f0a0i32 as u32) << 12i32,
            last: (0x1f0ffi32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f18ei32 as u32) << 12i32,
            last: (0x1f18ei32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f191i32 as u32) << 12i32,
            last: (0x1f19ai32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f200i32 as u32) << 12i32,
            last: (0x1f202i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f210i32 as u32) << 12i32,
            last: (0x1f23bi32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f240i32 as u32) << 12i32,
            last: (0x1f248i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f250i32 as u32) << 12i32,
            last: (0x1f251i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f260i32 as u32) << 12i32,
            last: (0x1f265i32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f300i32 as u32) << 12i32,
            last: (0x1f3fai32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f3fbi32 as u32) << 12i32,
            last: (0x1f3ffi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1f400i32 as u32) << 12i32,
            last: (0x1f64fi32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f680i32 as u32) << 12i32,
            last: (0x1f9afi32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x1f9b0i32 as u32) << 12i32,
            last: (0x1f9b3i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0x1f9b4i32 as u32) << 12i32,
            last: (0x1faffi32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x20000i32 as u32) << 12i32,
            last: (0x2fffdi32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0x30000i32 as u32) << 12i32,
            last: (0x3fffdi32 as u32) << 12i32 | 1u32 << 11i32,
        },
        ucs_width32 {
            first: (0xe0001i32 as u32) << 12i32,
            last: (0xe0001i32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0xe0020i32 as u32) << 12i32,
            last: (0xe007fi32 as u32) << 12i32,
        },
        ucs_width32 {
            first: (0xe0100i32 as u32) << 12i32,
            last: (0xe01efi32 as u32) << 12i32,
        },
    ],
);

#[unsafe(link_section = ".text.slate_distinct.ucs.width16_cmp")]
extern "C" fn width16_cmp(key: *const (), element: *const ()) -> i32 {
    let cp: u16 = unsafe { *(key as *mut u16) };
    let entry: *const ucs_width16 = element as *const ucs_width16;
    if (cp as i32) < unsafe { (*entry).first as i32 } {
        return -1;
    }
    if (cp as i32) > unsafe { (*entry).last as i32 } {
        return 1;
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_ucs_c_278 {}

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[unsafe(link_section = ".text.slate_distinct.ucs.width32_cmp")]
extern "C" fn width32_cmp(key: *const (), element: *const ()) -> i32 {
    let k: u32 = unsafe { *(key as *mut u32) };
    let entry: *const ucs_width32 = element as *const ucs_width32;
    if k < unsafe { (*entry).first } {
        return -1;
    }
    if k > unsafe { (*entry).last } {
        return 1;
    }
    0
}

/// ucs_get_width() - Get the display width of a Unicode code point.
/// @cp: Unicode code point (UCS-4)
///
/// Return: 2 for double-width (East Asian Wide/Fullwidth, emoji, ...),
///         0 for zero-width (combining marks, format characters, ...),
///         1 for everything else (the common case).
#[unsafe(no_mangle)]
extern "C" fn ucs_get_width(cp: u32) -> u32 {
    let mut e16: *const ucs_width16 = core::ptr::null();
    let mut e32: *const ucs_width32 = core::ptr::null();
    let mut idx: u32 = 0;
    let mut k: u32 = 0;
    if UCS_IS_BMP!(cp) {
        let mut bmp: u16 = cp as u16;
        if (bmp as i32) < (ucs_bmp_ranges.0[0].first as i32)
            || (bmp as i32)
                > (ucs_bmp_ranges.0[ARRAY_SIZE__19!().wrapping_sub(1) as usize].last
                    as i32) {
            return 1;
        }
        e16 = __inline_bsearch(
            core::ptr::addr_of_mut!(bmp) as *const (),
            core::ptr::addr_of!(ucs_bmp_ranges.0) as *const (),
            ARRAY_SIZE__28!(),
            core::mem::size_of::<ucs_width16>() as u64,
            Some(width16_cmp),
        ) as *const ucs_width16;
        if ::slate_support::opaque_is_null(e16) {
            return 1;
        }
        idx = unsafe {
            (e16
                .offset_from(
                    (core::ptr::addr_of!(ucs_bmp_ranges.0) as *const ucs_width16)
                        as *const ucs_width16,
                ) as i64) as u32
        };
        return (if ucs_nonbmp_ranges.0[(idx / (UCS_NONBMP_BMP_BITS as u32))
            as usize].last >> idx % (UCS_NONBMP_BMP_BITS as u32) & 1 != 0 {
            2i32
        } else {
            0i32
        }) as u32;
    }
    k = cp << UCS_CP_SHIFT;
    if k < ucs_nonbmp_ranges.0[0].first
        || k > ucs_nonbmp_ranges.0[ARRAY_SIZE__2!().wrapping_sub(1) as usize].last {
        return 1;
    }
    e32 = __inline_bsearch(
        core::ptr::addr_of_mut!(k) as *const (),
        core::ptr::addr_of!(ucs_nonbmp_ranges.0) as *const (),
        ARRAY_SIZE__36!(),
        core::mem::size_of::<ucs_width32>() as u64,
        Some(width32_cmp),
    ) as *const ucs_width32;
    if ::slate_support::opaque_is_null(e32) {
        return 1;
    }
    (if (unsafe { (*e32).last }) & UCS_NONBMP_W2_FLAG != 0 { 2i32 } else { 0i32 }) as u32
}

/// Structure for base with combining mark pairs and resulting recompositions.
/// Using u16 to save space since all values are within BMP range.
#[repr(C)]
#[derive(Clone, Copy)]
struct ucs_recomposition {
    /// base character
    base: u16,
    /// combining mark
    mark: u16,
    /// corresponding recomposed character
    recomposed: u16,
}

static ucs_recomposition_table: __SlateAlign16<[ucs_recomposition; 71]> = __SlateAlign16(
    [
        ucs_recomposition {
            base: 0x0041u16,
            mark: 0x0300u16,
            recomposed: 0x00c0u16,
        },
        ucs_recomposition {
            base: 0x0041u16,
            mark: 0x0301u16,
            recomposed: 0x00c1u16,
        },
        ucs_recomposition {
            base: 0x0041u16,
            mark: 0x0302u16,
            recomposed: 0x00c2u16,
        },
        ucs_recomposition {
            base: 0x0041u16,
            mark: 0x0303u16,
            recomposed: 0x00c3u16,
        },
        ucs_recomposition {
            base: 0x0041u16,
            mark: 0x0308u16,
            recomposed: 0x00c4u16,
        },
        ucs_recomposition {
            base: 0x0041u16,
            mark: 0x030au16,
            recomposed: 0x00c5u16,
        },
        ucs_recomposition {
            base: 0x0043u16,
            mark: 0x0327u16,
            recomposed: 0x00c7u16,
        },
        ucs_recomposition {
            base: 0x0045u16,
            mark: 0x0300u16,
            recomposed: 0x00c8u16,
        },
        ucs_recomposition {
            base: 0x0045u16,
            mark: 0x0301u16,
            recomposed: 0x00c9u16,
        },
        ucs_recomposition {
            base: 0x0045u16,
            mark: 0x0302u16,
            recomposed: 0x00cau16,
        },
        ucs_recomposition {
            base: 0x0045u16,
            mark: 0x0308u16,
            recomposed: 0x00cbu16,
        },
        ucs_recomposition {
            base: 0x0049u16,
            mark: 0x0300u16,
            recomposed: 0x00ccu16,
        },
        ucs_recomposition {
            base: 0x0049u16,
            mark: 0x0301u16,
            recomposed: 0x00cdu16,
        },
        ucs_recomposition {
            base: 0x0049u16,
            mark: 0x0302u16,
            recomposed: 0x00ceu16,
        },
        ucs_recomposition {
            base: 0x0049u16,
            mark: 0x0308u16,
            recomposed: 0x00cfu16,
        },
        ucs_recomposition {
            base: 0x004eu16,
            mark: 0x0303u16,
            recomposed: 0x00d1u16,
        },
        ucs_recomposition {
            base: 0x004fu16,
            mark: 0x0300u16,
            recomposed: 0x00d2u16,
        },
        ucs_recomposition {
            base: 0x004fu16,
            mark: 0x0301u16,
            recomposed: 0x00d3u16,
        },
        ucs_recomposition {
            base: 0x004fu16,
            mark: 0x0302u16,
            recomposed: 0x00d4u16,
        },
        ucs_recomposition {
            base: 0x004fu16,
            mark: 0x0303u16,
            recomposed: 0x00d5u16,
        },
        ucs_recomposition {
            base: 0x004fu16,
            mark: 0x0308u16,
            recomposed: 0x00d6u16,
        },
        ucs_recomposition {
            base: 0x0055u16,
            mark: 0x0300u16,
            recomposed: 0x00d9u16,
        },
        ucs_recomposition {
            base: 0x0055u16,
            mark: 0x0301u16,
            recomposed: 0x00dau16,
        },
        ucs_recomposition {
            base: 0x0055u16,
            mark: 0x0302u16,
            recomposed: 0x00dbu16,
        },
        ucs_recomposition {
            base: 0x0055u16,
            mark: 0x0308u16,
            recomposed: 0x00dcu16,
        },
        ucs_recomposition {
            base: 0x0059u16,
            mark: 0x0301u16,
            recomposed: 0x00ddu16,
        },
        ucs_recomposition {
            base: 0x0061u16,
            mark: 0x0300u16,
            recomposed: 0x00e0u16,
        },
        ucs_recomposition {
            base: 0x0061u16,
            mark: 0x0301u16,
            recomposed: 0x00e1u16,
        },
        ucs_recomposition {
            base: 0x0061u16,
            mark: 0x0302u16,
            recomposed: 0x00e2u16,
        },
        ucs_recomposition {
            base: 0x0061u16,
            mark: 0x0303u16,
            recomposed: 0x00e3u16,
        },
        ucs_recomposition {
            base: 0x0061u16,
            mark: 0x0308u16,
            recomposed: 0x00e4u16,
        },
        ucs_recomposition {
            base: 0x0061u16,
            mark: 0x030au16,
            recomposed: 0x00e5u16,
        },
        ucs_recomposition {
            base: 0x0063u16,
            mark: 0x0327u16,
            recomposed: 0x00e7u16,
        },
        ucs_recomposition {
            base: 0x0065u16,
            mark: 0x0300u16,
            recomposed: 0x00e8u16,
        },
        ucs_recomposition {
            base: 0x0065u16,
            mark: 0x0301u16,
            recomposed: 0x00e9u16,
        },
        ucs_recomposition {
            base: 0x0065u16,
            mark: 0x0302u16,
            recomposed: 0x00eau16,
        },
        ucs_recomposition {
            base: 0x0065u16,
            mark: 0x0308u16,
            recomposed: 0x00ebu16,
        },
        ucs_recomposition {
            base: 0x0069u16,
            mark: 0x0300u16,
            recomposed: 0x00ecu16,
        },
        ucs_recomposition {
            base: 0x0069u16,
            mark: 0x0301u16,
            recomposed: 0x00edu16,
        },
        ucs_recomposition {
            base: 0x0069u16,
            mark: 0x0302u16,
            recomposed: 0x00eeu16,
        },
        ucs_recomposition {
            base: 0x0069u16,
            mark: 0x0308u16,
            recomposed: 0x00efu16,
        },
        ucs_recomposition {
            base: 0x006eu16,
            mark: 0x0303u16,
            recomposed: 0x00f1u16,
        },
        ucs_recomposition {
            base: 0x006fu16,
            mark: 0x0300u16,
            recomposed: 0x00f2u16,
        },
        ucs_recomposition {
            base: 0x006fu16,
            mark: 0x0301u16,
            recomposed: 0x00f3u16,
        },
        ucs_recomposition {
            base: 0x006fu16,
            mark: 0x0302u16,
            recomposed: 0x00f4u16,
        },
        ucs_recomposition {
            base: 0x006fu16,
            mark: 0x0303u16,
            recomposed: 0x00f5u16,
        },
        ucs_recomposition {
            base: 0x006fu16,
            mark: 0x0308u16,
            recomposed: 0x00f6u16,
        },
        ucs_recomposition {
            base: 0x0075u16,
            mark: 0x0300u16,
            recomposed: 0x00f9u16,
        },
        ucs_recomposition {
            base: 0x0075u16,
            mark: 0x0301u16,
            recomposed: 0x00fau16,
        },
        ucs_recomposition {
            base: 0x0075u16,
            mark: 0x0302u16,
            recomposed: 0x00fbu16,
        },
        ucs_recomposition {
            base: 0x0075u16,
            mark: 0x0308u16,
            recomposed: 0x00fcu16,
        },
        ucs_recomposition {
            base: 0x0079u16,
            mark: 0x0301u16,
            recomposed: 0x00fdu16,
        },
        ucs_recomposition {
            base: 0x0079u16,
            mark: 0x0308u16,
            recomposed: 0x00ffu16,
        },
        ucs_recomposition {
            base: 0x0391u16,
            mark: 0x0301u16,
            recomposed: 0x0386u16,
        },
        ucs_recomposition {
            base: 0x0395u16,
            mark: 0x0301u16,
            recomposed: 0x0388u16,
        },
        ucs_recomposition {
            base: 0x0397u16,
            mark: 0x0301u16,
            recomposed: 0x0389u16,
        },
        ucs_recomposition {
            base: 0x0399u16,
            mark: 0x0301u16,
            recomposed: 0x038au16,
        },
        ucs_recomposition {
            base: 0x039fu16,
            mark: 0x0301u16,
            recomposed: 0x038cu16,
        },
        ucs_recomposition {
            base: 0x03a5u16,
            mark: 0x0301u16,
            recomposed: 0x038eu16,
        },
        ucs_recomposition {
            base: 0x03a9u16,
            mark: 0x0301u16,
            recomposed: 0x038fu16,
        },
        ucs_recomposition {
            base: 0x03b1u16,
            mark: 0x0301u16,
            recomposed: 0x03acu16,
        },
        ucs_recomposition {
            base: 0x03b5u16,
            mark: 0x0301u16,
            recomposed: 0x03adu16,
        },
        ucs_recomposition {
            base: 0x03b7u16,
            mark: 0x0301u16,
            recomposed: 0x03aeu16,
        },
        ucs_recomposition {
            base: 0x03b9u16,
            mark: 0x0301u16,
            recomposed: 0x03afu16,
        },
        ucs_recomposition {
            base: 0x03bfu16,
            mark: 0x0301u16,
            recomposed: 0x03ccu16,
        },
        ucs_recomposition {
            base: 0x03c5u16,
            mark: 0x0301u16,
            recomposed: 0x03cdu16,
        },
        ucs_recomposition {
            base: 0x03c9u16,
            mark: 0x0301u16,
            recomposed: 0x03ceu16,
        },
        ucs_recomposition {
            base: 0x0418u16,
            mark: 0x0306u16,
            recomposed: 0x0419u16,
        },
        ucs_recomposition {
            base: 0x0423u16,
            mark: 0x0306u16,
            recomposed: 0x040eu16,
        },
        ucs_recomposition {
            base: 0x0438u16,
            mark: 0x0306u16,
            recomposed: 0x0439u16,
        },
        ucs_recomposition {
            base: 0x0443u16,
            mark: 0x0306u16,
            recomposed: 0x045eu16,
        },
    ],
);

#[repr(C)]
#[derive(Clone, Copy)]
struct compare_key {
    base: u16,
    mark: u16,
}

#[unsafe(link_section = ".text.slate_distinct.ucs.recomposition_cmp")]
extern "C" fn recomposition_cmp(key: *const (), element: *const ()) -> i32 {
    let search_key: *const compare_key = key as *const compare_key;
    let entry: *const ucs_recomposition = element as *const ucs_recomposition;
    // Compare base character first
    if unsafe { ((*search_key).base as i32) < ((*entry).base as i32) } {
        return -1;
    }
    if unsafe { ((*search_key).base as i32) > ((*entry).base as i32) } {
        return 1;
    }
    // Base characters match, now compare combining character
    if unsafe { ((*search_key).mark as i32) < ((*entry).mark as i32) } {
        return -1;
    }
    if unsafe { ((*search_key).mark as i32) > ((*entry).mark as i32) } {
        return 1;
    }
    // Both match
    0
}

/// ucs_recompose() - Attempt to recompose two Unicode characters into a single character.
/// @base: Base Unicode code point (UCS-4)
/// @mark: Combining mark Unicode code point (UCS-4)
///
/// Return: Recomposed Unicode code point, or 0 if no recomposition is possible
#[unsafe(no_mangle)]
extern "C" fn ucs_recompose(base: u32, mark: u32) -> u32 {
    // Check if characters are within the range of our table
    if base < (UCS_RECOMPOSE_MIN_BASE as u32) || base > (UCS_RECOMPOSE_MAX_BASE as u32)
        || mark < (UCS_RECOMPOSE_MIN_MARK as u32)
        || mark > (UCS_RECOMPOSE_MAX_MARK as u32) {
        return 0;
    }
    let mut key: compare_key = compare_key {
        base: base as u16,
        mark: mark as u16,
    };
    let result: *mut ucs_recomposition = __inline_bsearch(
        core::ptr::addr_of_mut!(key) as *const (),
        core::ptr::addr_of!(ucs_recomposition_table.0) as *const (),
        ARRAY_SIZE__10!(),
        core::mem::size_of::<ucs_recomposition>() as u64,
        Some(recomposition_cmp),
    ) as *mut ucs_recomposition;
    (if !::slate_support::opaque_is_null(result) {
        unsafe { (*result).recomposed as i32 }
    } else {
        0i32
    }) as u32
}

// The fallback table structures implement a 2-level lookup.
#[repr(C)]
#[derive(Clone, Copy)]
struct ucs_page_desc {
    /// Page index (high byte of code points)
    page: u8,
    /// Number of entries in this page
    count: u8,
    /// Start index in entries array
    start: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ucs_page_entry {
    /// Offset within page (0-255)
    offset: u8,
    /// Fallback character or range start marker
    fallback: u8,
}

static ucs_fallback_pages: __SlateAlign16<[ucs_page_desc; 48]> = __SlateAlign16(
    [
        ucs_page_desc {
            page: 0x00u8,
            count: 62u8,
            start: 0u16,
        },
        ucs_page_desc {
            page: 0x01u8,
            count: 218u8,
            start: 62u16,
        },
        ucs_page_desc {
            page: 0x02u8,
            count: 196u8,
            start: 280u16,
        },
        ucs_page_desc {
            page: 0x03u8,
            count: 96u8,
            start: 476u16,
        },
        ucs_page_desc {
            page: 0x04u8,
            count: 113u8,
            start: 572u16,
        },
        ucs_page_desc {
            page: 0x05u8,
            count: 100u8,
            start: 685u16,
        },
        ucs_page_desc {
            page: 0x06u8,
            count: 119u8,
            start: 785u16,
        },
        ucs_page_desc {
            page: 0x07u8,
            count: 91u8,
            start: 904u16,
        },
        ucs_page_desc {
            page: 0x09u8,
            count: 99u8,
            start: 995u16,
        },
        ucs_page_desc {
            page: 0x0au8,
            count: 78u8,
            start: 1094u16,
        },
        ucs_page_desc {
            page: 0x0bu8,
            count: 79u8,
            start: 1172u16,
        },
        ucs_page_desc {
            page: 0x0cu8,
            count: 85u8,
            start: 1251u16,
        },
        ucs_page_desc {
            page: 0x0du8,
            count: 73u8,
            start: 1336u16,
        },
        ucs_page_desc {
            page: 0x0eu8,
            count: 83u8,
            start: 1409u16,
        },
        ucs_page_desc {
            page: 0x0fu8,
            count: 69u8,
            start: 1492u16,
        },
        ucs_page_desc {
            page: 0x10u8,
            count: 93u8,
            start: 1561u16,
        },
        ucs_page_desc {
            page: 0x11u8,
            count: 51u8,
            start: 1654u16,
        },
        ucs_page_desc {
            page: 0x13u8,
            count: 22u8,
            start: 1705u16,
        },
        ucs_page_desc {
            page: 0x14u8,
            count: 30u8,
            start: 1727u16,
        },
        ucs_page_desc {
            page: 0x15u8,
            count: 17u8,
            start: 1757u16,
        },
        ucs_page_desc {
            page: 0x16u8,
            count: 81u8,
            start: 1774u16,
        },
        ucs_page_desc {
            page: 0x17u8,
            count: 47u8,
            start: 1855u16,
        },
        ucs_page_desc {
            page: 0x18u8,
            count: 96u8,
            start: 1902u16,
        },
        ucs_page_desc {
            page: 0x1du8,
            count: 105u8,
            start: 1998u16,
        },
        ucs_page_desc {
            page: 0x1eu8,
            count: 246u8,
            start: 2103u16,
        },
        ucs_page_desc {
            page: 0x1fu8,
            count: 94u8,
            start: 2349u16,
        },
        ucs_page_desc {
            page: 0x20u8,
            count: 107u8,
            start: 2443u16,
        },
        ucs_page_desc {
            page: 0x21u8,
            count: 136u8,
            start: 2550u16,
        },
        ucs_page_desc {
            page: 0x22u8,
            count: 34u8,
            start: 2686u16,
        },
        ucs_page_desc {
            page: 0x23u8,
            count: 4u8,
            start: 2720u16,
        },
        ucs_page_desc {
            page: 0x24u8,
            count: 72u8,
            start: 2724u16,
        },
        ucs_page_desc {
            page: 0x25u8,
            count: 60u8,
            start: 2796u16,
        },
        ucs_page_desc {
            page: 0x26u8,
            count: 6u8,
            start: 2856u16,
        },
        ucs_page_desc {
            page: 0x27u8,
            count: 18u8,
            start: 2862u16,
        },
        ucs_page_desc {
            page: 0x28u8,
            count: 64u8,
            start: 2880u16,
        },
        ucs_page_desc {
            page: 0x29u8,
            count: 1u8,
            start: 2944u16,
        },
        ucs_page_desc {
            page: 0x2cu8,
            count: 15u8,
            start: 2945u16,
        },
        ucs_page_desc {
            page: 0x2eu8,
            count: 29u8,
            start: 2960u16,
        },
        ucs_page_desc {
            page: 0x30u8,
            count: 53u8,
            start: 2989u16,
        },
        ucs_page_desc {
            page: 0x31u8,
            count: 50u8,
            start: 3042u16,
        },
        ucs_page_desc {
            page: 0x32u8,
            count: 5u8,
            start: 3092u16,
        },
        ucs_page_desc {
            page: 160u8,
            count: 4u8,
            start: 3097u16,
        },
        ucs_page_desc {
            page: 197u8,
            count: 2u8,
            start: 3101u16,
        },
        ucs_page_desc {
            page: 198u8,
            count: 2u8,
            start: 3103u16,
        },
        ucs_page_desc {
            page: 199u8,
            count: 1u8,
            start: 3105u16,
        },
        ucs_page_desc {
            page: 251u8,
            count: 35u8,
            start: 3106u16,
        },
        ucs_page_desc {
            page: 254u8,
            count: 37u8,
            start: 3141u16,
        },
        ucs_page_desc {
            page: 255u8,
            count: 50u8,
            start: 3178u16,
        },
    ],
);

static ucs_fallback_entries: __SlateAlign16<[ucs_page_entry; 3228]> = __SlateAlign16(
    [
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x20u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 163u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 167u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 169u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 171u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 179u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 197u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 200u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 203u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 204u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 207u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 217u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 221u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 223u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 224u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 229u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 239u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 240u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 241u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 242u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 246u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 247u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 248u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 249u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 252u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 253u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 255u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x01u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x04u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x0au8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x0du8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x0fu8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x11u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x16u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x1eu8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x2bu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x2du8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x4au8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x3au8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x3bu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x3du8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x3eu8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x4cu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x4fu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x51u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x53u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x54u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x55u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x57u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x59u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x5au8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x5bu8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x5cu8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x5du8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x5eu8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x5fu8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x71u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x72u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x73u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x76u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 0x77u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x78u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 0x79u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x7au8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x7bu8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x7cu8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x7du8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x7eu8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x7fu8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 132u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 134u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 136u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 139u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 140u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 141u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 142u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 143u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 145u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 148u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 150u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 152u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 153u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 155u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 157u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 158u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 159u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 167u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 171u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 173u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 179u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 205u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 206u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 207u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 213u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 217u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 218u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 219u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 221u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 222u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 223u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 224u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 225u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 228u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 229u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 237u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 240u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 244u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 245u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 247u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 248u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 249u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 250u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 251u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 254u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 255u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x01u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x04u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x0au8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x0du8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x0fu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x11u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x16u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x1eu8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x2bu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x2du8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x3au8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x3bu8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x3du8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x3eu8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x4au8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 0x4cu8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 0x4fu8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x53u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x54u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x55u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x57u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x59u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 0x5au8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 0x5bu8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x5eu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x5fu8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 0x71u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x72u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x77u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x78u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 0x79u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x7fu8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 132u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 134u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 136u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 139u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 140u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 141u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 142u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 143u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 145u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 148u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 150u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 152u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 153u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 155u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 157u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 158u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 159u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 179u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 196u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 197u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 200u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 201u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 202u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 203u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 204u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 205u8,
            fallback: 0x5fu8,
        },
        ucs_page_entry {
            offset: 206u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 207u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x3au8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 213u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 217u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 218u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 219u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 221u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 222u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 223u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 224u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 225u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 226u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 227u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 228u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 237u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 238u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x7eu8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 134u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x3bu8,
        },
        ucs_page_entry {
            offset: 136u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 140u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 142u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 143u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 145u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 148u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 150u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 153u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 155u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 157u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 159u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 163u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 169u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 171u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 173u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 179u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 196u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 197u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 201u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 202u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 203u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 204u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 205u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 206u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x26u8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 221u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 222u8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 223u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 228u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 229u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 240u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 241u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 242u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 243u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x4au8,
        },
        ucs_page_entry {
            offset: 0x0du8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x11u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x1eu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x2bu8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x2du8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x3au8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x3bu8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x3du8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x3eu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x4cu8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x5du8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x5eu8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x72u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 0x73u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x76u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 0x77u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x78u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x79u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x7au8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x7bu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x7cu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x7du8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 140u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 141u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 219u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 222u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 223u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 226u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 227u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 228u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 229u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 237u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 238u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 239u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 240u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 241u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 242u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 243u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 248u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 249u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x3bu8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x4au8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 0x4fu8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 0x55u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 0x59u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 0x5au8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x5bu8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 0x5cu8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x5du8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x5eu8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 0x5fu8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x76u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x78u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x7au8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x7bu8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x7du8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x7eu8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x7fu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 134u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x3au8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 179u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 213u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 217u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 221u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 222u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 223u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 224u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 225u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 226u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 227u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 228u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 240u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 243u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 244u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x3bu8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x2du8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 0x3au8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x4fu8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x51u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 0x54u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x55u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x25u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x71u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x73u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x7bu8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x7cu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x7du8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x7eu8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 142u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 143u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 152u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 153u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 158u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 159u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 163u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 167u8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 171u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 196u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 202u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 203u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 204u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 205u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 206u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 207u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 221u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 222u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 240u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 241u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 242u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 243u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 244u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 245u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 246u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 247u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 248u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 249u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 251u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 253u8,
            fallback: 0x26u8,
        },
        ucs_page_entry {
            offset: 0x01u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x04u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x3bu8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 0x0au8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x7bu8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x7du8,
        },
        ucs_page_entry {
            offset: 0x0du8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x16u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x3au8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x3bu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x3eu8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 132u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 134u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 136u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 141u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 142u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 145u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 148u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 150u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 158u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 159u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x01u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x0fu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x3du8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x51u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x53u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 0x54u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 0x5bu8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x5eu8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 139u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 143u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 203u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 226u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 237u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 238u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 239u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x5bu8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x5eu8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x71u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 139u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 143u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 203u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 237u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 238u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 239u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x01u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x0fu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x3du8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x57u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 142u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 202u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 237u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 238u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 239u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x01u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x55u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 139u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 140u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 142u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 202u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 213u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 237u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 238u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 239u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x57u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 139u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 141u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 143u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 145u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 148u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 173u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 196u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 217u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 223u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x01u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x0du8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x0fu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x2bu8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x2du8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x3au8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x51u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x53u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x54u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x55u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x57u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x59u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 148u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 153u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 155u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 157u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 159u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 163u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 167u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 171u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 173u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 205u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 213u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 217u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x5fu8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 0x3bu8,
            fallback: 0x5du8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x4fu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x51u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x53u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x54u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x5du8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x5fu8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x72u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x76u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x78u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x7au8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x7cu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x7eu8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x7fu8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 159u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 163u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 173u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 179u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x1eu8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x2du8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x3au8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x54u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 163u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 169u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 171u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 173u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 179u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x4au8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 213u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 217u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 218u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 219u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 221u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 222u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 224u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 225u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 226u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 227u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 238u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 239u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 240u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 241u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 242u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 243u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 246u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x0fu8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x11u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x4cu8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x59u8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 158u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 171u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 240u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 249u8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x20u8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x3bu8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x3au8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x71u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 163u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 205u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x01u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x0au8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x1eu8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x3eu8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x5du8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x7bu8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x7cu8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 179u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 238u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x20u8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 132u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 134u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 136u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 139u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 140u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 142u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 143u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 145u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 148u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 152u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 153u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 155u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 169u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 179u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 196u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 200u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 201u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 202u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 204u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 205u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 206u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 207u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 213u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 217u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 218u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 219u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 222u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 223u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 229u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x3au8,
        },
        ucs_page_entry {
            offset: 237u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 140u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 143u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 145u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 148u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 150u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 152u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 153u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 155u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 159u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 163u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 167u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 204u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 206u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x3au8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 224u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 225u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 226u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 227u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 228u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 229u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x11u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x16u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x2bu8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 0x2du8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x3au8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x3du8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x3eu8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x4cu8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x4fu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x51u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x53u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x55u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x57u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x59u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x5du8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x5eu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x73u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x76u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 132u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 136u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 139u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 145u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 150u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 152u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 167u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 169u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 0x04u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x0au8,
            fallback: 0x4au8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x0du8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x0fu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x11u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x1eu8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x4au8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x3au8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x3bu8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x3eu8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x4cu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x4fu8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x57u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x59u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x5au8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x5bu8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x5du8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x5eu8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x5fu8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x71u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x72u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x73u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x76u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x77u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x7du8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 132u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 134u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 136u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 140u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 141u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 142u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x01u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x04u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x0au8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x0du8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x0fu8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x11u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x16u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x1eu8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x2bu8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x2du8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x3au8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x3bu8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x3du8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x3eu8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x4cu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x4fu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x51u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x53u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x54u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 0x55u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 0x57u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x59u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x5au8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x5bu8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x5cu8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x5du8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x5eu8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x5fu8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x71u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x72u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x73u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x76u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x77u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x78u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x79u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x7au8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x7bu8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x7cu8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 0x7du8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x7eu8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 0x7fu8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 132u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 134u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 136u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 139u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 140u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 141u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 142u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 143u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 145u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 148u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 150u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 152u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 153u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 155u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 163u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 167u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 169u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 171u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 173u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 179u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 196u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 197u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 200u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 201u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 202u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 203u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 204u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 205u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 206u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 207u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 213u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 217u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 218u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 219u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 221u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 222u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 223u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 224u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 225u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 226u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 227u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 228u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 229u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 237u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 238u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 239u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 240u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 241u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 242u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 243u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 244u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 245u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 246u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 247u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 248u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 249u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x0fu8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x57u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x59u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x5bu8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x5du8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x5fu8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x71u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x72u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x76u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x77u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x78u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x79u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x7au8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x7bu8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x7cu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x7du8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 136u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 143u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 152u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 159u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 167u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 196u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 200u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 204u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 219u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 224u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 227u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 228u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 229u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 239u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 242u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 244u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 246u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 247u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 248u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 252u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 253u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 254u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x20u8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x5fu8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x20u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 0x3au8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 0x3bu8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x3du8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 0x3eu8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x5fu8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x26u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 0x4cu8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x4fu8,
            fallback: 0x3bu8,
        },
        ucs_page_entry {
            offset: 0x51u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x53u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 0x55u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x5bu8,
            fallback: 0x3au8,
        },
        ucs_page_entry {
            offset: 0x5fu8,
            fallback: 0x20u8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x71u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x76u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x77u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x78u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x79u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x7au8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x7bu8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x7cu8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 0x7du8,
            fallback: 0x28u8,
        },
        ucs_page_entry {
            offset: 0x7eu8,
            fallback: 0x29u8,
        },
        ucs_page_entry {
            offset: 0x7fu8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 130u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 132u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 134u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 135u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 136u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 137u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 139u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 140u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 141u8,
            fallback: 0x28u8,
        },
        ucs_page_entry {
            offset: 142u8,
            fallback: 0x29u8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 145u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 150u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 152u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 153u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 155u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 169u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 171u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 172u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 173u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 179u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 0x0au8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x0du8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x11u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 0x2bu8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 0x2du8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x79u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 0x7cu8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x7du8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x7eu8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x7fu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x29u8,
        },
        ucs_page_entry {
            offset: 144u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 145u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 146u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 148u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 150u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 151u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 152u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 153u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 154u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 155u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 156u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 157u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 158u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 159u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 167u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 169u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 173u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 174u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 175u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 196u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 197u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 200u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 201u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 202u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 203u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 204u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 205u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 207u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 213u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 217u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 218u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 219u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 221u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 222u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 223u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 224u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 225u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 226u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 227u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 228u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 239u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 240u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 241u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 242u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 243u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x04u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 0x16u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x3au8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 0x6du8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 132u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 133u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 138u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 139u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 155u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 0x5fu8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 185u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x4au8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 193u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 195u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 196u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 197u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 200u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 201u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 202u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 203u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 204u8,
            fallback: 0x57u8,
        },
        ucs_page_entry {
            offset: 205u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 206u8,
            fallback: 0x59u8,
        },
        ucs_page_entry {
            offset: 207u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 213u8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 214u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 215u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 216u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 217u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 218u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 219u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 221u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 222u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 223u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 224u8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 225u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 226u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 227u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 228u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 229u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 245u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 246u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 247u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 248u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 249u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 250u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 251u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 252u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 253u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 255u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x01u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x04u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x0au8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x4cu8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x4fu8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x51u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x71u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 0x72u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 0x73u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x76u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x77u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x78u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x79u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x7au8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x7bu8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x7cu8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x7du8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x7eu8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x7fu8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 128u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 148u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 149u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 150u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 191u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 192u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 197u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 198u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 231u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 238u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 239u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 240u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 247u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 152u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 157u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 0x16u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x5cu8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x5du8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 0x5eu8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 0x5fu8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 230u8,
            fallback: 0x5bu8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x20u8,
        },
        ucs_page_entry {
            offset: 0x01u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x04u8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x0au8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 0x0du8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x0fu8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 0x11u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x15u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x16u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x1eu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x71u8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x25u8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x5bu8,
        },
        ucs_page_entry {
            offset: 0x2bu8,
            fallback: 0x24u8,
        },
        ucs_page_entry {
            offset: 0x2cu8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x2du8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x26u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x3bu8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x3au8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x28u8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x5fu8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 0x3au8,
            fallback: 0x77u8,
        },
        ucs_page_entry {
            offset: 0x3bu8,
            fallback: 0x5du8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 0x3du8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x3eu8,
            fallback: 0x29u8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 131u8,
            fallback: 0x7bu8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x6cu8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x6eu8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x6fu8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 0x0du8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 0x13u8,
            fallback: 0x25u8,
        },
        ucs_page_entry {
            offset: 0x16u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 0x1eu8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 0x1fu8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x27u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x3bu8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x78u8,
        },
        ucs_page_entry {
            offset: 0x3du8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 0x00u8,
            fallback: 0x20u8,
        },
        ucs_page_entry {
            offset: 0x03u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x2fu8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x30u8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x5bu8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x7bu8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x5bu8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x31u8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x32u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x33u8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x34u8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x35u8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x36u8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x37u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x38u8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x39u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x00u8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x46u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x49u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 147u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 157u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 158u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 160u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 162u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 163u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 165u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 166u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 167u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 168u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 169u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 170u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 243u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 251u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 252u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 253u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 254u8,
            fallback: 0x22u8,
        },
        ucs_page_entry {
            offset: 0x05u8,
            fallback: 0x42u8,
        },
        ucs_page_entry {
            offset: 0x06u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 0x07u8,
            fallback: 0x4du8,
        },
        ucs_page_entry {
            offset: 0x08u8,
            fallback: 0x46u8,
        },
        ucs_page_entry {
            offset: 0x09u8,
            fallback: 0x44u8,
        },
        ucs_page_entry {
            offset: 0x0au8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 0x0bu8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 0x0cu8,
            fallback: 0x4cu8,
        },
        ucs_page_entry {
            offset: 0x0du8,
            fallback: 0x47u8,
        },
        ucs_page_entry {
            offset: 0x0eu8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 0x0fu8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 0x10u8,
            fallback: 0x4au8,
        },
        ucs_page_entry {
            offset: 0x11u8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 0x12u8,
            fallback: 0x58u8,
        },
        ucs_page_entry {
            offset: 0x16u8,
            fallback: 0x52u8,
        },
        ucs_page_entry {
            offset: 0x17u8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 0x18u8,
            fallback: 0x43u8,
        },
        ucs_page_entry {
            offset: 0x19u8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x1au8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x1bu8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 0x1cu8,
            fallback: 0x45u8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x49u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 0x2au8,
            fallback: 0x56u8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x42u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x45u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x4cu8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x4du8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x4fu8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x54u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x57u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x5cu8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x7fu8,
            fallback: 0x5au8,
        },
        ucs_page_entry {
            offset: 129u8,
            fallback: 0x4eu8,
        },
        ucs_page_entry {
            offset: 134u8,
            fallback: 0x51u8,
        },
        ucs_page_entry {
            offset: 141u8,
            fallback: 0x55u8,
        },
        ucs_page_entry {
            offset: 180u8,
            fallback: 0x50u8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x54u8,
        },
        ucs_page_entry {
            offset: 182u8,
            fallback: 0x4bu8,
        },
        ucs_page_entry {
            offset: 183u8,
            fallback: 0x48u8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 209u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 210u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 212u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x02u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x0au8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x11u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x14u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 208u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x24u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 176u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x1du8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x20u8,
            fallback: 0x60u8,
        },
        ucs_page_entry {
            offset: 0x21u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x22u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x25u8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x26u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x27u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x28u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x29u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x2bu8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x2du8,
            fallback: 0x53u8,
        },
        ucs_page_entry {
            offset: 0x2eu8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x2fu8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x30u8,
            fallback: 0x41u8,
        },
        ucs_page_entry {
            offset: 0x31u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x36u8,
            fallback: 0x7au8,
        },
        ucs_page_entry {
            offset: 0x38u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x79u8,
        },
        ucs_page_entry {
            offset: 0x3cu8,
            fallback: 0x6cu8,
        },
        ucs_page_entry {
            offset: 0x3eu8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 0x40u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 0x47u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 0x48u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 0x4au8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 0x4bu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x4cu8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 0x4eu8,
            fallback: 0x66u8,
        },
        ucs_page_entry {
            offset: 0x23u8,
            fallback: 0x7eu8,
        },
        ucs_page_entry {
            offset: 0x32u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x33u8,
            fallback: 0x5fu8,
        },
        ucs_page_entry {
            offset: 0x34u8,
            fallback: 0x5fu8,
        },
        ucs_page_entry {
            offset: 0x35u8,
            fallback: 0x28u8,
        },
        ucs_page_entry {
            offset: 0x37u8,
            fallback: 0x7bu8,
        },
        ucs_page_entry {
            offset: 0x39u8,
            fallback: 0x5bu8,
        },
        ucs_page_entry {
            offset: 0x3fu8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 0x41u8,
            fallback: 0x5bu8,
        },
        ucs_page_entry {
            offset: 0x43u8,
            fallback: 0x7bu8,
        },
        ucs_page_entry {
            offset: 0x44u8,
            fallback: 0x7du8,
        },
        ucs_page_entry {
            offset: 0x50u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x51u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x52u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x54u8,
            fallback: 0x3bu8,
        },
        ucs_page_entry {
            offset: 0x55u8,
            fallback: 0x3au8,
        },
        ucs_page_entry {
            offset: 0x56u8,
            fallback: 0x3fu8,
        },
        ucs_page_entry {
            offset: 0x57u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 0x58u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x59u8,
            fallback: 0x28u8,
        },
        ucs_page_entry {
            offset: 0x5au8,
            fallback: 0x29u8,
        },
        ucs_page_entry {
            offset: 0x5bu8,
            fallback: 0x7bu8,
        },
        ucs_page_entry {
            offset: 0x5cu8,
            fallback: 0x7du8,
        },
        ucs_page_entry {
            offset: 0x5du8,
            fallback: 0x7bu8,
        },
        ucs_page_entry {
            offset: 0x5eu8,
            fallback: 0x7du8,
        },
        ucs_page_entry {
            offset: 0x5fu8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 0x60u8,
            fallback: 0x26u8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 0x66u8,
            fallback: 0x3du8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x5cu8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x24u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x25u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x40u8,
        },
        ucs_page_entry {
            offset: 0x61u8,
            fallback: 0x2eu8,
        },
        ucs_page_entry {
            offset: 0x62u8,
            fallback: 0x5bu8,
        },
        ucs_page_entry {
            offset: 0x63u8,
            fallback: 0x5du8,
        },
        ucs_page_entry {
            offset: 0x64u8,
            fallback: 0x2cu8,
        },
        ucs_page_entry {
            offset: 0x65u8,
            fallback: 0x2au8,
        },
        ucs_page_entry {
            offset: 0x67u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x68u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x69u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x6au8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x6bu8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 0x70u8,
            fallback: 0x2bu8,
        },
        ucs_page_entry {
            offset: 0x71u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 0x72u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 0x73u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 0x74u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 0x75u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 157u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 158u8,
            fallback: 0x3au8,
        },
        ucs_page_entry {
            offset: 159u8,
            fallback: 0x3bu8,
        },
        ucs_page_entry {
            offset: 161u8,
            fallback: 0x67u8,
        },
        ucs_page_entry {
            offset: 164u8,
            fallback: 0x6eu8,
        },
        ucs_page_entry {
            offset: 167u8,
            fallback: 0x64u8,
        },
        ucs_page_entry {
            offset: 169u8,
            fallback: 0x72u8,
        },
        ucs_page_entry {
            offset: 177u8,
            fallback: 0x6du8,
        },
        ucs_page_entry {
            offset: 178u8,
            fallback: 0x62u8,
        },
        ucs_page_entry {
            offset: 181u8,
            fallback: 0x73u8,
        },
        ucs_page_entry {
            offset: 184u8,
            fallback: 0x6au8,
        },
        ucs_page_entry {
            offset: 186u8,
            fallback: 0x63u8,
        },
        ucs_page_entry {
            offset: 187u8,
            fallback: 0x6bu8,
        },
        ucs_page_entry {
            offset: 188u8,
            fallback: 0x74u8,
        },
        ucs_page_entry {
            offset: 189u8,
            fallback: 0x70u8,
        },
        ucs_page_entry {
            offset: 190u8,
            fallback: 0x68u8,
        },
        ucs_page_entry {
            offset: 194u8,
            fallback: 0x61u8,
        },
        ucs_page_entry {
            offset: 199u8,
            fallback: 0x65u8,
        },
        ucs_page_entry {
            offset: 204u8,
            fallback: 0x6fu8,
        },
        ucs_page_entry {
            offset: 211u8,
            fallback: 0x75u8,
        },
        ucs_page_entry {
            offset: 220u8,
            fallback: 0x69u8,
        },
        ucs_page_entry {
            offset: 226u8,
            fallback: 0x21u8,
        },
        ucs_page_entry {
            offset: 227u8,
            fallback: 0x2du8,
        },
        ucs_page_entry {
            offset: 228u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 232u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 233u8,
            fallback: 0x3cu8,
        },
        ucs_page_entry {
            offset: 234u8,
            fallback: 0x5eu8,
        },
        ucs_page_entry {
            offset: 235u8,
            fallback: 0x3eu8,
        },
        ucs_page_entry {
            offset: 236u8,
            fallback: 0x76u8,
        },
        ucs_page_entry {
            offset: 237u8,
            fallback: 0x23u8,
        },
        ucs_page_entry {
            offset: 238u8,
            fallback: 0x4fu8,
        },
        ucs_page_entry {
            offset: 249u8,
            fallback: 0x7bu8,
        },
        ucs_page_entry {
            offset: 250u8,
            fallback: 0x7cu8,
        },
        ucs_page_entry {
            offset: 251u8,
            fallback: 0x7du8,
        },
    ],
);

#[unsafe(link_section = ".text.slate_distinct.ucs.ucs_page_desc_cmp")]
extern "C" fn ucs_page_desc_cmp(key: *const (), element: *const ()) -> i32 {
    let page: u8 = unsafe { *(key as *mut u8) };
    let entry: *const ucs_page_desc = element as *const ucs_page_desc;
    if (page as i32) < unsafe { (*entry).page as i32 } {
        return -1;
    }
    if (page as i32) > unsafe { (*entry).page as i32 } {
        return 1;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.ucs.ucs_page_entry_cmp")]
extern "C" fn ucs_page_entry_cmp(key: *const (), element: *const ()) -> i32 {
    let offset: u8 = unsafe { *(key as *mut u8) };
    let entry: *const ucs_page_entry = element as *const ucs_page_entry;
    if (offset as i32) < unsafe { (*entry).offset as i32 } {
        return -1;
    }
    if (unsafe { (*entry).fallback as i32 }) == UCS_PAGE_ENTRY_RANGE_MARKER {
        if (offset as i32)
            > unsafe { (*entry.wrapping_offset(1 as isize)).offset as i32 } {
            return 1;
        }
    } else {
        if (offset as i32) > unsafe { (*entry).offset as i32 } {
            return 1;
        }
    }
    0
}

/// ucs_get_fallback() - Get a substitution for the provided Unicode character
/// @cp: Unicode code point (UCS-4)
///
/// Get a simpler fallback character for the provided Unicode character.
/// This is used for terminal display when corresponding glyph is unavailable.
/// The substitution may not be as good as the actual glyph for the original
/// character but still way more helpful than a squared question mark.
///
/// Return: Fallback Unicode code point, or 0 if none is available
#[unsafe(no_mangle)]
extern "C" fn ucs_get_fallback(cp: u32) -> u32 {
    let mut page: *const ucs_page_desc = core::ptr::null();
    let mut entry: *const ucs_page_entry = core::ptr::null();
    let mut page_idx: u8 = (cp >> 8i32) as u8;
    let mut offset: u8 = cp as u8;
    if !UCS_IS_BMP!(cp) {
        return 0;
    }
    // Full-width to ASCII mapping (covering all printable ASCII 33-126)
    // 0xFF01 (！) to 0xFF5E (～) -> ASCII 33 (!) to 126 (~)
    // We process them programmatically to reduce the table size.
    if cp >= 0xff01 && cp <= 0xff5e {
        return cp.wrapping_sub(0xff01).wrapping_add(33);
    }
    page = __inline_bsearch(
        core::ptr::addr_of_mut!(page_idx) as *const (),
        core::ptr::addr_of!(ucs_fallback_pages.0) as *const (),
        ARRAY_SIZE__20!(),
        core::mem::size_of::<ucs_page_desc>() as u64,
        Some(ucs_page_desc_cmp),
    ) as *const ucs_page_desc;
    if ::slate_support::opaque_is_null(page) {
        return 0;
    }
    entry = __inline_bsearch(
        core::ptr::addr_of_mut!(offset) as *const (),
        (core::ptr::addr_of!(ucs_fallback_entries.0) as *const ucs_page_entry)
            .wrapping_offset(unsafe { (*page).start as isize }) as *const (),
        unsafe { (*page).count as u64 },
        core::mem::size_of::<ucs_page_entry>() as u64,
        Some(ucs_page_entry_cmp),
    ) as *const ucs_page_entry;
    if ::slate_support::opaque_is_null(entry) {
        return 0;
    }
    if (unsafe { (*entry).fallback as i32 }) == UCS_PAGE_ENTRY_RANGE_MARKER {
        entry = entry.wrapping_offset(1 as isize);
    }
    unsafe { (*entry).fallback as u32 }
}
