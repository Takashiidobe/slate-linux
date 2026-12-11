
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
//! SPDX-License-Identifier: GPL-2.0+ OR BSD-3-Clause
//!
//! Copyright (c) Meta Platforms, Inc. and affiliates.
//! All rights reserved.
//!
//! This source code is licensed under both the BSD-style license (found in the
//! LICENSE file in the root directory of this source tree) and the GPLv2 (found
//! in the COPYING file in the root directory of this source tree).
//! You may select, at your option, one of the above-listed licenses.
//! UNUSED_ATTR tells the compiler it is okay if the function is unused.
//! Compiler-specific
//! kcsan_check_read - check regular read access for races
//!
//! @ptr: address of access
//! @size: size of access
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! The minimum workspace size for the `workSpace` used in
//! HUF_readDTableX1_wksp() and HUF_readDTableX2_wksp().
//!
//! The space used depends on HUF_TABLELOG_MAX, ranging from ~1500 bytes when
//! HUF_TABLE_LOG_MAX=12 to ~1850 bytes when HUF_TABLE_LOG_MAX=15.
//! Buffer overflow errors may potentially occur if code modifications result in
//! a required workspace size greater than that specified in the following
//! macro.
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
// Note the long name.
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-const-function-attribute
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-packed-type-attribute
// clang: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-packed-variable-attribute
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
// FORCE_INLINE_TEMPLATE is used to define C "templates", which take constant
// parameters. They must be inlined for the compiler to eliminate the constant
// branches.
// Define ZSTD_FALLTHROUGH macro for annotating switch case with the 'fallthrough' attribute.
// - C23: https://en.cppreference.com/w/c/language/attributes/fallthrough
// - CPP17: https://en.cppreference.com/w/cpp/language/attributes/fallthrough
// - Else: __attribute__((__fallthrough__))
// Zstd relies on pointer overflow in its decompressor.
// We add this attribute to functions that rely on pointer overflow.
//
// older versions of clang [3.7, 5.0) will warn that pointer-overflow is ignored.
// disable assert (default)
// __swahw32 - return a word-swapped 32-bit value
// @x: value to wordswap
//
// __swahw32(0x12340000) is 0x00001234
// __swahb32 - return a high and low byte-swapped 32-bit value
// @x: value to byteswap
//
// __swahb32(0x12345678) is 0x34127856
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
// Optional: only supported since gcc >= 15, clang >= 19
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Other-Builtins.html#index-_005f_005fbuiltin_005fcounted_005fby_005fref
// clang: https://clang.llvm.org/docs/LanguageExtensions.html#builtin-counted-by-ref
macro_rules! BOUNDED__2 {
    ($min:expr, $val:expr, $max:expr) => {
        MAX__3!($min, if ($val) < $max { $val } else { $max })
    };
}

macro_rules! CHECK_DBOUNDS {
    ($p:expr, $v:expr) => {
        {
            RETURN_ERROR_IF__8!(
                !(ZSTD_dParam_withinBounds(($p) as u32, $v) != 0),
                c"".as_ptr() as *mut u8
            );
        }
    };
}

const DDICT_HASHSET_MAX_LOAD_FACTOR_COUNT_MULT: i32 = 4i32;

const DDICT_HASHSET_MAX_LOAD_FACTOR_SIZE_MULT: i32 = 3i32;

const DDICT_HASHSET_RESIZE_FACTOR: i32 = 2i32;

const DDICT_HASHSET_TABLE_BASE_SIZE: i32 = 64i32;

/// disabled
macro_rules! DEBUGLOG {
    () => {};
}

/// static assert is triggered at compile time, leaving no runtime artefact.
/// static assert only works with compile-time constants.
/// Also, this variant can only be used inside a function.
macro_rules! DEBUG_STATIC_ASSERT {
    () => {
        core::mem::size_of::<[u8; 1]>() as u64;
    };
}

macro_rules! ERROR__4 {
    () => {
        ZSTD_ERROR__5!()
    };
}

macro_rules! ERROR__3 {
    () => {
        ZSTD_ERROR__4!()
    };
}

macro_rules! ERROR__12 {
    () => {
        ZSTD_ERROR__17!()
    };
}

macro_rules! ERROR__13 {
    () => {
        ZSTD_ERROR__20!()
    };
}

macro_rules! ERROR {
    () => {
        ZSTD_ERROR__3!()
    };
}

macro_rules! ERROR__14 {
    () => {
        ZSTD_ERROR__9!()
    };
}

macro_rules! ERROR__2 {
    () => {
        ZSTD_ERROR__2!()
    };
}

macro_rules! ERROR__15 {
    () => {
        ZSTD_ERROR__23!()
    };
}

macro_rules! ERROR__16 {
    () => {
        ZSTD_ERROR__15!()
    };
}

macro_rules! ERROR__18 {
    () => {
        ZSTD_ERROR__19!()
    };
}

macro_rules! ERROR__19 {
    () => {
        ZSTD_ERROR__16!()
    };
}

macro_rules! ERROR__20 {
    () => {
        ZSTD_ERROR__14!()
    };
}

macro_rules! ERROR__7 {
    () => {
        ZSTD_ERROR__6!()
    };
}

macro_rules! ERROR__21 {
    () => {
        ZSTD_ERROR__18!()
    };
}

macro_rules! ERROR__8 {
    () => {
        ZSTD_ERROR__8!()
    };
}

macro_rules! ERROR__10 {
    () => {
        ZSTD_ERROR__21!()
    };
}

macro_rules! ERROR__6 {
    () => {
        ZSTD_ERROR!()
    };
}

macro_rules! ERROR__22 {
    () => {
        ZSTD_ERROR__10!()
    };
}

macro_rules! ERROR__23 {
    () => {
        ZSTD_ERROR__11!()
    };
}

/// If the provided expression evaluates to an error code, returns that error code.
///
/// In debug modes, prints additional information.
macro_rules! FORWARD_IF_ERROR {
    ($err:expr, $__VA_ARGS____0:expr) => {
        {
            let err_code: u64 = $err;
            if ERR_isError(err_code) != 0 {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return err_code;
            }
        }
    };
}

const LLFSELog: i32 = 9i32;

macro_rules! MAX__2 {
    ($a:expr, $b:expr) => {
        if ($a) > (($b) as u32) { $a } else { ($b) as u32 }
    };
}

macro_rules! MAX__3 {
    ($a:expr, $b:expr) => {
        if (($a) as u64) > $b { ($a) as u64 } else { $b }
    };
}

macro_rules! MAX {
    ($a:expr, $b:expr) => {
        if ($a) > $b { $a } else { $b }
    };
}

macro_rules! MAX__5 {
    ($a:expr, $b:expr) => {
        if ($a) > (($b) as u64) { $a } else { ($b) as u64 }
    };
}

macro_rules! MIN__5 {
    ($a:expr, $b:expr) => {
        if (($a) as u64) < $b { ($a) as u64 } else { $b }
    };
}

macro_rules! MIN__2 {
    ($a:expr, $b:expr) => {
        if ($a) < (($b) as u64) { $a } else { ($b) as u64 }
    };
}

macro_rules! MIN {
    ($a:expr, $b:expr) => {
        if ($a) < $b { $a } else { $b }
    };
}

const MLFSELog: i32 = 9i32;

const MaxLL: i32 = 35i32;

const MaxML: i32 = 52i32;

const MaxOff: i32 = 31i32;

const OffFSELog: i32 = 8i32;

macro_rules! PREFIX {
    () => {
        ZSTD_error_maxCode as i32
    };
}

macro_rules! PREFIX__8 {
    () => {
        ZSTD_error_memory_allocation as i32
    };
}

macro_rules! PREFIX__9 {
    () => {
        ZSTD_error_stage_wrong as i32
    };
}

macro_rules! PREFIX__10 {
    () => {
        ZSTD_error_frameParameter_windowTooLarge as i32
    };
}

macro_rules! PREFIX__11 {
    () => {
        ZSTD_error_checksum_wrong as i32
    };
}

macro_rules! PREFIX__13 {
    () => {
        ZSTD_error_frameParameter_unsupported as i32
    };
}

macro_rules! PREFIX__14 {
    () => {
        ZSTD_error_noForwardProgress_inputEmpty as i32
    };
}

macro_rules! PREFIX__4 {
    () => {
        ZSTD_error_dstSize_tooSmall as i32
    };
}

macro_rules! PREFIX__16 {
    () => {
        ZSTD_error_parameter_outOfBound as i32
    };
}

macro_rules! PREFIX__5 {
    () => {
        ZSTD_error_GENERIC as i32
    };
}

macro_rules! PREFIX__17 {
    () => {
        ZSTD_error_prefix_unknown as i32
    };
}

macro_rules! PREFIX__19 {
    () => {
        ZSTD_error_dstBuffer_null as i32
    };
}

macro_rules! PREFIX__2 {
    () => {
        ZSTD_error_corruption_detected as i32
    };
}

macro_rules! PREFIX__20 {
    () => {
        ZSTD_error_dictionary_wrong as i32
    };
}

macro_rules! PREFIX__3 {
    () => {
        ZSTD_error_srcSize_wrong as i32
    };
}

macro_rules! PREFIX__21 {
    () => {
        ZSTD_error_dstBuffer_wrong as i32
    };
}

macro_rules! PREFIX__22 {
    () => {
        ZSTD_error_parameter_unsupported as i32
    };
}

macro_rules! PREFIX__7 {
    () => {
        ZSTD_error_dictionary_corrupted as i32
    };
}

macro_rules! PREFIX__23 {
    () => {
        ZSTD_error_noForwardProgress_destFull as i32
    };
}

/// disabled
macro_rules! RAWLOG {
    () => {};
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__7 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__15!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__8 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__18!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__13 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__16!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__2 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__4!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__6 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__23!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__9 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__12!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__14 {
    ($cond:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!(
                    $__VA_ARGS____0,
                    $__VA_ARGS____1,
                    $__VA_ARGS____2
                );
                RAWLOG!();
                RAWLOG!();
                return ERROR__4!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__15 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__19!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__16 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__20!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__5 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__8!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__17 {
    ($cond:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!(
                    $__VA_ARGS____0,
                    $__VA_ARGS____1,
                    $__VA_ARGS____2
                );
                RAWLOG!();
                RAWLOG!();
                return ERROR__2!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__10 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__13!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__3 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__2!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__4 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__7!();
            }
        }
    };
}

/// Return the specified error if the condition evaluates to true.
///
/// In debug modes, prints additional information.
/// In order to do that (particularly, printing the conditional that failed),
/// this can't just wrap RETURN_ERROR().
macro_rules! RETURN_ERROR_IF__12 {
    ($cond:expr, $__VA_ARGS____0:expr) => {
        {
            if $cond {
                RAWLOG!();
                _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
                RAWLOG!();
                RAWLOG!();
                return ERROR__3!();
            }
        }
    };
}

/// Unconditionally return the specified error.
///
/// In debug modes, prints additional information.
macro_rules! RETURN_ERROR__6 {
    ($__VA_ARGS____0:expr) => {
        {
            RAWLOG!();
            _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
            RAWLOG!();
            RAWLOG!();
            return ERROR__4!();
        }
    };
}

/// Unconditionally return the specified error.
///
/// In debug modes, prints additional information.
macro_rules! RETURN_ERROR {
    ($__VA_ARGS____0:expr) => {
        {
            RAWLOG!();
            _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
            RAWLOG!();
            RAWLOG!();
            return ERROR__3!();
        }
    };
}

/// Unconditionally return the specified error.
///
/// In debug modes, prints additional information.
macro_rules! RETURN_ERROR__2 {
    ($__VA_ARGS____0:expr) => {
        {
            RAWLOG!();
            _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
            RAWLOG!();
            RAWLOG!();
            return ERROR__10!();
        }
    };
}

/// Unconditionally return the specified error.
///
/// In debug modes, prints additional information.
macro_rules! RETURN_ERROR__3 {
    ($__VA_ARGS____0:expr) => {
        {
            RAWLOG!();
            _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
            RAWLOG!();
            RAWLOG!();
            return ERROR!();
        }
    };
}

/// Unconditionally return the specified error.
///
/// In debug modes, prints additional information.
macro_rules! RETURN_ERROR__4 {
    ($__VA_ARGS____0:expr) => {
        {
            RAWLOG!();
            _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
            RAWLOG!();
            RAWLOG!();
            return ERROR__22!();
        }
    };
}

/// Unconditionally return the specified error.
///
/// In debug modes, prints additional information.
macro_rules! RETURN_ERROR__7 {
    ($__VA_ARGS____0:expr) => {
        {
            RAWLOG!();
            _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
            RAWLOG!();
            RAWLOG!();
            return ERROR__8!();
        }
    };
}

/// Unconditionally return the specified error.
///
/// In debug modes, prints additional information.
macro_rules! RETURN_ERROR__5 {
    ($__VA_ARGS____0:expr) => {
        {
            RAWLOG!();
            _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
            RAWLOG!();
            RAWLOG!();
            return ERROR__14!();
        }
    };
}

/// Unconditionally return the specified error.
///
/// In debug modes, prints additional information.
macro_rules! RETURN_ERROR__8 {
    ($__VA_ARGS____0:expr) => {
        {
            RAWLOG!();
            _FORCE_HAS_FORMAT_STRING!($__VA_ARGS____0);
            RAWLOG!();
            RAWLOG!();
            return ERROR__21!();
        }
    };
}

const WILDCOPY_OVERLENGTH: i32 = 32i32;

const ZSTD_BLOCKSIZE_MAX_MIN: i32 = 1i32 << 10i32;

const ZSTD_BLOCKSIZE_MAX: i32 = 1i32 << 17i32;

macro_rules! ZSTD_CONTENTSIZE_ERROR {
    () => {
        0u64.wrapping_sub(2u64)
    };
}

/// ZSTD_getFrameContentSize() : requires v1.3.0+
/// `src` should point to the start of a ZSTD encoded frame.
/// `srcSize` must be at least as large as the frame header.
///           hint : any size >= `ZSTD_frameHeaderSize_max` is large enough.
/// @return : - decompressed size of `src` frame content, if known
///           - ZSTD_CONTENTSIZE_UNKNOWN if the size cannot be determined
///           - ZSTD_CONTENTSIZE_ERROR if an error occurred (e.g. invalid magic number, srcSize too small)
///  note 1 : a 0 return value means the frame is valid but "empty".
///           When invoking this method on a skippable frame, it will return 0.
///  note 2 : decompressed size is an optional field, it may not be present (typically in streaming mode).
///           When `return==ZSTD_CONTENTSIZE_UNKNOWN`, data to decompress could be any size.
///           In which case, it's necessary to use streaming mode to decompress data.
///           Optionally, application can rely on some implicit limit,
///           as ZSTD_decompress() only needs an upper bound of decompressed size.
///           (For example, data could be necessarily cut into blocks <= 16 KB).
///  note 3 : decompressed size is always present when compression is completed using single-pass functions,
///           such as ZSTD_compress(), ZSTD_compressCCtx() ZSTD_compress_usingDict() or ZSTD_compress_usingCDict().
///  note 4 : decompressed size can be very large (64-bits value),
///           potentially larger than what local system can handle as a single memory segment.
///           In which case, it's necessary to use streaming mode to decompress data.
///  note 5 : If source is untrusted, decompressed size could be wrong or intentionally modified.
///           Always ensure return value fits within application's authorized limits.
///           Each application can set its own limits.
///  note 6 : This function replaces ZSTD_getDecompressedSize()
macro_rules! ZSTD_CONTENTSIZE_UNKNOWN {
    () => {
        0u64.wrapping_sub(1u64)
    };
}

macro_rules! ZSTD_ERROR__9 {
    () => {
        PREFIX__17!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__10 {
    () => {
        PREFIX__19!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__4 {
    () => {
        PREFIX__5!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__6 {
    () => {
        PREFIX__7!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR {
    () => {
        PREFIX!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__11 {
    () => {
        PREFIX__9!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__14 {
    () => {
        PREFIX__23!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__15 {
    () => {
        PREFIX__14!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__16 {
    () => {
        PREFIX__20!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__2 {
    () => {
        PREFIX__3!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__17 {
    () => {
        PREFIX__11!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__18 {
    () => {
        PREFIX__21!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__19 {
    () => {
        PREFIX__16!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__3 {
    () => {
        PREFIX__2!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__5 {
    () => {
        PREFIX__4!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__20 {
    () => {
        PREFIX__13!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__21 {
    () => {
        PREFIX__22!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__8 {
    () => {
        PREFIX__8!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_ERROR__23 {
    () => {
        PREFIX__10!().wrapping_neg() as u64
    };
}

macro_rules! ZSTD_FRAMEHEADERSIZE_MIN {
    ($format:expr) => {
        if ($format) == ZSTD_f_zstd1 { 6i32 } else { 2i32 }
    };
}

/// minimum input size required to query frame header size
macro_rules! ZSTD_FRAMEHEADERSIZE_PREFIX {
    ($format:expr) => {
        if ($format) == ZSTD_f_zstd1 { 5i32 } else { 1i32 }
    };
}

const ZSTD_FRAMEIDSIZE: i32 = 4i32;

const ZSTD_HUFFDTABLE_CAPACITY_LOG: i32 = 12i32;

const ZSTD_MAGICNUMBER: u32 = 0xfd2fb528u32;

const ZSTD_MAGIC_DICTIONARY: u32 = 0xec30a437u32;

const ZSTD_MAGIC_SKIPPABLE_MASK: u32 = 0xfffffff0u32;

const ZSTD_MAGIC_SKIPPABLE_START: i32 = 0x184d2a50i32;

macro_rules! ZSTD_MAXWINDOWSIZE_DEFAULT {
    () => {
        ((1i32 as u32) << 27i32).wrapping_add(1)
    };
}

const ZSTD_NO_FORWARD_PROGRESS_MAX: i32 = 16i32;

const ZSTD_SKIPPABLEHEADERSIZE: i32 = 8i32;

/// ---- static assert (debug) ---
macro_rules! ZSTD_STATIC_ASSERT {
    () => {
        DEBUG_STATIC_ASSERT!();
    };
}

const ZSTD_WINDOWLOG_ABSOLUTEMIN: i32 = 10i32;

const ZSTD_WINDOWLOG_LIMIT_DEFAULT: i32 = 27i32;

const ZSTD_WORKSPACETOOLARGE_FACTOR: i32 = 3i32;

const ZSTD_WORKSPACETOOLARGE_MAXDURATION: i32 = 128i32;

macro_rules! ZSTD_calloc {
    ($n:expr, $s:expr) => {
        {
            let mut __v: *mut ();
            $n;
            $s;
            __v = core::ptr::null_mut::<()>();
            __v
        }
    };
}

/// ZSTD_d_disableHuffmanAssembly
/// Set to 1 to disable the Huffman assembly implementation.
/// The default value is 0, which allows zstd to use the Huffman assembly
/// implementation if available.
///
/// This parameter can be used to disable Huffman assembly at runtime.
/// If you want to disable it at compile time you can define the macro
/// ZSTD_DISABLE_ASM.
macro_rules! ZSTD_d_disableHuffmanAssembly {
    () => {
        ZSTD_d_experimentalParam5 as i32
    };
}

/// ZSTD_d_forceIgnoreChecksum
/// Experimental parameter.
/// Default is 0 == disabled. Set to 1 to enable
///
/// Tells the decompressor to skip checksum validation during decompression, regardless
/// of whether checksumming was specified during compression. This offers some
/// slight performance benefits, and may be useful for debugging.
/// Param has values of type ZSTD_forceIgnoreChecksum_e
macro_rules! ZSTD_d_forceIgnoreChecksum {
    () => {
        ZSTD_d_experimentalParam3 as i32
    };
}

/// ZSTD_d_format
/// experimental parameter,
/// allowing selection between ZSTD_format_e input compression formats
macro_rules! ZSTD_d_format {
    () => {
        ZSTD_d_experimentalParam1 as i32
    };
}

/// ZSTD_d_maxBlockSize
/// Allowed values are between 1KB and ZSTD_BLOCKSIZE_MAX (128KB).
/// The default is ZSTD_BLOCKSIZE_MAX, and setting to 0 will set to the default.
///
/// Forces the decompressor to reject blocks whose content size is
/// larger than the configured maxBlockSize. When maxBlockSize is
/// larger than the windowSize, the windowSize is used instead.
/// This saves memory on the decoder when you know all blocks are small.
///
/// This option is typically used in conjunction with ZSTD_c_maxBlockSize.
///
/// WARNING: This causes the decoder to reject otherwise valid frames
/// that have block sizes larger than the configured maxBlockSize.
macro_rules! ZSTD_d_maxBlockSize {
    () => {
        ZSTD_d_experimentalParam6 as i32
    };
}

/// ZSTD_d_refMultipleDDicts
/// Experimental parameter.
/// Default is 0 == disabled. Set to 1 to enable
///
/// If enabled and dctx is allocated on the heap, then additional memory will be allocated
/// to store references to multiple ZSTD_DDict. That is, multiple calls of ZSTD_refDDict()
/// using a given ZSTD_DCtx, rather than overwriting the previous DDict reference, will instead
/// store all references. At decompression time, the appropriate dictID is selected
/// from the set of DDicts based on the dictID in the frame.
///
/// Usage is simply calling ZSTD_refDDict() on multiple dict buffers.
///
/// Param has values of byte ZSTD_refMultipleDDicts_e
///
/// WARNING: Enabling this parameter and calling ZSTD_DCtx_refDDict(), will trigger memory
/// allocation for the hash table. ZSTD_freeDCtx() also frees this memory.
/// Memory is allocated as per ZSTD_DCtx::customMem.
///
/// Although this function allocates memory for the table, the user is still responsible for
/// memory management of the underlying ZSTD_DDict* themselves.
macro_rules! ZSTD_d_refMultipleDDicts {
    () => {
        ZSTD_d_experimentalParam4 as i32
    };
}

/// ZSTD_d_stableOutBuffer
/// Experimental parameter.
/// Default is 0 == disabled. Set to 1 to enable.
///
/// Tells the decompressor that the ZSTD_outBuffer will ALWAYS be the same
/// between calls, except for the modifications that zstd makes to pos (the
/// caller must not modify pos). This is checked by the decompressor, and
/// decompression will fail if it ever changes. Therefore the ZSTD_outBuffer
/// MUST be large enough to fit the entire decompressed frame. This will be
/// checked when the frame content size is known. The data in the ZSTD_outBuffer
/// in the range [dst, dst + pos) MUST not be modified during decompression
/// or you will get data corruption.
///
/// When this flag is enabled zstd won't allocate an output buffer, because
/// it can write directly to the ZSTD_outBuffer, but it will still allocate
/// an input buffer large enough to fit any compressed block. This will also
/// avoid the memcpy() from the internal output buffer to the ZSTD_outBuffer.
/// If you need to avoid the input buffer allocation use the buffer-less
/// streaming API.
///
/// NOTE: So long as the ZSTD_outBuffer always points to valid memory, using
/// this flag is ALWAYS memory safe, and will never access out-of-bounds
/// memory. However, decompression WILL fail if you violate the preconditions.
///
/// WARNING: The data in the ZSTD_outBuffer in the range [dst, dst + pos) MUST
/// not be modified during decompression or you will get data corruption. This
/// is because zstd needs to reference data in the ZSTD_outBuffer to regenerate
/// matches. Normally zstd maintains its own buffer for this purpose, but passing
/// this flag tells zstd to use the user provided buffer.
macro_rules! ZSTD_d_stableOutBuffer {
    () => {
        ZSTD_d_experimentalParam2 as i32
    };
}

macro_rules! ZSTD_free {
    ($p:expr) => {
        $p;
    };
}

macro_rules! ZSTD_malloc {
    ($s:expr) => {
        {
            let mut __v: *mut ();
            $s;
            __v = core::ptr::null_mut::<()>();
            __v
        }
    };
}

macro_rules! ZSTD_memcpy__3 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::copy_nonoverlapping(
                (($s) as *const ()) as *const u8,
                ($d) as *mut u8,
                ($n) as usize,
            )
        };
    };
}

macro_rules! ZSTD_memcpy__5 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::copy_nonoverlapping(
                ($s) as *const u8,
                ($d) as *mut u8,
                ($n) as usize,
            )
        };
    };
}

macro_rules! ZSTD_memcpy {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::copy_nonoverlapping(
                (($s) as *const ()) as *const u8,
                (($d) as *mut ()) as *mut u8,
                ($n) as usize,
            )
        };
    };
}

macro_rules! ZSTD_memcpy__2 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::copy_nonoverlapping(
                ($s) as *const u8,
                (($d) as *mut ()) as *mut u8,
                ($n) as usize,
            )
        };
    };
}

macro_rules! ZSTD_memmove__3 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe { core::ptr::copy(($s) as *const u8, ($d) as *mut u8, ($n) as usize) };
    };
}

macro_rules! ZSTD_memset__2 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::write_bytes(($d) as *mut u8, (($s) as i32) as u8, ($n) as usize)
        };
    };
}

macro_rules! ZSTD_memset {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::write_bytes(
                (($d) as *mut ()) as *mut u8,
                ($s) as u8,
                ($n) as usize,
            )
        };
    };
}

macro_rules! ZSTD_memset__5 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe { core::ptr::write_bytes(($d) as *mut u8, ($s) as u8, ($n) as usize) };
    };
}

/// Ignore: this is an internal helper.
///
/// We want to force this function invocation to be syntactically correct, but
/// we don't want to force runtime evaluation of its arguments.
macro_rules! _FORCE_HAS_FORMAT_STRING {
    ($__VA_ARGS____0:expr $(, $__VA_ARGS__:expr)*) => {
        if 0i32 != 0i32 {
            unsafe {
                _force_has_format_string(
                    ($__VA_ARGS____0) as *const u8,
                    $($__VA_ARGS__,)*
                )
            };
        }
    };
}

/// __get_unaligned_t - read an unaligned value from memory.
/// @type:	the type to load from the pointer.
/// @ptr:	the pointer to load from.
///
/// Use memcpy to affect an unaligned type sized load avoiding undefined behavior
/// from approaches like type punning that require -fno-strict-aliasing in order
/// to be correct. As type may be const, use __unqual_scalar_typeof to map to a
/// non-const type - you can't memcpy into a const type. The
/// __get_unaligned_ctrl_type gives __unqual_scalar_typeof its required
/// expression rather than type, a pointer is used to avoid warnings about mixing
/// the use of 0 and NULL. The void* cast silences ubsan warnings.
macro_rules! __get_unaligned_t {
    ($type:ty, $ptr:expr) => {
        {
            let mut __v: $type;
            let __get_unaligned_ctrl_type: Option<&u32> = None;
            let mut __get_unaligned_val: $type = 0u32;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (($ptr) as *mut ()) as *const u8,
                    core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
                    (core::mem::size_of::<$type>() as u64) as usize,
                )
            };
            __v = __get_unaligned_val;
            __v
        }
    };
}

/// __get_unaligned_t - read an unaligned value from memory.
/// @type:	the type to load from the pointer.
/// @ptr:	the pointer to load from.
///
/// Use memcpy to affect an unaligned type sized load avoiding undefined behavior
/// from approaches like type punning that require -fno-strict-aliasing in order
/// to be correct. As type may be const, use __unqual_scalar_typeof to map to a
/// non-const type - you can't memcpy into a const type. The
/// __get_unaligned_ctrl_type gives __unqual_scalar_typeof its required
/// expression rather than type, a pointer is used to avoid warnings about mixing
/// the use of 0 and NULL. The void* cast silences ubsan warnings.
macro_rules! __get_unaligned_t__4 {
    ($type:ty, $ptr:expr) => {
        {
            let mut __v: $type;
            let __get_unaligned_ctrl_type: Option<&u64> = None;
            let mut __get_unaligned_val: $type = 0u64;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (($ptr) as *mut ()) as *const u8,
                    core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
                    (core::mem::size_of::<$type>() as u64) as usize,
                )
            };
            __v = __get_unaligned_val;
            __v
        }
    };
}

/// __get_unaligned_t - read an unaligned value from memory.
/// @type:	the type to load from the pointer.
/// @ptr:	the pointer to load from.
///
/// Use memcpy to affect an unaligned type sized load avoiding undefined behavior
/// from approaches like type punning that require -fno-strict-aliasing in order
/// to be correct. As type may be const, use __unqual_scalar_typeof to map to a
/// non-const type - you can't memcpy into a const type. The
/// __get_unaligned_ctrl_type gives __unqual_scalar_typeof its required
/// expression rather than type, a pointer is used to avoid warnings about mixing
/// the use of 0 and NULL. The void* cast silences ubsan warnings.
macro_rules! __get_unaligned_t__3 {
    ($type:ty, $ptr:expr) => {
        {
            let mut __v: $type;
            let __get_unaligned_ctrl_type: Option<&u16> = None;
            let mut __get_unaligned_val: $type = 0u16;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (($ptr) as *mut ()) as *const u8,
                    core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
                    (core::mem::size_of::<$type>() as u64) as usize,
                )
            };
            __v = __get_unaligned_val;
            __v
        }
    };
}

/// __put_unaligned_t - write an unaligned value to memory.
/// @type:	the type of the value to store.
/// @val:	the value to store.
/// @ptr:	the pointer to store to.
///
/// Use memcpy to affect an unaligned type sized store avoiding undefined
/// behavior from approaches like type punning that require -fno-strict-aliasing
/// in order to be correct. The void* cast silences ubsan warnings.
macro_rules! __put_unaligned_t {
    ($type:ty, $val:expr, $ptr:expr) => {
        let mut __put_unaligned_val: $type = $val;
        unsafe {
            core::ptr::copy_nonoverlapping(
                core::ptr::addr_of_mut!(__put_unaligned_val) as *const u8,
                ($ptr) as *mut u8,
                (core::mem::size_of::<$type>() as u64) as usize,
            )
        };
    };
}

unsafe extern "C" {
    fn ZSTD_getErrorCode(arg0: u64) -> u32;
    fn ZSTD_freeDDict(arg0: *mut ZSTD_DDict_s) -> u64;
    fn ZSTD_getDictID_fromDDict(arg0: *const ZSTD_DDict_s) -> u32;
    fn ZSTD_sizeof_DDict(arg0: *const ZSTD_DDict_s) -> u64;
    fn ZSTD_createDDict_advanced(
        arg0: *const (),
        arg1: u64,
        arg2: u32,
        arg3: u32,
        arg4: __SlateRecord_zstd_lib_h_1837,
    ) -> *mut ZSTD_DDict_s;
    #[link_name = "memset"]
    fn __builtin_memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    #[link_name = "memcpy"]
    fn __builtin_memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn FSE_readNCount(
        arg0: *mut i16,
        arg1: *mut u32,
        arg2: *mut u32,
        arg3: *const (),
        arg4: u64,
    ) -> u64;
    fn HUF_readDTableX2_wksp(
        arg0: *mut u32,
        arg1: *const (),
        arg2: u64,
        arg3: *mut (),
        arg4: u64,
        arg5: i32,
    ) -> u64;
    fn xxh64(arg0: *const (), arg1: u64, arg2: u64) -> u64;
    fn xxh64_reset(arg0: *mut xxh64_state, arg1: u64);
    fn xxh64_update(arg0: *mut xxh64_state, arg1: *const (), arg2: u64) -> i32;
    fn xxh64_digest(arg0: *const xxh64_state) -> u64;
    fn ZSTD_getcBlockSize(
        arg0: *const (),
        arg1: u64,
        arg2: *mut __SlateRecord_zstd_internal_h_291,
    ) -> u64;
    fn ZSTD_checkContinuity(arg0: *mut ZSTD_DCtx_s, arg1: *const (), arg2: u64);
    fn ZSTD_DDict_dictContent(arg0: *const ZSTD_DDict_s) -> *const ();
    fn ZSTD_DDict_dictSize(arg0: *const ZSTD_DDict_s) -> u64;
    fn ZSTD_copyDDictParameters(arg0: *mut ZSTD_DCtx_s, arg1: *const ZSTD_DDict_s);
    fn ZSTD_decompressBlock_internal(
        arg0: *mut ZSTD_DCtx_s,
        arg1: *mut (),
        arg2: u64,
        arg3: *const (),
        arg4: u64,
        arg5: u32,
    ) -> u64;
    fn ZSTD_buildFSETable(
        arg0: *mut __SlateRecord_zstd_decompress_internal_h_68,
        arg1: *const i16,
        arg2: u32,
        arg3: *const u32,
        arg4: *const u8,
        arg5: u32,
        arg6: *mut (),
        arg7: u64,
        arg8: i32,
    );
    #[link_name = "memmove"]
    fn __builtin_memmove(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_lib_h_523 {
    error: u64,
    lowerBound: i32,
    upperBound: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ZSTD_inBuffer_s {
    src: *const (),
    size: u64,
    pos: u64,
}

impl ZSTD_inBuffer_s {
    const ZERO: Self = Self {
        src: core::ptr::null(),
        size: 0u64,
        pos: 0u64,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ZSTD_outBuffer_s {
    dst: *mut (),
    size: u64,
    pos: u64,
}

impl ZSTD_outBuffer_s {
    const ZERO: Self = Self {
        dst: core::ptr::null_mut(),
        size: 0u64,
        pos: 0u64,
    };
}

// can be useful for static allocation
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_lib_h_1479 {
    frameContentSize: u64,
    windowSize: u64,
    blockSizeMax: u32,
    frameType: u32,
    headerSize: u32,
    dictID: u32,
    checksumFlag: u32,
    _reserved1: u32,
    _reserved2: u32,
}

impl __SlateRecord_zstd_lib_h_1479 {
    const ZERO: Self = Self {
        frameContentSize: 0u64,
        windowSize: 0u64,
        blockSizeMax: 0u32,
        frameType: 0u32,
        headerSize: 0u32,
        dictID: 0u32,
        checksumFlag: 0u32,
        _reserved1: 0u32,
        _reserved2: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ZSTD_DDict_s {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_lib_h_1837 {
    customAlloc: Option<unsafe extern "C" fn(*mut (), u64) -> *mut ()>,
    customFree: Option<unsafe extern "C" fn(*mut (), *mut ())>,
    opaque: *mut (),
}

static ZSTD_defaultCMem: __SlateConst<__SlateRecord_zstd_lib_h_1837> = __SlateConst(
    __SlateRecord_zstd_lib_h_1837 {
        customAlloc: None,
        customFree: None,
        opaque: core::ptr::null_mut::<()>(),
    },
);

fn ZSTD_customMalloc(size: u64, customMem: __SlateRecord_zstd_lib_h_1837) -> *mut () {
    if customMem.customAlloc != None {
        return unsafe { customMem.customAlloc.unwrap()(customMem.opaque, size) };
    }
    ZSTD_malloc!(size)
}

fn ZSTD_customCalloc(size: u64, customMem: __SlateRecord_zstd_lib_h_1837) -> *mut () {
    if customMem.customAlloc != None {
        // calloc implemented as malloc+memset;
        // not as efficient as calloc, but next best guess for custom malloc
        let ptr: *mut () = unsafe {
            customMem.customAlloc.unwrap()(customMem.opaque, size)
        };
        ZSTD_memset__5!(ptr, 0i32, size);
        return ptr;
    }
    ZSTD_calloc!(1i32, size)
}

fn ZSTD_customFree(ptr: *mut (), customMem: __SlateRecord_zstd_lib_h_1837) {
    if !::slate_support::opaque_is_null(ptr) {
        if customMem.customFree != None {
            unsafe { customMem.customFree.unwrap()(customMem.opaque, ptr) };
        } else {
            ZSTD_free!(ptr);
        }
    }
}

fn ERR_isError(code: u64) -> u32 {
    (code > ERROR__6!()) as u32
}

unsafe extern "C" fn _force_has_format_string(format: *const u8, mut __va_args: ...) {
    format;
}

fn get_unaligned_le16(p: *const ()) -> u16 {
    (__get_unaligned_t__3!(u16, p) as u16) as u16
}

fn get_unaligned_le32(p: *const ()) -> u32 {
    (__get_unaligned_t!(u32, p) as u32) as u32
}

const ZSTD_error_GENERIC: u32 = 1;

const ZSTD_error_prefix_unknown: u32 = 10;

const ZSTD_error_frameParameter_unsupported: u32 = 14;

const ZSTD_error_frameParameter_windowTooLarge: u32 = 16;

const ZSTD_error_corruption_detected: u32 = 20;

const ZSTD_error_checksum_wrong: u32 = 22;

const ZSTD_error_dictionary_corrupted: u32 = 30;

const ZSTD_error_dictionary_wrong: u32 = 32;

const ZSTD_error_parameter_unsupported: u32 = 40;

const ZSTD_error_parameter_outOfBound: u32 = 42;

const ZSTD_error_stage_wrong: u32 = 60;

const ZSTD_error_memory_allocation: u32 = 64;

const ZSTD_error_dstSize_tooSmall: u32 = 70;

const ZSTD_error_srcSize_wrong: u32 = 72;

const ZSTD_error_dstBuffer_null: u32 = 74;

const ZSTD_error_noForwardProgress_destFull: u32 = 80;

const ZSTD_error_noForwardProgress_inputEmpty: u32 = 82;

const ZSTD_error_dstBuffer_wrong: u32 = 104;

const ZSTD_error_maxCode: u32 = 120;

const ZSTD_reset_session_only: u32 = 1;

const ZSTD_reset_parameters: u32 = 2;

const ZSTD_reset_session_and_parameters: u32 = 3;

const ZSTD_d_windowLogMax: u32 = 100;

const ZSTD_d_experimentalParam1: u32 = 1000;

const ZSTD_d_experimentalParam2: u32 = 1001;

const ZSTD_d_experimentalParam3: u32 = 1002;

const ZSTD_d_experimentalParam4: u32 = 1003;

const ZSTD_d_experimentalParam5: u32 = 1004;

const ZSTD_d_experimentalParam6: u32 = 1005;

const ZSTD_dct_auto: u32 = 0;

const ZSTD_dct_rawContent: u32 = 1;

const ZSTD_dlm_byCopy: u32 = 0;

const ZSTD_dlm_byRef: u32 = 1;

const ZSTD_f_zstd1: u32 = 0;

const ZSTD_f_zstd1_magicless: u32 = 1;

const ZSTD_d_validateChecksum: u32 = 0;

const ZSTD_d_ignoreChecksum: u32 = 1;

const ZSTD_rmd_refSingleDDict: u32 = 0;

const ZSTD_rmd_refMultipleDDicts: u32 = 1;

const ZSTD_frame: u32 = 0;

const ZSTD_skippableFrame: u32 = 1;

const ZSTDnit_frameHeader: u32 = 0;

const ZSTDnit_blockHeader: u32 = 1;

const ZSTDnit_block: u32 = 2;

const ZSTDnit_lastBlock: u32 = 3;

const ZSTDnit_checksum: u32 = 4;

const ZSTDnit_skippableFrame: u32 = 5;

const bt_raw: u32 = 0;

const bt_rle: u32 = 1;

const bt_compressed: u32 = 2;

const bt_reserved: u32 = 3;

const ZSTD_bm_buffered: u32 = 0;

const ZSTD_bm_stable: u32 = 1;

const ZSTDds_getFrameHeaderSize: u32 = 0;

const ZSTDds_decodeFrameHeader: u32 = 1;

const ZSTDds_decodeBlockHeader: u32 = 2;

const ZSTDds_decompressBlock: u32 = 3;

const ZSTDds_decompressLastBlock: u32 = 4;

const ZSTDds_checkChecksum: u32 = 5;

const ZSTDds_decodeSkippableHeader: u32 = 6;

const ZSTDds_skipFrame: u32 = 7;

const zdss_init: u32 = 0;

const zdss_loadHeader: u32 = 1;

const zdss_read: u32 = 2;

const zdss_load: u32 = 3;

const zdss_flush: u32 = 4;

const ZSTD_use_indefinitely: i32 = -1;

const ZSTD_dont_use: i32 = 0;

const ZSTD_use_once: i32 = 1;

const not_streaming: u32 = 0;

const is_streaming: u32 = 1;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

fn get_unaligned_le64(p: *const ()) -> u64 {
    (__get_unaligned_t__4!(u64, p) as u64) as u64
}

fn put_unaligned_le32(val: u32, p: *mut ()) {
    __put_unaligned_t!(u32, (val as u32) as u32, p);
}

fn MEM_readLE16(memPtr: *const ()) -> u16 {
    get_unaligned_le16(memPtr)
}

fn MEM_readLE32(memPtr: *const ()) -> u32 {
    get_unaligned_le32(memPtr)
}

fn MEM_writeLE32(memPtr: *mut (), val32: u32) {
    put_unaligned_le32(val32, memPtr);
}

fn MEM_readLE64(memPtr: *const ()) -> u64 {
    get_unaligned_le64(memPtr)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cpu_h_23 {
    f1c: u32,
    f1d: u32,
    f7b: u32,
    f7c: u32,
}

impl __SlateRecord_cpu_h_23 {
    const ZERO: Self = Self {
        f1c: 0u32,
        f1d: 0u32,
        f7b: 0u32,
        f7c: 0u32,
    };
}

fn ZSTD_cpuid() -> __SlateRecord_cpu_h_23 {
    let mut f1c: u32 = 0;
    let mut f1d: u32 = 0;
    let mut f7b: u32 = 0;
    let mut f7c: u32 = 0;
    let mut n: u32 = 0;
    unsafe {
        core::arch::asm!(
            "mov %rbx, {0:r}\ncpuid\nmov {0:r}, %rbx",
            out(reg) _,
            lateout("ax") n,
            in("ax") 0i32,
            out("cx") _,
            out("dx") _,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    if n >= 1 {
        let mut f1a: u32 = 0;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {0:r}\ncpuid\nmov {0:r}, %rbx",
                out(reg) _,
                lateout("ax") f1a,
                lateout("cx") f1c,
                lateout("dx") f1d,
                in("ax") 1i32,
                options(pure, nomem, nostack, att_syntax),
            );
        }
    }
    if n >= 7 {
        let mut f7a: u32 = 0;
        unsafe {
            core::arch::asm!(
                "xchg %rbx, {0:r}\ncpuid\nxchg %rbx, {0:r}",
                out(reg) f7b,
                lateout("ax") f7a,
                lateout("cx") f7c,
                in("ax") 7i32,
                in("cx") 0i32,
                out("dx") _,
                options(pure, nomem, nostack, att_syntax),
            );
        }
    }
    let mut cpuid: __SlateRecord_cpu_h_23 = __SlateRecord_cpu_h_23::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cpuid) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    cpuid.f1c = f1c;
    cpuid.f1d = f1d;
    cpuid.f7b = f7b;
    cpuid.f7c = f7c;
    return cpuid;
}

// cpuid(1): Processor Info and Feature Bits.
// cpuid(7): Extended Features.
fn ZSTD_cpuid_bmi1(cpuid: __SlateRecord_cpu_h_23) -> i32 {
    (cpuid.f7b & 1u32 << 3i32 != 0) as i32
}

fn ZSTD_cpuid_bmi2(cpuid: __SlateRecord_cpu_h_23) -> i32 {
    (cpuid.f7b & 1u32 << 8i32 != 0) as i32
}

fn ZSTD_countLeadingZeros32(val: u32) -> u32 {
    0i32;
    (val.leading_zeros() as i32) as u32
}

fn ZSTD_highbit32(val: u32) -> u32 {
    0i32;
    31u32.wrapping_sub(ZSTD_countLeadingZeros32(val))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xxh64_state {
    total_len: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    v4: u64,
    mem64: [u64; 4],
    memsize: u32,
}

// for inlining
// number of repcodes
static repStartValue: [u32; 3] = [1, 4, 8];

static ZSTD_fcs_fieldSize: __SlateAlign16<[u64; 4]> = __SlateAlign16(
    [0u64, 2u64, 4u64, 8u64],
);

static ZSTD_did_fieldSize: __SlateAlign16<[u64; 4]> = __SlateAlign16(
    [0u64, 1u64, 2u64, 4u64],
);

// C standard doesn't allow `static const` variable to be init using another `static const` variable
static ZSTD_blockHeaderSize: u64 = 3;

static LL_bits: __SlateAlign16<[u8; 36]> = __SlateAlign16(
    [
        0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8,
        1u8, 1u8, 1u8, 1u8, 2u8, 2u8, 3u8, 3u8, 4u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8,
        12u8, 13u8, 14u8, 15u8, 16u8,
    ],
);

// for static allocation
static ML_bits: __SlateAlign16<[u8; 53]> = __SlateAlign16(
    [
        0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8,
        0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8,
        1u8, 1u8, 1u8, 1u8, 2u8, 2u8, 3u8, 3u8, 4u8, 4u8, 5u8, 7u8, 8u8, 9u8, 10u8, 11u8,
        12u8, 13u8, 14u8, 15u8, 16u8,
    ],
);

// for static allocation
// for static allocation
fn ZSTD_limitCopy(dst: *mut (), dstCapacity: u64, src: *const (), srcSize: u64) -> u64 {
    let length: u64 = MIN!(dstCapacity, srcSize);
    if length > 0 {
        ZSTD_memcpy__5!(dst, src, length);
    }
    length
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_internal_h_278 {
    nbBlocks: u64,
    compressedSize: u64,
    decompressedBound: u64,
}

impl __SlateRecord_zstd_internal_h_278 {
    const ZERO: Self = Self {
        nbBlocks: 0u64,
        compressedSize: 0u64,
        decompressedBound: 0u64,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_internal_h_291 {
    blockType: u32,
    lastBlock: u32,
    origSize: u32,
}

impl __SlateRecord_zstd_internal_h_291 {
    const ZERO: Self = Self {
        blockType: 0u32,
        lastBlock: 0u32,
        origSize: 0u32,
    };
}

fn ZSTD_cpuSupportsBmi2() -> i32 {
    let cpuid: __SlateRecord_cpu_h_23 = ZSTD_cpuid();
    (ZSTD_cpuid_bmi1(cpuid) != 0 && ZSTD_cpuid_bmi2(cpuid) != 0) as i32
}

static LL_base: __SlateAlign16<[u32; 36]> = __SlateAlign16(
    [
        0u32, 1u32, 2u32, 3u32, 4u32, 5u32, 6u32, 7u32, 8u32, 9u32, 10u32, 11u32, 12u32,
        13u32, 14u32, 15u32, 16u32, 18u32, 20u32, 22u32, 24u32, 28u32, 32u32, 40u32,
        48u32, 64u32, 0x80u32, 0x100u32, 0x200u32, 0x400u32, 0x800u32, 0x1000u32,
        0x2000u32, 0x4000u32, 0x8000u32, 0x10000u32,
    ],
);

static OF_base: __SlateAlign16<[u32; 32]> = __SlateAlign16(
    [
        0u32, 1u32, 1u32, 5u32, 0xdu32, 0x1du32, 0x3du32, 0x7du32, 0xfdu32, 0x1fdu32,
        0x3fdu32, 0x7fdu32, 0xffdu32, 0x1ffdu32, 0x3ffdu32, 0x7ffdu32, 0xfffdu32,
        0x1fffdu32, 0x3fffdu32, 0x7fffdu32, 0xffffdu32, 0x1ffffdu32, 0x3ffffdu32,
        0x7ffffdu32, 0xfffffdu32, 0x1fffffdu32, 0x3fffffdu32, 0x7fffffdu32, 0xffffffdu32,
        0x1ffffffdu32, 0x3ffffffdu32, 0x7ffffffdu32,
    ],
);

static OF_bits: __SlateAlign16<[u8; 32]> = __SlateAlign16(
    [
        0u8, 1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8,
        15u8, 16u8, 17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8,
        28u8, 29u8, 30u8, 31u8,
    ],
);

static ML_base: __SlateAlign16<[u32; 53]> = __SlateAlign16(
    [
        3u32, 4u32, 5u32, 6u32, 7u32, 8u32, 9u32, 10u32, 11u32, 12u32, 13u32, 14u32,
        15u32, 16u32, 17u32, 18u32, 19u32, 20u32, 21u32, 22u32, 23u32, 24u32, 25u32,
        26u32, 27u32, 28u32, 29u32, 30u32, 31u32, 32u32, 33u32, 34u32, 35u32, 37u32,
        39u32, 41u32, 43u32, 47u32, 51u32, 59u32, 67u32, 83u32, 99u32, 0x83u32, 0x103u32,
        0x203u32, 0x403u32, 0x803u32, 0x1003u32, 0x2003u32, 0x4003u32, 0x8003u32,
        0x10003u32,
    ],
);

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_decompress_internal_h_68 {
    nextState: u16,
    nbAdditionalBits: u8,
    nbBits: u8,
    baseValue: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_decompress_internal_h_81 {
    LLTable: [__SlateRecord_zstd_decompress_internal_h_68; 513],
    OFTable: [__SlateRecord_zstd_decompress_internal_h_68; 257],
    MLTable: [__SlateRecord_zstd_decompress_internal_h_68; 513],
    hufTable: [u32; 4097],
    rep: [u32; 3],
    workspace: [u32; 157],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_decompress_internal_h_105 {
    ddictPtrTable: *mut *const ZSTD_DDict_s,
    ddictPtrTableSize: u64,
    ddictPtrCount: u64,
}

// extra buffer, compensates when dst is not large enough to store litBuffer
#[repr(C)]
#[derive(Clone, Copy)]
struct ZSTD_DCtx_s {
    LLTptr: *const __SlateRecord_zstd_decompress_internal_h_68,
    MLTptr: *const __SlateRecord_zstd_decompress_internal_h_68,
    OFTptr: *const __SlateRecord_zstd_decompress_internal_h_68,
    HUFptr: *const u32,
    entropy: __SlateRecord_zstd_decompress_internal_h_81,
    workspace: [u32; 640],
    previousDstEnd: *const (),
    prefixStart: *const (),
    virtualStart: *const (),
    dictEnd: *const (),
    expected: u64,
    fParams: __SlateRecord_zstd_lib_h_1479,
    processedCSize: u64,
    decodedSize: u64,
    bType: u32,
    stage: u32,
    litEntropy: u32,
    fseEntropy: u32,
    xxhState: xxh64_state,
    headerSize: u64,
    format: u32,
    forceIgnoreChecksum: u32,
    validateChecksum: u32,
    litPtr: *const u8,
    customMem: __SlateRecord_zstd_lib_h_1837,
    litSize: u64,
    rleSize: u64,
    staticSize: u64,
    isFrameDecompression: i32,
    bmi2: i32,
    ddictLocal: *mut ZSTD_DDict_s,
    ddict: *const ZSTD_DDict_s,
    dictID: u32,
    ddictIsCold: i32,
    dictUses: i32,
    ddictSet: *mut __SlateRecord_zstd_decompress_internal_h_105,
    refMultipleDDicts: u32,
    disableHufAsm: i32,
    maxBlockSizeParam: i32,
    streamStage: u32,
    inBuff: *mut u8,
    inBuffSize: u64,
    inPos: u64,
    maxWindowSize: u64,
    outBuff: *mut u8,
    outBuffSize: u64,
    outStart: u64,
    outEnd: u64,
    lhSize: u64,
    hostageByte: u32,
    noForwardProgress: i32,
    outBufferMode: u32,
    expectedOutBuffer: ZSTD_outBuffer_s,
    litBuffer: *mut u8,
    litBufferEnd: *const u8,
    litBufferLocation: u32,
    litExtraBuffer: [u8; 65568],
    headerBuffer: [u8; 18],
    oversizedDuration: u64,
}

// Tuning parameters
//
// HEAPMODE :
// Select how default decompression function ZSTD_decompress() allocates its context,
// on stack (0), or into heap (1, default; requires malloc()).
// Note that functions with explicit context such as ZSTD_decompressDCtx() are unaffected.
// LEGACY_SUPPORT :
// if set to 1+, ZSTD_decompress() can decode older formats (v0.1+)
// MAXWINDOWSIZE_DEFAULT :
// maximum window size accepted by DStream __by default__.
// Frames requiring more memory will be rejected.
// It's possible to set a different limit using ZSTD_DCtx_setMaxWindowSize().
// NO_FORWARD_PROGRESS_MAX :
// maximum allowed nb of calls to ZSTD_decompressStream()
// without any forward progress
// (defined as: no byte read from input, and no byte flushed to output)
// before triggering an error.
// Dependencies
// ZSTD_memcpy, ZSTD_memmove, ZSTD_memset
// ZSTD_customMalloc, ZSTD_customCalloc, ZSTD_customFree
// blockProperties_t
// low level memory routines
// ZSTD_highbit32
// xxh64_reset, xxh64_update, xxh64_digest, XXH64
// ZSTD_DCtx
// ZSTD_DDictDictContent
// ZSTD_decompressBlock_internal
// Multiple DDicts Hashset internals *
/// Hash function to determine starting position of dict insertion within the table
/// Returns an index between [0, hashSet->ddictPtrTableSize]
fn ZSTD_DDictHashSet_getIndex(
    hashSet: *const __SlateRecord_zstd_decompress_internal_h_105,
    mut dictID: u32,
) -> u64 {
    let hash: u64 = unsafe {
        xxh64(
            core::ptr::addr_of_mut!(dictID) as *const (),
            core::mem::size_of::<u32>() as u64,
            0u64,
        )
    };
    // DDict ptr table size is a multiple of 2, use size - 1 as mask to get index within [0, hashSet->ddictPtrTableSize)
    hash & unsafe { (*hashSet).ddictPtrTableSize.wrapping_sub(1) }
}

/// Adds DDict to a hashset without resizing it.
/// If inserting a DDict with a dictID that already exists in the set, replaces the one in the set.
/// Returns 0 if successful, or a zstd error code if something went wrong.
fn ZSTD_DDictHashSet_emplaceDDict(
    hashSet: *mut __SlateRecord_zstd_decompress_internal_h_105,
    ddict: *const ZSTD_DDict_s,
) -> u64 {
    let dictID: u32 = unsafe { ZSTD_getDictID_fromDDict(ddict) };
    let mut idx: u64 = ZSTD_DDictHashSet_getIndex(
        hashSet as *const __SlateRecord_zstd_decompress_internal_h_105,
        dictID,
    );
    let idxRangeMask: u64 = unsafe { (*hashSet).ddictPtrTableSize.wrapping_sub(1) };
    unsafe {
        RETURN_ERROR_IF__12!(
            (*hashSet).ddictPtrCount == (*hashSet).ddictPtrTableSize,
            c"Hash set is full!".as_ptr() as *mut u8
        );
    }
    DEBUGLOG!();
    while !::slate_support::opaque_is_null(
        unsafe { *(*hashSet).ddictPtrTable.wrapping_offset(idx as isize) },
    ) {
        // Replace existing ddict if inserting ddict with same dictID
        if (unsafe {
            ZSTD_getDictID_fromDDict(
                *(*hashSet).ddictPtrTable.wrapping_offset(idx as isize),
            )
        }) == dictID {
            DEBUGLOG!();
            unsafe {
                *(*hashSet).ddictPtrTable.wrapping_offset(idx as isize) = ddict;
            }
            return 0;
        }
        idx &= idxRangeMask;
        idx = idx.wrapping_add(1);
    }
    DEBUGLOG!();
    unsafe {
        *(*hashSet).ddictPtrTable.wrapping_offset(idx as isize) = ddict;
        (*hashSet).ddictPtrCount = (*hashSet).ddictPtrCount.wrapping_add(1);
    }
    0
}

/// Expands hash table by factor of DDICT_HASHSET_RESIZE_FACTOR and
/// rehashes all values, allocates new table, frees old table.
/// Returns 0 on success, otherwise a zstd error code.
fn ZSTD_DDictHashSet_expand(
    hashSet: *mut __SlateRecord_zstd_decompress_internal_h_105,
    customMem: __SlateRecord_zstd_lib_h_1837,
) -> u64 {
    let newTableSize: u64 = unsafe {
        (*hashSet).ddictPtrTableSize.wrapping_mul(DDICT_HASHSET_RESIZE_FACTOR as u64)
    };
    let newTable: *mut *const ZSTD_DDict_s = ZSTD_customCalloc(
        (core::mem::size_of::<*mut ZSTD_DDict_s>() as u64).wrapping_mul(newTableSize),
        customMem,
    ) as *mut *const ZSTD_DDict_s;
    let oldTable: *mut *const ZSTD_DDict_s = unsafe { (*hashSet).ddictPtrTable };
    let oldTableSize: u64 = unsafe { (*hashSet).ddictPtrTableSize };
    DEBUGLOG!();
    RETURN_ERROR_IF__5!(
        newTable.is_null(),
        c"Expanded hashset allocation failed!".as_ptr() as *mut u8
    );
    unsafe {
        (*hashSet).ddictPtrTable = newTable;
        (*hashSet).ddictPtrTableSize = newTableSize;
        (*hashSet).ddictPtrCount = 0;
    }
    for i in 0..oldTableSize {
        if !::slate_support::opaque_is_null(
            unsafe { *oldTable.wrapping_offset(i as isize) },
        ) {
            FORWARD_IF_ERROR!(
                ZSTD_DDictHashSet_emplaceDDict(
                    hashSet,
                    unsafe { *oldTable.wrapping_offset(i as isize) },
                ),
                c"".as_ptr() as *mut u8
            );
        }
    }
    ZSTD_customFree(oldTable as *mut (), customMem);
    DEBUGLOG!();
    0
}

/// Fetches a DDict with the given dictID
/// Returns the ZSTD_DDict* with the requested dictID. If it doesn't exist, then returns NULL.
fn ZSTD_DDictHashSet_getDDict(
    hashSet: *mut __SlateRecord_zstd_decompress_internal_h_105,
    dictID: u32,
) -> *const ZSTD_DDict_s {
    let mut idx: u64 = ZSTD_DDictHashSet_getIndex(
        hashSet as *const __SlateRecord_zstd_decompress_internal_h_105,
        dictID,
    );
    let idxRangeMask: u64 = unsafe { (*hashSet).ddictPtrTableSize.wrapping_sub(1) };
    DEBUGLOG!();
    loop {
        let currDictID: u64 = unsafe {
            ZSTD_getDictID_fromDDict(
                *(*hashSet).ddictPtrTable.wrapping_offset(idx as isize),
            ) as u64
        };
        if currDictID == (dictID as u64) || currDictID == 0 {
            // currDictID == 0 implies a NULL ddict entry
            break;
        } else {
            idx &= idxRangeMask; // Goes to start of table when we reach the end
            idx = idx.wrapping_add(1);
        }
    }
    DEBUGLOG!();
    unsafe { *(*hashSet).ddictPtrTable.wrapping_offset(idx as isize) }
}

/// Allocates space for and returns a ddict hash set
/// The hash set's ZSTD_DDict* table has all values automatically set to NULL to begin with.
/// Returns NULL if allocation failed.
fn ZSTD_createDDictHashSet(
    customMem: __SlateRecord_zstd_lib_h_1837,
) -> *mut __SlateRecord_zstd_decompress_internal_h_105 {
    let ret: *mut __SlateRecord_zstd_decompress_internal_h_105 = ZSTD_customMalloc(
        core::mem::size_of::<__SlateRecord_zstd_decompress_internal_h_105>() as u64,
        customMem,
    ) as *mut __SlateRecord_zstd_decompress_internal_h_105;
    DEBUGLOG!();
    if ::slate_support::opaque_is_null(ret) {
        return core::ptr::null_mut::<__SlateRecord_zstd_decompress_internal_h_105>();
    }
    unsafe {
        (*ret).ddictPtrTable = ZSTD_customCalloc(
            (DDICT_HASHSET_TABLE_BASE_SIZE as u64)
                .wrapping_mul(core::mem::size_of::<*mut ZSTD_DDict_s>() as u64),
            customMem,
        ) as *mut *const ZSTD_DDict_s;
    }
    if ::slate_support::opaque_is_null(unsafe { (*ret).ddictPtrTable }) {
        ZSTD_customFree(ret as *mut (), customMem);
        return core::ptr::null_mut::<__SlateRecord_zstd_decompress_internal_h_105>();
    }
    unsafe {
        (*ret).ddictPtrTableSize = DDICT_HASHSET_TABLE_BASE_SIZE as u64;
        (*ret).ddictPtrCount = 0;
    }
    ret
}

/// Frees the table of ZSTD_DDict* within a hashset, then frees the hashset itself.
/// Note: The ZSTD_DDict* within the table are NOT freed.
fn ZSTD_freeDDictHashSet(
    hashSet: *mut __SlateRecord_zstd_decompress_internal_h_105,
    customMem: __SlateRecord_zstd_lib_h_1837,
) {
    DEBUGLOG!();
    if !::slate_support::opaque_is_null(hashSet)
        && !::slate_support::opaque_is_null(unsafe { (*hashSet).ddictPtrTable }) {
        ZSTD_customFree(unsafe { (*hashSet).ddictPtrTable as *mut () }, customMem);
    }
    if !::slate_support::opaque_is_null(hashSet) {
        ZSTD_customFree(hashSet as *mut (), customMem);
    }
}

/// Public function: Adds a DDict into the ZSTD_DDictHashSet, possibly triggering a resize of the hash set.
/// Returns 0 on success, or a ZSTD error.
fn ZSTD_DDictHashSet_addDDict(
    hashSet: *mut __SlateRecord_zstd_decompress_internal_h_105,
    ddict: *const ZSTD_DDict_s,
    customMem: __SlateRecord_zstd_lib_h_1837,
) -> u64 {
    DEBUGLOG!();
    if (unsafe {
        ((*hashSet).ddictPtrCount
                .wrapping_mul(DDICT_HASHSET_MAX_LOAD_FACTOR_COUNT_MULT as u64)
                / (*hashSet).ddictPtrTableSize)
            .wrapping_mul(DDICT_HASHSET_MAX_LOAD_FACTOR_SIZE_MULT as u64)
    }) != 0 {
        FORWARD_IF_ERROR!(
            ZSTD_DDictHashSet_expand(hashSet, customMem),
            c"".as_ptr() as *mut u8
        );
    }
    FORWARD_IF_ERROR!(
        ZSTD_DDictHashSet_emplaceDDict(hashSet, ddict),
        c"".as_ptr() as *mut u8
    );
    0
}

/// Context management
#[unsafe(no_mangle)]
extern "C" fn ZSTD_sizeof_DCtx(dctx: *const ZSTD_DCtx_s) -> u64 {
    if ::slate_support::opaque_is_null(dctx) {
        return 0;
    } // support sizeof NULL
    (core::mem::size_of::<ZSTD_DCtx_s>() as u64)
        .wrapping_add(
            unsafe { ZSTD_sizeof_DDict((*dctx).ddictLocal as *const ZSTD_DDict_s) },
        )
        .wrapping_add(unsafe { (*dctx).inBuffSize })
        .wrapping_add(unsafe { (*dctx).outBuffSize })
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_estimateDCtxSize() -> u64 {
    core::mem::size_of::<ZSTD_DCtx_s>() as u64
}

fn ZSTD_startingInputLength(format: u32) -> u64 {
    let startingInputLength: u64 = ZSTD_FRAMEHEADERSIZE_PREFIX!(format) as u64;
    // only supports formats ZSTD_f_zstd1 and ZSTD_f_zstd1_magicless
    0i32;
    startingInputLength
}

fn ZSTD_DCtx_resetParameters(dctx: *mut ZSTD_DCtx_s) {
    0i32;
    unsafe {
        (*dctx).format = ZSTD_f_zstd1;
        (*dctx).maxWindowSize = ZSTD_MAXWINDOWSIZE_DEFAULT!() as u64;
        (*dctx).outBufferMode = ZSTD_bm_buffered;
        (*dctx).forceIgnoreChecksum = ZSTD_d_validateChecksum;
        (*dctx).refMultipleDDicts = ZSTD_rmd_refSingleDDict;
        (*dctx).disableHufAsm = 0;
        (*dctx).maxBlockSizeParam = 0;
    }
}

fn ZSTD_initDCtx_internal(dctx: *mut ZSTD_DCtx_s) {
    unsafe {
        (*dctx).staticSize = 0;
        (*dctx).ddict = core::ptr::null::<ZSTD_DDict_s>();
        (*dctx).ddictLocal = core::ptr::null_mut::<ZSTD_DDict_s>();
        (*dctx).dictEnd = core::ptr::null::<()>();
        (*dctx).ddictIsCold = 0;
        (*dctx).dictUses = ZSTD_dont_use;
        (*dctx).inBuff = core::ptr::null_mut::<u8>();
        (*dctx).inBuffSize = 0;
        (*dctx).outBuffSize = 0;
        (*dctx).streamStage = zdss_init;
        (*dctx).noForwardProgress = 0;
        (*dctx).oversizedDuration = 0;
        (*dctx).isFrameDecompression = 1;
        (*dctx).bmi2 = ZSTD_cpuSupportsBmi2();
        (*dctx).ddictSet = core::ptr::null_mut::<__SlateRecord_zstd_decompress_internal_h_105>();
    }
    ZSTD_DCtx_resetParameters(dctx);
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_initStaticDCtx(
    workspace: *mut (),
    workspaceSize: u64,
) -> *mut ZSTD_DCtx_s {
    let dctx: *mut ZSTD_DCtx_s = workspace as *mut ZSTD_DCtx_s;
    if (workspace as u64) & 7 != 0 {
        return core::ptr::null_mut::<ZSTD_DCtx_s>();
    } // 8-aligned
    if workspaceSize < (core::mem::size_of::<ZSTD_DCtx_s>() as u64) {
        return core::ptr::null_mut::<ZSTD_DCtx_s>();
    } // minimum size
    ZSTD_initDCtx_internal(dctx);
    unsafe {
        (*dctx).staticSize = workspaceSize;
        (*dctx).inBuff = dctx.wrapping_offset(1 as isize) as *mut u8;
    }
    dctx
}

fn ZSTD_createDCtx_internal(
    customMem: __SlateRecord_zstd_lib_h_1837,
) -> *mut ZSTD_DCtx_s {
    if ((customMem.customAlloc == None) as i32) ^ ((customMem.customFree == None) as i32)
        != 0 {
        return core::ptr::null_mut::<ZSTD_DCtx_s>();
    }
    let dctx: *mut ZSTD_DCtx_s = ZSTD_customMalloc(
        core::mem::size_of::<ZSTD_DCtx_s>() as u64,
        customMem,
    ) as *mut ZSTD_DCtx_s;
    if ::slate_support::opaque_is_null(dctx) {
        return core::ptr::null_mut::<ZSTD_DCtx_s>();
    }
    unsafe {
        (*dctx).customMem = customMem;
    }
    ZSTD_initDCtx_internal(dctx);
    dctx
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_createDCtx_advanced(
    customMem: __SlateRecord_zstd_lib_h_1837,
) -> *mut ZSTD_DCtx_s {
    ZSTD_createDCtx_internal(customMem)
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_createDCtx() -> *mut ZSTD_DCtx_s {
    DEBUGLOG!();
    ZSTD_createDCtx_internal(ZSTD_defaultCMem.0)
}

fn ZSTD_clearDict(dctx: *mut ZSTD_DCtx_s) {
    unsafe { ZSTD_freeDDict((*dctx).ddictLocal) };
    unsafe {
        (*dctx).ddictLocal = core::ptr::null_mut::<ZSTD_DDict_s>();
        (*dctx).ddict = core::ptr::null::<ZSTD_DDict_s>();
        (*dctx).dictUses = ZSTD_dont_use;
    }
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_freeDCtx(dctx: *mut ZSTD_DCtx_s) -> u64 {
    if ::slate_support::opaque_is_null(dctx) {
        return 0;
    } // support free on NULL
    RETURN_ERROR_IF__5!(
        (unsafe { (*dctx).staticSize }) != 0,
        c"not compatible with static DCtx".as_ptr() as *mut u8
    );
    let cMem: __SlateRecord_zstd_lib_h_1837 = unsafe { (*dctx).customMem };
    ZSTD_clearDict(dctx);
    ZSTD_customFree(unsafe { (*dctx).inBuff as *mut () }, cMem);
    unsafe {
        (*dctx).inBuff = core::ptr::null_mut::<u8>();
    }
    if !::slate_support::opaque_is_null(unsafe { (*dctx).ddictSet }) {
        ZSTD_freeDDictHashSet(unsafe { (*dctx).ddictSet }, cMem);
        unsafe {
            (*dctx).ddictSet = core::ptr::null_mut::<__SlateRecord_zstd_decompress_internal_h_105>();
        }
    }
    ZSTD_customFree(dctx as *mut (), cMem);
    0
}

/// no longer useful
#[unsafe(no_mangle)]
extern "C" fn ZSTD_copyDCtx(dstDCtx: *mut ZSTD_DCtx_s, srcDCtx: *const ZSTD_DCtx_s) {
    let toCopy: u64 = unsafe {
        ((core::ptr::addr_of_mut!((*dstDCtx).inBuff) as *mut u8)
            .offset_from((dstDCtx as *mut u8) as *mut u8) as i64) as u64
    };
    ZSTD_memcpy!(dstDCtx, srcDCtx, toCopy); // no need to copy workspace
}

/// Given a dctx with a digested frame params, re-selects the correct ZSTD_DDict based on
/// the requested dict ID from the frame. If there exists a reference to the correct ZSTD_DDict, then
/// accordingly sets the ddict to be used to decompress the frame.
///
/// If no DDict is found, then no action is taken, and the ZSTD_DCtx::ddict remains as-is.
///
/// ZSTD_d_refMultipleDDicts must be enabled for this function to be called.
fn ZSTD_DCtx_selectFrameDDict(dctx: *mut ZSTD_DCtx_s) {
    0i32;
    DEBUGLOG!();
    if !::slate_support::opaque_is_null(unsafe { (*dctx).ddict }) {
        let frameDDict: *const ZSTD_DDict_s = unsafe {
            ZSTD_DDictHashSet_getDDict((*dctx).ddictSet, (*dctx).fParams.dictID)
        };
        if !::slate_support::opaque_is_null(frameDDict) {
            DEBUGLOG!();
            ZSTD_clearDict(dctx);
            unsafe {
                (*dctx).dictID = (*dctx).fParams.dictID;
                (*dctx).ddict = frameDDict;
                (*dctx).dictUses = ZSTD_use_indefinitely;
            }
        }
    }
}

// Frame header decoding
/// ZSTD_isFrame() :
/// Tells if the content of `buffer` starts with a valid Frame Identifier.
/// Note : Frame Identifier is 4 bytes. If `size < 4`, @return will always be 0.
/// Note 2 : Legacy Frame Identifiers are considered valid only if Legacy Support is enabled.
/// Note 3 : Skippable Frame Identifiers are considered valid.
#[unsafe(no_mangle)]
extern "C" fn ZSTD_isFrame(buffer: *const (), size: u64) -> u32 {
    if size < (ZSTD_FRAMEIDSIZE as u64) {
        return 0;
    }
    let magic: u32 = MEM_readLE32(buffer);
    if magic == ZSTD_MAGICNUMBER {
        return 1;
    }
    if magic & ZSTD_MAGIC_SKIPPABLE_MASK == (ZSTD_MAGIC_SKIPPABLE_START as u32) {
        return 1;
    }
    0
}

/// ZSTD_isSkippableFrame() :
/// Tells if the content of `buffer` starts with a valid Frame Identifier for a skippable frame.
/// Note : Frame Identifier is 4 bytes. If `size < 4`, @return will always be 0.
#[unsafe(no_mangle)]
extern "C" fn ZSTD_isSkippableFrame(buffer: *const (), size: u64) -> u32 {
    if size < (ZSTD_FRAMEIDSIZE as u64) {
        return 0;
    }
    let magic: u32 = MEM_readLE32(buffer);
    if magic & ZSTD_MAGIC_SKIPPABLE_MASK == (ZSTD_MAGIC_SKIPPABLE_START as u32) {
        return 1;
    }
    0
}

/// ZSTD_frameHeaderSize_internal() :
///  srcSize must be large enough to reach header size fields.
///  note : only works for formats ZSTD_f_zstd1 and ZSTD_f_zstd1_magicless.
/// @return : size of the Frame Header
///           or an error code, which can be tested with ZSTD_isError()
fn ZSTD_frameHeaderSize_internal(src: *const (), srcSize: u64, format: u32) -> u64 {
    let minInputSize: u64 = ZSTD_startingInputLength(format);
    RETURN_ERROR_IF__3!(srcSize < minInputSize, c"".as_ptr() as *mut u8);
    let fhd: u8 = unsafe {
        *(src as *const u8).wrapping_offset(minInputSize.wrapping_sub(1) as isize)
    };
    let dictID: u32 = ((fhd as i32) & 3) as u32;
    let singleSegment: u32 = ((fhd as i32) >> 5i32 & 1) as u32;
    let fcsId: u32 = ((fhd as i32) >> 6i32) as u32;
    minInputSize
        .wrapping_add(((singleSegment == 0) as i32) as u64)
        .wrapping_add(ZSTD_did_fieldSize.0[dictID as usize])
        .wrapping_add(ZSTD_fcs_fieldSize.0[fcsId as usize])
        .wrapping_add(((singleSegment != 0 && fcsId == 0) as i32) as u64)
}

/// ZSTD_frameHeaderSize() :
///  srcSize must be >= ZSTD_frameHeaderSize_prefix.
/// @return : size of the Frame Header,
///           or an error code (if srcSize is too small)
#[unsafe(no_mangle)]
extern "C" fn ZSTD_frameHeaderSize(src: *const (), srcSize: u64) -> u64 {
    ZSTD_frameHeaderSize_internal(src, srcSize, ZSTD_f_zstd1)
}

/// ZSTD_getFrameHeader_advanced() :
///  decode Frame Header, or require larger `srcSize`.
///  note : only works for formats ZSTD_f_zstd1 and ZSTD_f_zstd1_magicless
/// @return : 0, `zfhPtr` is correctly filled,
///          >0, `srcSize` is too small, value is wanted `srcSize` amount,
///           or an error code, which can be tested using ZSTD_isError()
#[unsafe(no_mangle)]
extern "C" fn ZSTD_getFrameHeader_advanced(
    zfhPtr: *mut __SlateRecord_zstd_lib_h_1479,
    src: *const (),
    srcSize: u64,
    format: u32,
) -> u64 {
    let ip: *const u8 = src as *const u8;
    let minInputSize: u64 = ZSTD_startingInputLength(format);
    DEBUGLOG!();
    if srcSize > 0 {
        // note : technically could be considered an assert(), since it's an invalid entry
        RETURN_ERROR_IF__12!(
            ::slate_support::opaque_is_null(src),
            c"invalid parameter : src==NULL, but srcSize>0".as_ptr() as *mut u8
        );
    }
    if srcSize < minInputSize {
        if srcSize > 0 && format != ZSTD_f_zstd1_magicless {
            // when receiving less than @minInputSize bytes,
            // control these bytes at least correspond to a supported magic number
            // in order to error out early if they don't.
            let toCopy: u64 = MIN__5!(4i32, srcSize);
            let mut hbuf: [u8; 4] = [0u8; 4];
            MEM_writeLE32(hbuf.as_mut_ptr() as *mut (), ZSTD_MAGICNUMBER);
            0i32;
            ZSTD_memcpy__2!(hbuf.as_mut_ptr(), src, toCopy);
            if MEM_readLE32(hbuf.as_mut_ptr() as *const ()) != ZSTD_MAGICNUMBER {
                // not a zstd frame : let's check if it's a skippable frame
                MEM_writeLE32(
                    hbuf.as_mut_ptr() as *mut (),
                    ZSTD_MAGIC_SKIPPABLE_START as u32,
                );
                ZSTD_memcpy__2!(hbuf.as_mut_ptr(), src, toCopy);
                if MEM_readLE32(hbuf.as_mut_ptr() as *const ())
                    & ZSTD_MAGIC_SKIPPABLE_MASK != (ZSTD_MAGIC_SKIPPABLE_START as u32) {
                    RETURN_ERROR__5!(
                        c"first bytes don't correspond to any supported magic number"
                            .as_ptr() as *mut u8
                    );
                }
            }
        }
        return minInputSize;
    }
    ZSTD_memset!(
        zfhPtr,
        0i32,
        core::mem::size_of::<__SlateRecord_zstd_lib_h_1479>() as u64
    ); // not strictly necessary, but static analyzers may not understand that zfhPtr will be read only if return value is zero, since they are 2 different signals
    if format != ZSTD_f_zstd1_magicless && MEM_readLE32(src) != ZSTD_MAGICNUMBER {
        if MEM_readLE32(src) & ZSTD_MAGIC_SKIPPABLE_MASK
            == (ZSTD_MAGIC_SKIPPABLE_START as u32) {
            // skippable frame
            if srcSize < (ZSTD_SKIPPABLEHEADERSIZE as u64) {
                return ZSTD_SKIPPABLEHEADERSIZE as u64;
            } // magic number + frame length
            ZSTD_memset!(
                zfhPtr,
                0i32,
                core::mem::size_of::<__SlateRecord_zstd_lib_h_1479>() as u64
            );
            unsafe {
                (*zfhPtr).frameType = ZSTD_skippableFrame;
                (*zfhPtr).dictID = MEM_readLE32(src)
                    .wrapping_sub(ZSTD_MAGIC_SKIPPABLE_START as u32);
                (*zfhPtr).headerSize = ZSTD_SKIPPABLEHEADERSIZE as u32;
                (*zfhPtr).frameContentSize = MEM_readLE32(
                    (src as *const u8).wrapping_offset(ZSTD_FRAMEIDSIZE as isize)
                        as *const (),
                ) as u64;
            }
            return 0;
        }
        RETURN_ERROR__5!(c"".as_ptr() as *mut u8);
    }
    // ensure there is enough `srcSize` to fully read/decode frame header
    let fhsize: u64 = ZSTD_frameHeaderSize_internal(src, srcSize, format);
    if srcSize < fhsize {
        return fhsize;
    }
    unsafe {
        (*zfhPtr).headerSize = fhsize as u32;
    }
    let fhdByte: u8 = unsafe {
        *ip.wrapping_offset(minInputSize.wrapping_sub(1) as isize)
    };
    let mut pos: u64 = minInputSize;
    let dictIDSizeCode: u32 = ((fhdByte as i32) & 3) as u32;
    let checksumFlag: u32 = ((fhdByte as i32) >> 2i32 & 1) as u32;
    let singleSegment: u32 = ((fhdByte as i32) >> 5i32 & 1) as u32;
    let fcsID: u32 = ((fhdByte as i32) >> 6i32) as u32;
    let mut windowSize: u64 = 0;
    let mut dictID: u32 = 0;
    let mut frameContentSize: u64 = ZSTD_CONTENTSIZE_UNKNOWN!();
    RETURN_ERROR_IF__10!(
        (fhdByte as i32) & 0x08 != 0,
        c"reserved bits, must be zero".as_ptr() as *mut u8
    );
    if singleSegment == 0 {
        let __v0: u64 = pos;
        pos = __v0.wrapping_add(1);
        let wlByte: u8 = unsafe { *ip.wrapping_offset(__v0 as isize) };
        let windowLog: u32 = ((wlByte as i32) >> 3i32)
            .wrapping_add(ZSTD_WINDOWLOG_ABSOLUTEMIN) as u32;
        RETURN_ERROR_IF__7!(
            windowLog
                > ((if (core::mem::size_of::<u64>() as u64) == 4 {
                    30i32
                } else {
                    31i32
                }) as u32),
            c"".as_ptr() as *mut u8
        );
        windowSize = 1u64 << windowLog;
        windowSize = windowSize
            .wrapping_add(
                (windowSize >> 3i32).wrapping_mul(((wlByte as i32) & 7) as u64),
            );
    }
    match dictIDSizeCode {
        0 => {}
        1 => {
            dictID = unsafe { *ip.wrapping_offset(pos as isize) as u32 };
            pos = pos.wrapping_add(1);
        }
        2 => {
            dictID = MEM_readLE16(ip.wrapping_offset(pos as isize) as *const ()) as u32;
            pos = pos.wrapping_add(2);
        }
        3 => {
            dictID = MEM_readLE32(ip.wrapping_offset(pos as isize) as *const ());
            pos = pos.wrapping_add(4);
        }
        _ => {
            0i32; // impossible
        }
    }
    match fcsID {
        0 => {
            if singleSegment != 0 {
                frameContentSize = unsafe { *ip.wrapping_offset(pos as isize) as u64 };
            }
        }
        1 => {
            frameContentSize = (MEM_readLE16(
                    ip.wrapping_offset(pos as isize) as *const (),
                ) as i32)
                .wrapping_add(256) as u64;
        }
        2 => {
            frameContentSize = MEM_readLE32(
                ip.wrapping_offset(pos as isize) as *const (),
            ) as u64;
        }
        3 => {
            frameContentSize = MEM_readLE64(
                ip.wrapping_offset(pos as isize) as *const (),
            );
        }
        _ => {
            0i32; // impossible
            if singleSegment != 0 {
                frameContentSize = unsafe { *ip.wrapping_offset(pos as isize) as u64 };
            }
        }
    }
    if singleSegment != 0 {
        windowSize = frameContentSize;
    }
    unsafe {
        (*zfhPtr).frameType = ZSTD_frame;
        (*zfhPtr).frameContentSize = frameContentSize;
        (*zfhPtr).windowSize = windowSize;
        (*zfhPtr).blockSizeMax = MIN__2!(windowSize, 1i32 << 17i32) as u32;
        (*zfhPtr).dictID = dictID;
        (*zfhPtr).checksumFlag = checksumFlag;
    }
    0
}

/// ZSTD_getFrameHeader() :
///  decode Frame Header, or require larger `srcSize`.
///  note : this function does not consume input, it only reads it.
/// @return : 0, `zfhPtr` is correctly filled,
///          >0, `srcSize` is too small, value is wanted `srcSize` amount,
///           or an error code, which can be tested using ZSTD_isError()
#[unsafe(no_mangle)]
extern "C" fn ZSTD_getFrameHeader(
    zfhPtr: *mut __SlateRecord_zstd_lib_h_1479,
    src: *const (),
    srcSize: u64,
) -> u64 {
    ZSTD_getFrameHeader_advanced(zfhPtr, src, srcSize, ZSTD_f_zstd1)
}

/// ZSTD_getFrameContentSize() :
///  compatible with legacy mode
/// @return : decompressed size of the single frame pointed to be `src` if known, otherwise
///         - ZSTD_CONTENTSIZE_UNKNOWN if the size cannot be determined
///         - ZSTD_CONTENTSIZE_ERROR if an error occurred (e.g. invalid magic number, srcSize too small)
#[unsafe(no_mangle)]
extern "C" fn ZSTD_getFrameContentSize(src: *const (), srcSize: u64) -> u64 {
    let mut zfh: __SlateRecord_zstd_lib_h_1479 = __SlateRecord_zstd_lib_h_1479::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(zfh) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 48usize) };
    }
    if ZSTD_getFrameHeader(core::ptr::addr_of_mut!(zfh), src, srcSize) != 0 {
        return ZSTD_CONTENTSIZE_ERROR!();
    }
    if zfh.frameType == ZSTD_skippableFrame {
        return 0;
    } else {
        return zfh.frameContentSize;
    }
}

fn readSkippableFrameSize(src: *const (), srcSize: u64) -> u64 {
    let skippableHeaderSize: u64 = ZSTD_SKIPPABLEHEADERSIZE as u64;
    let mut sizeU32: u32 = 0;
    RETURN_ERROR_IF__3!(
        srcSize < (ZSTD_SKIPPABLEHEADERSIZE as u64),
        c"".as_ptr() as *mut u8
    );
    sizeU32 = MEM_readLE32(
        (src as *const u8).wrapping_offset(ZSTD_FRAMEIDSIZE as isize) as *const (),
    );
    RETURN_ERROR_IF__10!(
        sizeU32.wrapping_add(ZSTD_SKIPPABLEHEADERSIZE as u32) < sizeU32,
        c"".as_ptr() as *mut u8
    );
    let skippableSize: u64 = skippableHeaderSize.wrapping_add(sizeU32 as u64);
    RETURN_ERROR_IF__3!(skippableSize > srcSize, c"".as_ptr() as *mut u8);
    skippableSize
}

/// ZSTD_readSkippableFrame() :
/// Retrieves content of a skippable frame, and writes it to dst buffer.
///
/// The parameter magicVariant will receive the magicVariant that was supplied when the frame was written,
/// i.e. magicNumber - ZSTD_MAGIC_SKIPPABLE_START.  This can be NULL if the caller is not interested
/// in the magicVariant.
///
/// Returns an error if destination buffer is not large enough, or if this is not a valid skippable frame.
///
/// @return : number of bytes written or a ZSTD error.
///
/// # Arguments
///
/// * `magicVariant` - optional, can be NULL
#[unsafe(no_mangle)]
extern "C" fn ZSTD_readSkippableFrame(
    dst: *mut (),
    dstCapacity: u64,
    magicVariant: *mut u32,
    src: *const (),
    srcSize: u64,
) -> u64 {
    RETURN_ERROR_IF__3!(
        srcSize < (ZSTD_SKIPPABLEHEADERSIZE as u64),
        c"".as_ptr() as *mut u8
    );
    let magicNumber: u32 = MEM_readLE32(src);
    let skippableFrameSize: u64 = readSkippableFrameSize(src, srcSize);
    let skippableContentSize: u64 = skippableFrameSize
        .wrapping_sub(ZSTD_SKIPPABLEHEADERSIZE as u64);
    // check input validity
    RETURN_ERROR_IF__10!(
        !(ZSTD_isSkippableFrame(src, srcSize) != 0),
        c"".as_ptr() as *mut u8
    );
    RETURN_ERROR_IF__3!(
        skippableFrameSize < (ZSTD_SKIPPABLEHEADERSIZE as u64)
            || skippableFrameSize > srcSize,
        c"".as_ptr() as *mut u8
    );
    RETURN_ERROR_IF__2!(skippableContentSize > dstCapacity, c"".as_ptr() as *mut u8);
    // deliver payload
    if skippableContentSize > 0 && !::slate_support::opaque_is_null(dst) {
        ZSTD_memcpy__3!(
            dst,
            (src as *const u8).wrapping_offset(ZSTD_SKIPPABLEHEADERSIZE as isize),
            skippableContentSize
        );
    }
    if !::slate_support::opaque_is_null(magicVariant) {
        unsafe {
            *magicVariant = magicNumber.wrapping_sub(ZSTD_MAGIC_SKIPPABLE_START as u32);
        }
    }
    skippableContentSize
}

/// ZSTD_findDecompressedSize() :
///  `srcSize` must be the exact length of some number of ZSTD compressed and/or
///      skippable frames
///  note: compatible with legacy mode
/// @return : decompressed size of the frames contained
#[unsafe(no_mangle)]
extern "C" fn ZSTD_findDecompressedSize(mut src: *const (), mut srcSize: u64) -> u64 {
    let mut totalDstSize: u64 = 0;
    while srcSize >= ZSTD_startingInputLength(ZSTD_f_zstd1) {
        let magicNumber: u32 = MEM_readLE32(src);
        if magicNumber & ZSTD_MAGIC_SKIPPABLE_MASK
            == (ZSTD_MAGIC_SKIPPABLE_START as u32) {
            let skippableSize: u64 = readSkippableFrameSize(src, srcSize);
            if ERR_isError(skippableSize) != 0 {
                return ZSTD_CONTENTSIZE_ERROR!();
            }
            0i32;
            src = (src as *const u8).wrapping_offset(skippableSize as isize)
                as *const ();
            srcSize = srcSize.wrapping_sub(skippableSize);
            continue;
        }
        let fcs: u64 = ZSTD_getFrameContentSize(src, srcSize);
        if fcs >= ZSTD_CONTENTSIZE_ERROR!() {
            return fcs;
        }
        if totalDstSize.wrapping_add(fcs) < totalDstSize {
            return ZSTD_CONTENTSIZE_ERROR!();
        } // check for overflow
        totalDstSize = totalDstSize.wrapping_add(fcs);
        // skip to next frame
        let frameSrcSize: u64 = ZSTD_findFrameCompressedSize(src, srcSize);
        if ERR_isError(frameSrcSize) != 0 {
            return ZSTD_CONTENTSIZE_ERROR!();
        }
        0i32;
        src = (src as *const u8).wrapping_offset(frameSrcSize as isize) as *const ();
        srcSize = srcSize.wrapping_sub(frameSrcSize);
    } // while (srcSize >= ZSTD_frameHeaderSize_prefix)
    if srcSize != 0 {
        return ZSTD_CONTENTSIZE_ERROR!();
    }
    totalDstSize
}

/// ZSTD_getDecompressedSize() :
/// *  compatible with legacy mode
/// * @return : decompressed size if known, 0 otherwise
///             note : 0 can mean any of the following :
///                   - frame content is empty
///                   - decompressed size field is not present in frame header
///                   - frame header unknown / not supported
///                   - frame header not complete (`srcSize` too small)
#[unsafe(no_mangle)]
extern "C" fn ZSTD_getDecompressedSize(src: *const (), srcSize: u64) -> u64 {
    let ret: u64 = ZSTD_getFrameContentSize(src, srcSize);
    ZSTD_STATIC_ASSERT!();
    if ret >= ZSTD_CONTENTSIZE_ERROR!() { 0 } else { ret }
}

/// ZSTD_decodeFrameHeader() :
/// `headerSize` must be the size provided by ZSTD_frameHeaderSize().
/// If multiple DDict references are enabled, also will choose the correct DDict to use.
/// @return : 0 if success, or an error code, which can be tested using ZSTD_isError()
fn ZSTD_decodeFrameHeader(
    dctx: *mut ZSTD_DCtx_s,
    src: *const (),
    headerSize: u64,
) -> u64 {
    let result: u64 = unsafe {
        ZSTD_getFrameHeader_advanced(
            core::ptr::addr_of_mut!((*dctx).fParams),
            src,
            headerSize,
            (*dctx).format,
        )
    };
    if ERR_isError(result) != 0 {
        return result;
    } // invalid header
    RETURN_ERROR_IF__3!(result > 0, c"headerSize too small".as_ptr() as *mut u8);
    // Reference DDict requested by frame if dctx references multiple ddicts
    if (unsafe { (*dctx).refMultipleDDicts }) == ZSTD_rmd_refMultipleDDicts
        && !::slate_support::opaque_is_null(unsafe { (*dctx).ddictSet }) {
        ZSTD_DCtx_selectFrameDDict(dctx);
    }
    // Skip the dictID check in fuzzing mode, because it makes the search
    // harder.
    RETURN_ERROR_IF__15!(
        (unsafe { (*dctx).fParams.dictID }) != 0
            && unsafe { (*dctx).dictID != (*dctx).fParams.dictID },
        c"".as_ptr() as *mut u8
    );
    unsafe {
        (*dctx).validateChecksum = (((*dctx).fParams.checksumFlag != 0
            && (*dctx).forceIgnoreChecksum == 0) as i32) as u32;
    }
    if (unsafe { (*dctx).validateChecksum }) != 0 {
        unsafe { xxh64_reset(core::ptr::addr_of_mut!((*dctx).xxhState), 0u64) };
    }
    unsafe {
        (*dctx).processedCSize = (*dctx).processedCSize.wrapping_add(headerSize);
    }
    0
}

fn ZSTD_errorFrameSizeInfo(ret: u64) -> __SlateRecord_zstd_internal_h_278 {
    let mut frameSizeInfo: __SlateRecord_zstd_internal_h_278 = __SlateRecord_zstd_internal_h_278::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(frameSizeInfo) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    frameSizeInfo.compressedSize = ret;
    frameSizeInfo.decompressedBound = ZSTD_CONTENTSIZE_ERROR!();
    return frameSizeInfo;
}

fn ZSTD_findFrameSizeInfo(
    src: *const (),
    srcSize: u64,
    format: u32,
) -> __SlateRecord_zstd_internal_h_278 {
    let mut frameSizeInfo: __SlateRecord_zstd_internal_h_278 = __SlateRecord_zstd_internal_h_278::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(frameSizeInfo) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    ZSTD_memset!(
        core::ptr::addr_of_mut!(frameSizeInfo),
        0i32,
        core::mem::size_of::<__SlateRecord_zstd_internal_h_278>() as u64
    );
    if format == ZSTD_f_zstd1 && srcSize >= (ZSTD_SKIPPABLEHEADERSIZE as u64)
        && MEM_readLE32(src) & ZSTD_MAGIC_SKIPPABLE_MASK
            == (ZSTD_MAGIC_SKIPPABLE_START as u32) {
        frameSizeInfo.compressedSize = readSkippableFrameSize(src, srcSize);
        0i32;
        return frameSizeInfo;
    } else {
        let mut ip: *const u8 = src as *const u8;
        let ipstart: *const u8 = ip;
        let mut remainingSize: u64 = srcSize;
        let mut nbBlocks: u64 = 0;
        let mut zfh: __SlateRecord_zstd_lib_h_1479 = __SlateRecord_zstd_lib_h_1479::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(zfh) as *mut _) as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 48usize)
            };
        }
        // Extract Frame Header
        let ret: u64 = ZSTD_getFrameHeader_advanced(
            core::ptr::addr_of_mut!(zfh),
            src,
            srcSize,
            format,
        );
        if ERR_isError(ret) != 0 {
            return ZSTD_errorFrameSizeInfo(ret);
        }
        if ret > 0 {
            return ZSTD_errorFrameSizeInfo(ERROR__2!());
        }
        ip = ip.wrapping_offset(zfh.headerSize as isize);
        remainingSize = remainingSize.wrapping_sub(zfh.headerSize as u64);
        // Iterate over each block
        loop {
            let mut blockProperties: __SlateRecord_zstd_internal_h_291 = __SlateRecord_zstd_internal_h_291::ZERO;
            {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(blockProperties)
                    as *mut _) as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize)
                };
            }
            let cBlockSize: u64 = unsafe {
                ZSTD_getcBlockSize(
                    ip as *const (),
                    remainingSize,
                    core::ptr::addr_of_mut!(blockProperties),
                )
            };
            if ERR_isError(cBlockSize) != 0 {
                return ZSTD_errorFrameSizeInfo(cBlockSize);
            }
            if (unsafe { ZSTD_blockHeaderSize.wrapping_add(cBlockSize) })
                > remainingSize {
                return ZSTD_errorFrameSizeInfo(ERROR__2!());
            }
            ip = ip
                .wrapping_offset(
                    unsafe { ZSTD_blockHeaderSize.wrapping_add(cBlockSize) as isize },
                );
            remainingSize = remainingSize
                .wrapping_sub(unsafe { ZSTD_blockHeaderSize.wrapping_add(cBlockSize) });
            nbBlocks = nbBlocks.wrapping_add(1);
            if blockProperties.lastBlock != 0 {
                break;
            }
        }
        // Final frame content checksum
        if zfh.checksumFlag != 0 {
            if remainingSize < 4 {
                return ZSTD_errorFrameSizeInfo(ERROR__2!());
            }
            ip = ip.wrapping_offset(4 as isize);
        }
        frameSizeInfo.nbBlocks = nbBlocks;
        frameSizeInfo.compressedSize = unsafe {
            (ip.offset_from(ipstart as *const u8) as i64) as u64
        };
        frameSizeInfo.decompressedBound = if zfh.frameContentSize
            != ZSTD_CONTENTSIZE_UNKNOWN!() {
            zfh.frameContentSize
        } else {
            (nbBlocks as u64).wrapping_mul(zfh.blockSizeMax as u64)
        };
        return frameSizeInfo;
    }
}

fn ZSTD_findFrameCompressedSize_advanced(
    src: *const (),
    srcSize: u64,
    format: u32,
) -> u64 {
    let frameSizeInfo: __SlateRecord_zstd_internal_h_278 = ZSTD_findFrameSizeInfo(
        src,
        srcSize,
        format,
    );
    frameSizeInfo.compressedSize
}

/// ZSTD_findFrameCompressedSize() :
/// See docs in zstd.h
/// Note: compatible with legacy mode
#[unsafe(no_mangle)]
extern "C" fn ZSTD_findFrameCompressedSize(src: *const (), srcSize: u64) -> u64 {
    ZSTD_findFrameCompressedSize_advanced(src, srcSize, ZSTD_f_zstd1)
}

/// ZSTD_decompressBound() :
/// compatible with legacy mode
/// `src` must point to the start of a ZSTD frame or a skippable frame
/// `srcSize` must be at least as large as the frame contained
/// @return : the maximum decompressed size of the compressed source
#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressBound(mut src: *const (), mut srcSize: u64) -> u64 {
    let mut bound: u64 = 0;
    // Iterate over each frame
    while srcSize > 0 {
        let frameSizeInfo: __SlateRecord_zstd_internal_h_278 = ZSTD_findFrameSizeInfo(
            src,
            srcSize,
            ZSTD_f_zstd1,
        );
        let compressedSize: u64 = frameSizeInfo.compressedSize;
        let decompressedBound: u64 = frameSizeInfo.decompressedBound;
        if ERR_isError(compressedSize) != 0
            || decompressedBound == ZSTD_CONTENTSIZE_ERROR!() {
            return ZSTD_CONTENTSIZE_ERROR!();
        }
        0i32;
        src = (src as *const u8).wrapping_offset(compressedSize as isize) as *const ();
        srcSize = srcSize.wrapping_sub(compressedSize);
        bound = bound.wrapping_add(decompressedBound);
    }
    bound
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressionMargin(mut src: *const (), mut srcSize: u64) -> u64 {
    let mut margin: u64 = 0;
    let mut maxBlockSize: u32 = 0;
    // Iterate over each frame
    while srcSize > 0 {
        let frameSizeInfo: __SlateRecord_zstd_internal_h_278 = ZSTD_findFrameSizeInfo(
            src,
            srcSize,
            ZSTD_f_zstd1,
        );
        let compressedSize: u64 = frameSizeInfo.compressedSize;
        let decompressedBound: u64 = frameSizeInfo.decompressedBound;
        let mut zfh: __SlateRecord_zstd_lib_h_1479 = __SlateRecord_zstd_lib_h_1479::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(zfh) as *mut _) as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 48usize)
            };
        }
        FORWARD_IF_ERROR!(
            ZSTD_getFrameHeader(core::ptr::addr_of_mut!(zfh), src, srcSize),
            c"".as_ptr() as *mut u8
        );
        if ERR_isError(compressedSize) != 0
            || decompressedBound == ZSTD_CONTENTSIZE_ERROR!() {
            return ERROR!();
        }
        if zfh.frameType == ZSTD_frame {
            // Add the frame header to our margin
            margin = margin.wrapping_add(zfh.headerSize as u64);
            // Add the checksum to our margin
            margin = margin
                .wrapping_add((if zfh.checksumFlag != 0 { 4i32 } else { 0i32 }) as u64);
            // Add 3 bytes per block
            margin = margin.wrapping_add(3u64.wrapping_mul(frameSizeInfo.nbBlocks));
            // Compute the max block size
            maxBlockSize = MAX!(maxBlockSize, zfh.blockSizeMax);
        } else {
            0i32;
            // Add the entire skippable frame size to our margin.
            margin = margin.wrapping_add(compressedSize);
        }
        0i32;
        src = (src as *const u8).wrapping_offset(compressedSize as isize) as *const ();
        srcSize = srcSize.wrapping_sub(compressedSize);
    }
    // Add the max block size back to the margin.
    margin = margin.wrapping_add(maxBlockSize as u64);
    margin
}

// Frame decoding
/// ZSTD_insertBlock() :
/// insert `src` block into `dctx` history. Useful to track uncompressed blocks.
#[unsafe(no_mangle)]
extern "C" fn ZSTD_insertBlock(
    dctx: *mut ZSTD_DCtx_s,
    blockStart: *const (),
    blockSize: u64,
) -> u64 {
    DEBUGLOG!();
    unsafe { ZSTD_checkContinuity(dctx, blockStart, blockSize) };
    unsafe {
        (*dctx).previousDstEnd = (blockStart as *const u8)
            .wrapping_offset(blockSize as isize) as *const ();
    }
    blockSize
}

fn ZSTD_copyRawBlock(
    dst: *mut (),
    dstCapacity: u64,
    src: *const (),
    srcSize: u64,
) -> u64 {
    DEBUGLOG!();
    RETURN_ERROR_IF__2!(srcSize > dstCapacity, c"".as_ptr() as *mut u8);
    if ::slate_support::opaque_is_null(dst) {
        if srcSize == 0 {
            return 0;
        }
        RETURN_ERROR__4!(c"".as_ptr() as *mut u8);
    }
    ZSTD_memmove__3!(dst, src, srcSize);
    srcSize
}

fn ZSTD_setRleBlock(dst: *mut (), dstCapacity: u64, b: u8, regenSize: u64) -> u64 {
    RETURN_ERROR_IF__2!(regenSize > dstCapacity, c"".as_ptr() as *mut u8);
    if ::slate_support::opaque_is_null(dst) {
        if regenSize == 0 {
            return 0;
        }
        RETURN_ERROR__4!(c"".as_ptr() as *mut u8);
    }
    ZSTD_memset__2!(dst, b, regenSize);
    regenSize
}

fn ZSTD_DCtx_trace_end(
    dctx: *const ZSTD_DCtx_s,
    uncompressedSize: u64,
    compressedSize: u64,
    streaming: i32,
) {
    dctx;
    uncompressedSize;
    compressedSize;
    streaming;
}

/// ZSTD_decompressFrame() :
/// @dctx must be properly initialized
///  will update *srcPtr and *srcSizePtr,
///  to make *srcPtr progress by one frame.
fn ZSTD_decompressFrame(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    dstCapacity: u64,
    srcPtr: &mut *const (),
    srcSizePtr: &mut u64,
) -> u64 {
    let istart: *const u8 = *srcPtr as *const u8;
    let mut ip: *const u8 = istart;
    let ostart: *mut u8 = dst as *mut u8;
    let oend: *mut u8 = if dstCapacity != 0 {
        ostart.wrapping_offset(dstCapacity as isize)
    } else {
        ostart
    };
    let mut op: *mut u8 = ostart;
    let mut remainingSrcSize: u64 = *srcSizePtr;
    DEBUGLOG!();
    // check
    RETURN_ERROR_IF__3!(
        remainingSrcSize
            < unsafe {
                (ZSTD_FRAMEHEADERSIZE_MIN!((*dctx).format) as u64)
                    .wrapping_add(ZSTD_blockHeaderSize)
            },
        c"".as_ptr() as *mut u8
    );
    // Frame Header
    let frameHeaderSize: u64 = unsafe {
        ZSTD_frameHeaderSize_internal(
            ip as *const (),
            ZSTD_FRAMEHEADERSIZE_PREFIX!((*dctx).format) as u64,
            (*dctx).format,
        )
    };
    if ERR_isError(frameHeaderSize) != 0 {
        return frameHeaderSize;
    }
    RETURN_ERROR_IF__3!(
        remainingSrcSize < frameHeaderSize.wrapping_add(unsafe { ZSTD_blockHeaderSize }),
        c"".as_ptr() as *mut u8
    );
    FORWARD_IF_ERROR!(
        ZSTD_decodeFrameHeader(dctx, ip as *const (), frameHeaderSize),
        c"".as_ptr() as *mut u8
    );
    ip = ip.wrapping_offset(frameHeaderSize as isize);
    remainingSrcSize = remainingSrcSize.wrapping_sub(frameHeaderSize);
    // Shrink the blockSizeMax if enabled
    if (unsafe { (*dctx).maxBlockSizeParam }) != 0 {
        unsafe {
            (*dctx).fParams.blockSizeMax = MIN!(
                (*dctx).fParams.blockSizeMax,
                (*dctx).maxBlockSizeParam as u32
            );
        }
    }
    // Loop on each block
    loop {
        let mut oBlockEnd: *mut u8 = oend;
        let mut decodedSize: u64 = 0;
        let mut blockProperties: __SlateRecord_zstd_internal_h_291 = __SlateRecord_zstd_internal_h_291::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(blockProperties) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize)
            };
        }
        let cBlockSize: u64 = unsafe {
            ZSTD_getcBlockSize(
                ip as *const (),
                remainingSrcSize,
                core::ptr::addr_of_mut!(blockProperties),
            )
        };
        if ERR_isError(cBlockSize) != 0 {
            return cBlockSize;
        }
        ip = ip.wrapping_offset(unsafe { ZSTD_blockHeaderSize as isize });
        remainingSrcSize = remainingSrcSize
            .wrapping_sub(unsafe { ZSTD_blockHeaderSize });
        RETURN_ERROR_IF__3!(cBlockSize > remainingSrcSize, c"".as_ptr() as *mut u8);
        if ip >= (op as *const u8) && ip < (oBlockEnd as *const u8) {
            // We are decompressing in-place. Limit the output pointer so that we
            // don't overwrite the block that we are currently reading. This will
            // fail decompression if the input & output pointers aren't spaced
            // far enough apart.
            //
            // This is important to set, even when the pointers are far enough
            // apart, because ZSTD_decompressBlock_internal() can decide to store
            // literals in the output buffer, after the block it is decompressing.
            // Since we don't want anything to overwrite our input, we have to tell
            // ZSTD_decompressBlock_internal to never write past ip.
            //
            // See ZSTD_allocateLiteralsBuffer() for reference.
            oBlockEnd = op
                .wrapping_offset(
                    unsafe { (ip.offset_from(op as *const u8) as i64) as isize },
                );
        }
        match blockProperties.blockType {
            bt_compressed => {
                0i32;
                decodedSize = unsafe {
                    ZSTD_decompressBlock_internal(
                        dctx,
                        op as *mut (),
                        (oBlockEnd.offset_from(op as *mut u8) as i64) as u64,
                        ip as *const (),
                        cBlockSize,
                        not_streaming,
                    )
                };
            }
            bt_raw => {
                decodedSize = ZSTD_copyRawBlock(
                    op as *mut (),
                    unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
                    ip as *const (),
                    cBlockSize,
                ); // Use oend instead of oBlockEnd because this function is safe to overlap. It uses memmove.
            }
            bt_rle => {
                decodedSize = unsafe {
                    ZSTD_setRleBlock(
                        op as *mut (),
                        (oBlockEnd.offset_from(op as *mut u8) as i64) as u64,
                        *ip,
                        blockProperties.origSize as u64,
                    )
                };
            }
            _ => {
                RETURN_ERROR__3!(c"invalid block type".as_ptr() as *mut u8);
            }
        }
        FORWARD_IF_ERROR!(
            decodedSize,
            c"Block decompression failure".as_ptr() as *mut u8
        );
        DEBUGLOG!();
        if (unsafe { (*dctx).validateChecksum }) != 0 {
            unsafe {
                xxh64_update(
                    core::ptr::addr_of_mut!((*dctx).xxhState),
                    op as *const (),
                    decodedSize,
                )
            };
        }
        if decodedSize != 0 {
            // support dst = NULL,0
            op = op.wrapping_offset(decodedSize as isize);
        }
        0i32;
        ip = ip.wrapping_offset(cBlockSize as isize);
        remainingSrcSize = remainingSrcSize.wrapping_sub(cBlockSize);
        if blockProperties.lastBlock != 0 {
            break;
        }
    }
    if (unsafe { (*dctx).fParams.frameContentSize }) != ZSTD_CONTENTSIZE_UNKNOWN!() {
        unsafe {
            RETURN_ERROR_IF!(
                ((op.offset_from(ostart as *mut u8) as i64) as u64)
                    != (*dctx).fParams.frameContentSize,
                c"".as_ptr() as *mut u8
            );
        }
    }
    if (unsafe { (*dctx).fParams.checksumFlag }) != 0 {
        // Frame content checksum verification
        RETURN_ERROR_IF__9!(remainingSrcSize < 4, c"".as_ptr() as *mut u8);
        if (unsafe { (*dctx).forceIgnoreChecksum }) == 0 {
            let checkCalc: u32 = unsafe {
                xxh64_digest(
                    core::ptr::addr_of_mut!((*dctx).xxhState) as *const xxh64_state,
                ) as u32
            };
            let mut checkRead: u32 = 0;
            checkRead = MEM_readLE32(ip as *const ());
            RETURN_ERROR_IF__9!(checkRead != checkCalc, c"".as_ptr() as *mut u8);
        }
        ip = ip.wrapping_offset(4 as isize);
        remainingSrcSize = remainingSrcSize.wrapping_sub(4);
    }
    unsafe {
        ZSTD_DCtx_trace_end(
            dctx as *const ZSTD_DCtx_s,
            (op.offset_from(ostart as *mut u8) as i64) as u64,
            (ip.offset_from(istart as *const u8) as i64) as u64,
            0i32,
        )
    }; // streaming
    // Allow caller to get size read
    DEBUGLOG!();
    *srcPtr = ip as *const ();
    *srcSizePtr = remainingSrcSize;
    unsafe { (op.offset_from(ostart as *mut u8) as i64) as u64 }
}

fn ZSTD_decompressMultiFrame(
    dctx: *mut ZSTD_DCtx_s,
    mut dst: *mut (),
    mut dstCapacity: u64,
    mut src: *const (),
    mut srcSize: u64,
    mut dict: *const (),
    mut dictSize: u64,
    ddict: *const ZSTD_DDict_s,
) -> u64 {
    let dststart: *mut () = dst;
    let mut moreThan1Frame: i32 = 0;
    DEBUGLOG!();
    0i32; // either dict or ddict set, not both
    if !::slate_support::opaque_is_null(ddict) {
        dict = unsafe { ZSTD_DDict_dictContent(ddict) };
        dictSize = unsafe { ZSTD_DDict_dictSize(ddict) };
    }
    while srcSize >= ZSTD_startingInputLength(unsafe { (*dctx).format }) {
        if (unsafe { (*dctx).format }) == ZSTD_f_zstd1 && srcSize >= 4 {
            let magicNumber: u32 = MEM_readLE32(src);
            DEBUGLOG!();
            if magicNumber & ZSTD_MAGIC_SKIPPABLE_MASK
                == (ZSTD_MAGIC_SKIPPABLE_START as u32) {
                // skippable frame detected : skip it
                let skippableSize: u64 = readSkippableFrameSize(src, srcSize);
                FORWARD_IF_ERROR!(
                    skippableSize,
                    c"invalid skippable frame".as_ptr() as *mut u8
                );
                0i32;
                src = (src as *const u8).wrapping_offset(skippableSize as isize)
                    as *const ();
                srcSize = srcSize.wrapping_sub(skippableSize);
                continue; // check next frame
            }
        }
        if !::slate_support::opaque_is_null(ddict) {
            // we were called from ZSTD_decompress_usingDDict
            FORWARD_IF_ERROR!(
                ZSTD_decompressBegin_usingDDict(dctx, ddict),
                c"".as_ptr() as *mut u8
            );
        } else {
            // this will initialize correctly with no dict if dict == NULL, so
            // use this in all cases but ddict
            FORWARD_IF_ERROR!(
                ZSTD_decompressBegin_usingDict(dctx, dict, dictSize),
                c"".as_ptr() as *mut u8
            );
        }
        unsafe { ZSTD_checkContinuity(dctx, dst as *const (), dstCapacity) };
        let res: u64 = ZSTD_decompressFrame(
            dctx,
            dst,
            dstCapacity,
            &mut src,
            &mut srcSize,
        );
        RETURN_ERROR_IF__3!(
            (unsafe { ZSTD_getErrorCode(res) }) == ZSTD_error_prefix_unknown
                && moreThan1Frame == 1,
            c"At least one frame successfully completed, but following bytes are garbage: it's more likely to be a srcSize error, specifying more input bytes than size of frame(s). Note: one could be unlucky, it might be a corruption error instead, happening right at the place where we expect zstd magic bytes. But this is _much_ less likely than a srcSize field error."
                .as_ptr() as *mut u8
        );
        if ERR_isError(res) != 0 {
            return res;
        }
        0i32;
        if res != 0 {
            dst = (dst as *mut u8).wrapping_offset(res as isize) as *mut ();
        }
        dstCapacity = dstCapacity.wrapping_sub(res);
        moreThan1Frame = 1;
    } // while (srcSize >= ZSTD_frameHeaderSize_prefix)
    RETURN_ERROR_IF__3!(
        srcSize != 0,
        c"input not entirely consumed".as_ptr() as *mut u8
    );
    unsafe {
        ((dst as *mut u8).offset_from((dststart as *mut u8) as *mut u8) as i64) as u64
    }
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompress_usingDict(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    dstCapacity: u64,
    src: *const (),
    srcSize: u64,
    dict: *const (),
    dictSize: u64,
) -> u64 {
    ZSTD_decompressMultiFrame(
        dctx,
        dst,
        dstCapacity,
        src,
        srcSize,
        dict,
        dictSize,
        core::ptr::null::<ZSTD_DDict_s>(),
    )
}

fn ZSTD_getDDict(dctx: *mut ZSTD_DCtx_s) -> *const ZSTD_DDict_s {
    match unsafe { (*dctx).dictUses } {
        ZSTD_dont_use => {
            ZSTD_clearDict(dctx);
            return core::ptr::null::<ZSTD_DDict_s>();
        }
        ZSTD_use_indefinitely => {
            return unsafe { (*dctx).ddict };
        }
        ZSTD_use_once => {
            unsafe {
                (*dctx).dictUses = ZSTD_dont_use;
            }
            return unsafe { (*dctx).ddict };
        }
        _ => {
            0i32; // Impossible
            ZSTD_clearDict(dctx);
            return core::ptr::null::<ZSTD_DDict_s>();
        }
    }
    unsafe { core::mem::zeroed() }
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressDCtx(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    dstCapacity: u64,
    src: *const (),
    srcSize: u64,
) -> u64 {
    ZSTD_decompress_usingDDict(dctx, dst, dstCapacity, src, srcSize, ZSTD_getDDict(dctx))
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompress(
    dst: *mut (),
    dstCapacity: u64,
    src: *const (),
    srcSize: u64,
) -> u64 {
    let mut regenSize: u64 = 0;
    let dctx: *mut ZSTD_DCtx_s = ZSTD_createDCtx_internal(ZSTD_defaultCMem.0);
    RETURN_ERROR_IF__5!(
        ::slate_support::opaque_is_null(dctx),
        c"NULL pointer!".as_ptr() as *mut u8
    );
    regenSize = ZSTD_decompressDCtx(dctx, dst, dstCapacity, src, srcSize);
    ZSTD_freeDCtx(dctx);
    regenSize
}

/// Advanced Streaming Decompression API
/// Bufferless and synchronous
#[unsafe(no_mangle)]
extern "C" fn ZSTD_nextSrcSizeToDecompress(dctx: *mut ZSTD_DCtx_s) -> u64 {
    unsafe { (*dctx).expected }
}

/// Similar to ZSTD_nextSrcSizeToDecompress(), but when a block input can be streamed, we
/// allow taking a partial block as the input. Currently only raw uncompressed blocks can
/// be streamed.
///
/// For blocks that can be streamed, this allows us to reduce the latency until we produce
/// output, and avoid copying the input.
///
/// @param inputSize - The total amount of input that the caller currently has.
fn ZSTD_nextSrcSizeToDecompressWithInputSize(
    dctx: *mut ZSTD_DCtx_s,
    inputSize: u64,
) -> u64 {
    if !((unsafe { (*dctx).stage }) == ZSTDds_decompressBlock
        || (unsafe { (*dctx).stage }) == ZSTDds_decompressLastBlock) {
        return unsafe { (*dctx).expected };
    }
    if (unsafe { (*dctx).bType }) != bt_raw {
        return unsafe { (*dctx).expected };
    }
    unsafe { BOUNDED__2!(1i32, inputSize, (*dctx).expected) }
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_nextInputType(dctx: *mut ZSTD_DCtx_s) -> u32 {
    match unsafe { (*dctx).stage } {
        ZSTDds_getFrameHeaderSize | ZSTDds_decodeFrameHeader => {
            return ZSTDnit_frameHeader;
        }
        ZSTDds_decodeBlockHeader => {
            return ZSTDnit_blockHeader;
        }
        ZSTDds_decompressBlock => {
            return ZSTDnit_block;
        }
        ZSTDds_decompressLastBlock => {
            return ZSTDnit_lastBlock;
        }
        ZSTDds_checkChecksum => {
            return ZSTDnit_checksum;
        }
        ZSTDds_decodeSkippableHeader | ZSTDds_skipFrame => {
            return ZSTDnit_skippableFrame;
        }
        _ => {
            0i32; // should not happen
            return ZSTDnit_frameHeader;
        }
    }
    unsafe { core::mem::zeroed() }
}

fn ZSTD_isSkipFrame(dctx: *mut ZSTD_DCtx_s) -> i32 {
    ((unsafe { (*dctx).stage }) == ZSTDds_skipFrame) as i32
}

/// ZSTD_decompressContinue() :
/// srcSize : must be the exact nb of bytes expected (see ZSTD_nextSrcSizeToDecompress())
/// @return : nb of bytes generated into `dst` (necessarily <= `dstCapacity)
///           or an error code, which can be tested using ZSTD_isError()
#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressContinue(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    dstCapacity: u64,
    src: *const (),
    srcSize: u64,
) -> u64 {
    DEBUGLOG!();
    // Sanity check
    RETURN_ERROR_IF__3!(
        srcSize != ZSTD_nextSrcSizeToDecompressWithInputSize(dctx, srcSize),
        c"not allowed".as_ptr() as *mut u8
    );
    unsafe { ZSTD_checkContinuity(dctx, dst as *const (), dstCapacity) };
    unsafe {
        (*dctx).processedCSize = (*dctx).processedCSize.wrapping_add(srcSize);
    }
    match unsafe { (*dctx).stage } {
        ZSTDds_getFrameHeaderSize => {
            0i32;
            if (unsafe { (*dctx).format }) == ZSTD_f_zstd1 {
                // allows header
                0i32; // to read skippable magic number
                if MEM_readLE32(src) & ZSTD_MAGIC_SKIPPABLE_MASK
                    == (ZSTD_MAGIC_SKIPPABLE_START as u32) {
                    // skippable frame
                    unsafe {
                        ZSTD_memcpy__2!((*dctx).headerBuffer.as_mut_ptr(), src, srcSize);
                        (*dctx).expected = (ZSTD_SKIPPABLEHEADERSIZE as u64)
                            .wrapping_sub(srcSize);
                    } // remaining to load to get full skippable frame header
                    unsafe {
                        (*dctx).stage = ZSTDds_decodeSkippableHeader;
                    }
                    return 0;
                }
            }
            unsafe {
                (*dctx).headerSize = ZSTD_frameHeaderSize_internal(
                    src,
                    srcSize,
                    (*dctx).format,
                );
            }
            if ERR_isError(unsafe { (*dctx).headerSize }) != 0 {
                return unsafe { (*dctx).headerSize };
            }
            unsafe {
                ZSTD_memcpy__2!((*dctx).headerBuffer.as_mut_ptr(), src, srcSize);
                (*dctx).expected = (*dctx).headerSize.wrapping_sub(srcSize);
                (*dctx).stage = ZSTDds_decodeFrameHeader;
            }
            return 0;
        }
        ZSTDds_decodeFrameHeader => {
            0i32;
            unsafe {
                ZSTD_memcpy__2!(
                    (*dctx).headerBuffer
                        .as_mut_ptr()
                        .wrapping_offset(
                            (*dctx).headerSize.wrapping_sub(srcSize) as isize,
                        ),
                    src,
                    srcSize
                );
                FORWARD_IF_ERROR!(
                    ZSTD_decodeFrameHeader(
                        dctx,
                        (*dctx).headerBuffer.as_mut_ptr() as *const (),
                        (*dctx).headerSize,
                    ),
                    c"".as_ptr() as *mut u8
                );
                (*dctx).expected = ZSTD_blockHeaderSize;
                (*dctx).stage = ZSTDds_decodeBlockHeader;
            }
            return 0;
        }
        ZSTDds_decodeBlockHeader => {
            let mut bp: __SlateRecord_zstd_internal_h_291 = __SlateRecord_zstd_internal_h_291::ZERO;
            {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(bp) as *mut _)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize)
                };
            }
            let cBlockSize: u64 = unsafe {
                ZSTD_getcBlockSize(
                    src,
                    ZSTD_blockHeaderSize,
                    core::ptr::addr_of_mut!(bp),
                )
            };
            if ERR_isError(cBlockSize) != 0 {
                return cBlockSize;
            }
            RETURN_ERROR_IF!(
                cBlockSize > unsafe { (*dctx).fParams.blockSizeMax as u64 },
                c"Block Size Exceeds Maximum".as_ptr() as *mut u8
            );
            unsafe {
                (*dctx).expected = cBlockSize;
                (*dctx).bType = bp.blockType;
                (*dctx).rleSize = bp.origSize as u64;
            }
            if cBlockSize != 0 {
                unsafe {
                    (*dctx).stage = (if bp.lastBlock != 0 {
                        ZSTDds_decompressLastBlock as i32
                    } else {
                        ZSTDds_decompressBlock as i32
                    }) as u32;
                }
                return 0;
            }
            // empty block
            if bp.lastBlock != 0 {
                if (unsafe { (*dctx).fParams.checksumFlag }) != 0 {
                    unsafe {
                        (*dctx).expected = 4;
                        (*dctx).stage = ZSTDds_checkChecksum;
                    }
                } else {
                    unsafe {
                        (*dctx).expected = 0;
                    } // end of frame
                    unsafe {
                        (*dctx).stage = ZSTDds_getFrameHeaderSize;
                    }
                }
            } else {
                unsafe {
                    (*dctx).expected = ZSTD_blockHeaderSize;
                } // jump to next header
                unsafe {
                    (*dctx).stage = ZSTDds_decodeBlockHeader;
                }
            }
            return 0;
        }
        ZSTDds_decompressLastBlock | ZSTDds_decompressBlock => {
            DEBUGLOG!();
            let mut rSize: u64 = 0;
            match unsafe { (*dctx).bType } {
                bt_compressed => {
                    DEBUGLOG!();
                    0i32;
                    rSize = unsafe {
                        ZSTD_decompressBlock_internal(
                            dctx,
                            dst,
                            dstCapacity,
                            src,
                            srcSize,
                            is_streaming,
                        )
                    };
                    unsafe {
                        (*dctx).expected = 0;
                    } // Streaming not supported
                }
                bt_raw => {
                    0i32;
                    rSize = ZSTD_copyRawBlock(dst, dstCapacity, src, srcSize);
                    FORWARD_IF_ERROR!(
                        rSize,
                        c"ZSTD_copyRawBlock failed".as_ptr() as *mut u8
                    );
                    0i32;
                    unsafe {
                        (*dctx).expected = (*dctx).expected.wrapping_sub(rSize);
                    }
                }
                bt_rle => {
                    rSize = unsafe {
                        ZSTD_setRleBlock(
                            dst,
                            dstCapacity,
                            *(src as *const u8),
                            (*dctx).rleSize,
                        )
                    };
                    unsafe {
                        (*dctx).expected = 0;
                    } // Streaming not supported
                }
                _ => {
                    RETURN_ERROR__3!(
                        c"invalid block type".as_ptr() as *mut u8
                    ); // should never happen
                }
            }
            FORWARD_IF_ERROR!(rSize, c"".as_ptr() as *mut u8);
            RETURN_ERROR_IF!(
                rSize > unsafe { (*dctx).fParams.blockSizeMax as u64 },
                c"Decompressed Block Size Exceeds Maximum".as_ptr() as *mut u8
            );
            DEBUGLOG!();
            unsafe {
                (*dctx).decodedSize = (*dctx).decodedSize.wrapping_add(rSize);
            }
            if (unsafe { (*dctx).validateChecksum }) != 0 {
                unsafe {
                    xxh64_update(
                        core::ptr::addr_of_mut!((*dctx).xxhState),
                        dst as *const (),
                        rSize,
                    )
                };
            }
            unsafe {
                (*dctx).previousDstEnd = (dst as *mut u8).wrapping_offset(rSize as isize)
                    as *const ();
            }
            // Stay on the same stage until we are finished streaming the block.
            if (unsafe { (*dctx).expected }) > 0 {
                return rSize;
            }
            if (unsafe { (*dctx).stage }) == ZSTDds_decompressLastBlock {
                // end of frame
                DEBUGLOG!();
                RETURN_ERROR_IF!(
                    (unsafe { (*dctx).fParams.frameContentSize })
                        != ZSTD_CONTENTSIZE_UNKNOWN!()
                        && unsafe {
                            (*dctx).decodedSize != (*dctx).fParams.frameContentSize
                        },
                    c"".as_ptr() as *mut u8
                );
                if (unsafe { (*dctx).fParams.checksumFlag }) != 0 {
                    // another round for frame checksum
                    unsafe {
                        (*dctx).expected = 4;
                        (*dctx).stage = ZSTDds_checkChecksum;
                    }
                } else {
                    unsafe {
                        ZSTD_DCtx_trace_end(
                            dctx as *const ZSTD_DCtx_s,
                            (*dctx).decodedSize,
                            (*dctx).processedCSize,
                            1i32,
                        )
                    }; // streaming
                    unsafe {
                        (*dctx).expected = 0;
                    } // ends here
                    unsafe {
                        (*dctx).stage = ZSTDds_getFrameHeaderSize;
                    }
                }
            } else {
                unsafe {
                    (*dctx).stage = ZSTDds_decodeBlockHeader;
                    (*dctx).expected = ZSTD_blockHeaderSize;
                }
            }
            return rSize;
        }
        ZSTDds_checkChecksum => {
            0i32; // guaranteed by dctx->expected
            if (unsafe { (*dctx).validateChecksum }) != 0 {
                let h32: u32 = unsafe {
                    xxh64_digest(
                        core::ptr::addr_of_mut!((*dctx).xxhState) as *const xxh64_state,
                    ) as u32
                };
                let check32: u32 = MEM_readLE32(src);
                DEBUGLOG!();
                RETURN_ERROR_IF__9!(check32 != h32, c"".as_ptr() as *mut u8);
            }
            unsafe {
                ZSTD_DCtx_trace_end(
                    dctx as *const ZSTD_DCtx_s,
                    (*dctx).decodedSize,
                    (*dctx).processedCSize,
                    1i32,
                )
            }; // streaming
            unsafe {
                (*dctx).expected = 0;
                (*dctx).stage = ZSTDds_getFrameHeaderSize;
            }
            return 0;
        }
        ZSTDds_decodeSkippableHeader => {
            0i32;
            0i32;
            0i32;
            unsafe {
                ZSTD_memcpy__2!(
                    (*dctx).headerBuffer
                        .as_mut_ptr()
                        .wrapping_offset(
                            (ZSTD_SKIPPABLEHEADERSIZE as u64).wrapping_sub(srcSize)
                                as isize,
                        ),
                    src,
                    srcSize
                );
            } // complete skippable header
            unsafe {
                (*dctx).expected = MEM_readLE32(
                    (*dctx).headerBuffer
                        .as_mut_ptr()
                        .wrapping_offset(ZSTD_FRAMEIDSIZE as isize) as *const (),
                ) as u64;
            } // note : dctx->expected can grow seriously large, beyond local buffer size
            unsafe {
                (*dctx).stage = ZSTDds_skipFrame;
            }
            return 0;
        }
        ZSTDds_skipFrame => {
            unsafe {
                (*dctx).expected = 0;
                (*dctx).stage = ZSTDds_getFrameHeaderSize;
            }
            return 0;
        }
        _ => {
            0i32; // impossible
            RETURN_ERROR!(
                c"impossible to reach".as_ptr() as *mut u8
            ); // some compilers require default to do something
        }
    }
    unsafe { core::mem::zeroed() }
}

fn ZSTD_refDictContent(dctx: *mut ZSTD_DCtx_s, dict: *const (), dictSize: u64) -> u64 {
    unsafe {
        (*dctx).dictEnd = (*dctx).previousDstEnd;
        (*dctx).virtualStart = (dict as *const u8)
            .wrapping_offset(
                -((((*dctx).previousDstEnd as *const u8)
                    .offset_from(((*dctx).prefixStart as *const u8) as *const u8) as i64)
                    as isize),
            ) as *const ();
        (*dctx).prefixStart = dict;
        (*dctx).previousDstEnd = (dict as *const u8).wrapping_offset(dictSize as isize)
            as *const ();
    }
    0
}

/// ZSTD_loadDEntropy() :
///  dict : must point at beginning of a valid zstd dictionary.
/// @return : size of entropy tables read
#[unsafe(no_mangle)]
extern "C" fn ZSTD_loadDEntropy(
    entropy: *mut __SlateRecord_zstd_decompress_internal_h_81,
    dict: *const (),
    dictSize: u64,
) -> u64 {
    let mut dictPtr: *const u8 = dict as *const u8;
    let dictEnd: *const u8 = dictPtr.wrapping_offset(dictSize as isize);
    RETURN_ERROR_IF__4!(dictSize <= 8, c"dict is too small".as_ptr() as *mut u8);
    0i32; // dict must be valid
    dictPtr = dictPtr.wrapping_offset(8 as isize); // skip header = magic + dictID
    ZSTD_STATIC_ASSERT!();
    ZSTD_STATIC_ASSERT!();
    ZSTD_STATIC_ASSERT!();
    let workspace: *mut () = unsafe {
        core::ptr::addr_of_mut!((*entropy).LLTable) as *mut ()
    }; // use fse tables as temporary workspace; implies fse tables are grouped together
    let workspaceSize: u64 = (core::mem::size_of::<[__SlateRecord_zstd_decompress_internal_h_68; 513]>()
            as u64)
        .wrapping_add(
            core::mem::size_of::<[__SlateRecord_zstd_decompress_internal_h_68; 257]>()
                as u64,
        )
        .wrapping_add(
            core::mem::size_of::<[__SlateRecord_zstd_decompress_internal_h_68; 513]>()
                as u64,
        );
    let hSize: u64 = unsafe {
        HUF_readDTableX2_wksp(
            (*entropy).hufTable.as_mut_ptr(),
            dictPtr as *const (),
            (dictEnd.offset_from(dictPtr as *const u8) as i64) as u64,
            workspace,
            workspaceSize,
            0i32,
        )
    }; // flags
    RETURN_ERROR_IF__4!(ERR_isError(hSize) != 0, c"".as_ptr() as *mut u8);
    dictPtr = dictPtr.wrapping_offset(hSize as isize);
    let mut offcodeNCount: __SlateAlign16<[i16; 32]> = __SlateAlign16([0i16; 32]);
    let mut offcodeMaxValue: u32 = MaxOff as u32;
    let mut offcodeLog: u32 = 0;
    let offcodeHeaderSize: u64 = unsafe {
        FSE_readNCount(
            offcodeNCount.0.as_mut_ptr(),
            core::ptr::addr_of_mut!(offcodeMaxValue),
            core::ptr::addr_of_mut!(offcodeLog),
            dictPtr as *const (),
            (dictEnd.offset_from(dictPtr as *const u8) as i64) as u64,
        )
    };
    RETURN_ERROR_IF__4!(ERR_isError(offcodeHeaderSize) != 0, c"".as_ptr() as *mut u8);
    RETURN_ERROR_IF__4!(offcodeMaxValue > (MaxOff as u32), c"".as_ptr() as *mut u8);
    RETURN_ERROR_IF__4!(offcodeLog > (OffFSELog as u32), c"".as_ptr() as *mut u8);
    unsafe {
        ZSTD_buildFSETable(
            (*entropy).OFTable.as_mut_ptr(),
            offcodeNCount.0.as_mut_ptr() as *const i16,
            offcodeMaxValue,
            core::ptr::addr_of!(OF_base.0) as *const u32,
            core::ptr::addr_of!(OF_bits.0) as *const u8,
            offcodeLog,
            (*entropy).workspace.as_mut_ptr() as *mut (),
            core::mem::size_of::<[u32; 157]>() as u64,
            0i32,
        )
    }; // bmi2
    dictPtr = dictPtr.wrapping_offset(offcodeHeaderSize as isize);
    let mut matchlengthNCount: __SlateAlign16<[i16; 53]> = __SlateAlign16([0i16; 53]);
    let mut matchlengthMaxValue: u32 = MaxML as u32;
    let mut matchlengthLog: u32 = 0;
    let matchlengthHeaderSize: u64 = unsafe {
        FSE_readNCount(
            matchlengthNCount.0.as_mut_ptr(),
            core::ptr::addr_of_mut!(matchlengthMaxValue),
            core::ptr::addr_of_mut!(matchlengthLog),
            dictPtr as *const (),
            (dictEnd.offset_from(dictPtr as *const u8) as i64) as u64,
        )
    };
    RETURN_ERROR_IF__4!(
        ERR_isError(matchlengthHeaderSize) != 0,
        c"".as_ptr() as *mut u8
    );
    RETURN_ERROR_IF__4!(matchlengthMaxValue > (MaxML as u32), c"".as_ptr() as *mut u8);
    RETURN_ERROR_IF__4!(matchlengthLog > (MLFSELog as u32), c"".as_ptr() as *mut u8);
    unsafe {
        ZSTD_buildFSETable(
            (*entropy).MLTable.as_mut_ptr(),
            matchlengthNCount.0.as_mut_ptr() as *const i16,
            matchlengthMaxValue,
            core::ptr::addr_of!(ML_base.0) as *const u32,
            core::ptr::addr_of!(ML_bits.0) as *const u8,
            matchlengthLog,
            (*entropy).workspace.as_mut_ptr() as *mut (),
            core::mem::size_of::<[u32; 157]>() as u64,
            0i32,
        )
    }; // bmi2
    dictPtr = dictPtr.wrapping_offset(matchlengthHeaderSize as isize);
    let mut litlengthNCount: __SlateAlign16<[i16; 36]> = __SlateAlign16([0i16; 36]);
    let mut litlengthMaxValue: u32 = MaxLL as u32;
    let mut litlengthLog: u32 = 0;
    let litlengthHeaderSize: u64 = unsafe {
        FSE_readNCount(
            litlengthNCount.0.as_mut_ptr(),
            core::ptr::addr_of_mut!(litlengthMaxValue),
            core::ptr::addr_of_mut!(litlengthLog),
            dictPtr as *const (),
            (dictEnd.offset_from(dictPtr as *const u8) as i64) as u64,
        )
    };
    RETURN_ERROR_IF__4!(ERR_isError(litlengthHeaderSize) != 0, c"".as_ptr() as *mut u8);
    RETURN_ERROR_IF__4!(litlengthMaxValue > (MaxLL as u32), c"".as_ptr() as *mut u8);
    RETURN_ERROR_IF__4!(litlengthLog > (LLFSELog as u32), c"".as_ptr() as *mut u8);
    unsafe {
        ZSTD_buildFSETable(
            (*entropy).LLTable.as_mut_ptr(),
            litlengthNCount.0.as_mut_ptr() as *const i16,
            litlengthMaxValue,
            core::ptr::addr_of!(LL_base.0) as *const u32,
            core::ptr::addr_of!(LL_bits.0) as *const u8,
            litlengthLog,
            (*entropy).workspace.as_mut_ptr() as *mut (),
            core::mem::size_of::<[u32; 157]>() as u64,
            0i32,
        )
    }; // bmi2
    dictPtr = dictPtr.wrapping_offset(litlengthHeaderSize as isize);
    RETURN_ERROR_IF__4!(
        dictPtr.wrapping_offset(12 as isize) > dictEnd,
        c"".as_ptr() as *mut u8
    );
    let dictContentSize: u64 = unsafe {
        (dictEnd.offset_from(dictPtr.wrapping_offset(12 as isize) as *const u8) as i64)
            as u64
    };
    for i in 0i32..3i32 {
        let rep: u32 = MEM_readLE32(dictPtr as *const ());
        dictPtr = dictPtr.wrapping_offset(4 as isize);
        RETURN_ERROR_IF__4!(
            rep == 0 || (rep as u64) > dictContentSize,
            c"".as_ptr() as *mut u8
        );
        unsafe {
            *(*entropy).rep.as_mut_ptr().wrapping_offset(i as isize) = rep;
        }
    }
    unsafe { (dictPtr.offset_from((dict as *const u8) as *const u8) as i64) as u64 }
}

fn ZSTD_decompress_insertDictionary(
    dctx: *mut ZSTD_DCtx_s,
    mut dict: *const (),
    mut dictSize: u64,
) -> u64 {
    if dictSize < 8 {
        return ZSTD_refDictContent(dctx, dict, dictSize);
    }
    let magic: u32 = MEM_readLE32(dict);
    if magic != ZSTD_MAGIC_DICTIONARY {
        return ZSTD_refDictContent(dctx, dict, dictSize); // pure content mode
    }
    unsafe {
        (*dctx).dictID = MEM_readLE32(
            (dict as *const u8).wrapping_offset(ZSTD_FRAMEIDSIZE as isize) as *const (),
        );
    }
    // load entropy tables
    let eSize: u64 = ZSTD_loadDEntropy(
        unsafe { core::ptr::addr_of_mut!((*dctx).entropy) },
        dict,
        dictSize,
    );
    RETURN_ERROR_IF__4!(ERR_isError(eSize) != 0, c"".as_ptr() as *mut u8);
    dict = (dict as *const u8).wrapping_offset(eSize as isize) as *const ();
    dictSize = dictSize.wrapping_sub(eSize);
    unsafe {
        (*dctx).fseEntropy = 1;
        (*dctx).litEntropy = 1;
    }
    // reference dictionary content
    ZSTD_refDictContent(dctx, dict, dictSize)
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressBegin(dctx: *mut ZSTD_DCtx_s) -> u64 {
    0i32;
    unsafe {
        (*dctx).expected = ZSTD_startingInputLength((*dctx).format);
    } // dctx->format must be properly set
    unsafe {
        (*dctx).stage = ZSTDds_getFrameHeaderSize;
        (*dctx).processedCSize = 0;
        (*dctx).decodedSize = 0;
        (*dctx).previousDstEnd = core::ptr::null::<()>();
        (*dctx).prefixStart = core::ptr::null::<()>();
        (*dctx).virtualStart = core::ptr::null::<()>();
        (*dctx).dictEnd = core::ptr::null::<()>();
        *(*dctx).entropy.hufTable.as_mut_ptr().wrapping_offset(0 as isize) = ZSTD_HUFFDTABLE_CAPACITY_LOG
            .wrapping_mul(0x1000001) as u32;
    } // cover both little and big endian
    unsafe {
        (*dctx).fseEntropy = 0;
        (*dctx).litEntropy = 0;
        (*dctx).dictID = 0;
        (*dctx).bType = bt_reserved;
        (*dctx).isFrameDecompression = 1;
    }
    ZSTD_STATIC_ASSERT!();
    unsafe {
        ZSTD_memcpy!(
            (*dctx).entropy.rep.as_mut_ptr(),
            core::ptr::addr_of!(repStartValue) as *const u32,
            core::mem::size_of::<[u32; 3]>() as u64
        );
    } // initial repcodes
    unsafe {
        (*dctx).LLTptr = (*dctx).entropy.LLTable.as_mut_ptr()
            as *const __SlateRecord_zstd_decompress_internal_h_68;
        (*dctx).MLTptr = (*dctx).entropy.MLTable.as_mut_ptr()
            as *const __SlateRecord_zstd_decompress_internal_h_68;
        (*dctx).OFTptr = (*dctx).entropy.OFTable.as_mut_ptr()
            as *const __SlateRecord_zstd_decompress_internal_h_68;
        (*dctx).HUFptr = (*dctx).entropy.hufTable.as_mut_ptr() as *const u32;
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressBegin_usingDict(
    dctx: *mut ZSTD_DCtx_s,
    dict: *const (),
    dictSize: u64,
) -> u64 {
    FORWARD_IF_ERROR!(ZSTD_decompressBegin(dctx), c"".as_ptr() as *mut u8);
    if !::slate_support::opaque_is_null(dict) && dictSize != 0 {
        RETURN_ERROR_IF__4!(
            ERR_isError(ZSTD_decompress_insertDictionary(dctx, dict, dictSize)) != 0,
            c"".as_ptr() as *mut u8
        );
    }
    0
}

// ======   ZSTD_DDict   ======
#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressBegin_usingDDict(
    dctx: *mut ZSTD_DCtx_s,
    ddict: *const ZSTD_DDict_s,
) -> u64 {
    DEBUGLOG!();
    0i32;
    if !::slate_support::opaque_is_null(ddict) {
        let dictStart: *const u8 = unsafe { ZSTD_DDict_dictContent(ddict) as *const u8 };
        let dictSize: u64 = unsafe { ZSTD_DDict_dictSize(ddict) };
        let dictEnd: *const () = dictStart.wrapping_offset(dictSize as isize)
            as *const ();
        unsafe {
            (*dctx).ddictIsCold = ((*dctx).dictEnd != dictEnd) as i32;
        }
        DEBUGLOG!();
    }
    FORWARD_IF_ERROR!(ZSTD_decompressBegin(dctx), c"".as_ptr() as *mut u8);
    if !::slate_support::opaque_is_null(ddict) {
        // NULL ddict is equivalent to no dictionary
        unsafe { ZSTD_copyDDictParameters(dctx, ddict) };
    }
    0
}

/// ZSTD_getDictID_fromDict() :
/// Provides the dictID stored within dictionary.
/// if @return == 0, the dictionary is not conformant with Zstandard specification.
/// It can still be loaded, but as a content-only dictionary.
#[unsafe(no_mangle)]
extern "C" fn ZSTD_getDictID_fromDict(dict: *const (), dictSize: u64) -> u32 {
    if dictSize < 8 {
        return 0;
    }
    if MEM_readLE32(dict) != ZSTD_MAGIC_DICTIONARY {
        return 0;
    }
    MEM_readLE32(
        (dict as *const u8).wrapping_offset(ZSTD_FRAMEIDSIZE as isize) as *const (),
    )
}

/// ZSTD_getDictID_fromFrame() :
/// Provides the dictID required to decompress frame stored within `src`.
/// If @return == 0, the dictID could not be decoded.
/// This could for one of the following reasons :
/// - The frame does not require a dictionary (most common case).
/// - The frame was built with dictID intentionally removed.
///   Needed dictionary is a hidden piece of information.
///   Note : this use case also happens when using a non-conformant dictionary.
/// - `srcSize` is too small, and as a result, frame header could not be decoded.
///   Note : possible if `srcSize < ZSTD_FRAMEHEADERSIZE_MAX`.
/// - This is not a Zstandard frame.
/// When identifying the exact failure cause, it's possible to use
/// ZSTD_getFrameHeader(), which will provide a more precise error code.
#[unsafe(no_mangle)]
extern "C" fn ZSTD_getDictID_fromFrame(src: *const (), srcSize: u64) -> u32 {
    let mut zfp: __SlateRecord_zstd_lib_h_1479 = __SlateRecord_zstd_lib_h_1479 {
        frameContentSize: 0,
        windowSize: 0,
        blockSizeMax: 0,
        frameType: ZSTD_frame,
        headerSize: 0,
        dictID: 0,
        checksumFlag: 0,
        _reserved1: 0,
        _reserved2: 0,
    };
    let hError: u64 = ZSTD_getFrameHeader(core::ptr::addr_of_mut!(zfp), src, srcSize);
    if ERR_isError(hError) != 0 {
        return 0;
    }
    zfp.dictID
}

/// ZSTD_decompress_usingDDict() :
/// Decompression using a pre-digested Dictionary
/// Use dictionary without significant overhead.
#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompress_usingDDict(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    dstCapacity: u64,
    src: *const (),
    srcSize: u64,
    ddict: *const ZSTD_DDict_s,
) -> u64 {
    // pass content and size in case legacy frames are encountered
    ZSTD_decompressMultiFrame(
        dctx,
        dst,
        dstCapacity,
        src,
        srcSize,
        core::ptr::null::<()>(),
        0u64,
        ddict,
    )
}

// Streaming decompression
#[unsafe(no_mangle)]
extern "C" fn ZSTD_createDStream() -> *mut ZSTD_DCtx_s {
    DEBUGLOG!();
    ZSTD_createDCtx_internal(ZSTD_defaultCMem.0)
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_initStaticDStream(
    workspace: *mut (),
    workspaceSize: u64,
) -> *mut ZSTD_DCtx_s {
    ZSTD_initStaticDCtx(workspace, workspaceSize)
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_createDStream_advanced(
    customMem: __SlateRecord_zstd_lib_h_1837,
) -> *mut ZSTD_DCtx_s {
    ZSTD_createDCtx_internal(customMem)
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_freeDStream(zds: *mut ZSTD_DCtx_s) -> u64 {
    ZSTD_freeDCtx(zds)
}

// ***  Initialization  ***
#[unsafe(no_mangle)]
extern "C" fn ZSTD_DStreamInSize() -> u64 {
    (ZSTD_BLOCKSIZE_MAX as u64).wrapping_add(unsafe { ZSTD_blockHeaderSize })
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_DStreamOutSize() -> u64 {
    ZSTD_BLOCKSIZE_MAX as u64
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_DCtx_loadDictionary_advanced(
    dctx: *mut ZSTD_DCtx_s,
    dict: *const (),
    dictSize: u64,
    dictLoadMethod: u32,
    dictContentType: u32,
) -> u64 {
    RETURN_ERROR_IF__6!(
        (unsafe { (*dctx).streamStage }) != zdss_init,
        c"".as_ptr() as *mut u8
    );
    ZSTD_clearDict(dctx);
    if !::slate_support::opaque_is_null(dict) && dictSize != 0 {
        unsafe {
            (*dctx).ddictLocal = ZSTD_createDDict_advanced(
                dict,
                dictSize,
                dictLoadMethod,
                dictContentType,
                (*dctx).customMem,
            );
        }
        RETURN_ERROR_IF__5!(
            ::slate_support::opaque_is_null(unsafe { (*dctx).ddictLocal }),
            c"NULL pointer!".as_ptr() as *mut u8
        );
        unsafe {
            (*dctx).ddict = (*dctx).ddictLocal as *const ZSTD_DDict_s;
            (*dctx).dictUses = ZSTD_use_indefinitely;
        }
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_DCtx_loadDictionary_byReference(
    dctx: *mut ZSTD_DCtx_s,
    dict: *const (),
    dictSize: u64,
) -> u64 {
    ZSTD_DCtx_loadDictionary_advanced(
        dctx,
        dict,
        dictSize,
        ZSTD_dlm_byRef,
        ZSTD_dct_auto,
    )
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_DCtx_loadDictionary(
    dctx: *mut ZSTD_DCtx_s,
    dict: *const (),
    dictSize: u64,
) -> u64 {
    ZSTD_DCtx_loadDictionary_advanced(
        dctx,
        dict,
        dictSize,
        ZSTD_dlm_byCopy,
        ZSTD_dct_auto,
    )
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_DCtx_refPrefix_advanced(
    dctx: *mut ZSTD_DCtx_s,
    prefix: *const (),
    prefixSize: u64,
    dictContentType: u32,
) -> u64 {
    FORWARD_IF_ERROR!(
        ZSTD_DCtx_loadDictionary_advanced(
            dctx,
            prefix,
            prefixSize,
            ZSTD_dlm_byRef,
            dictContentType,
        ),
        c"".as_ptr() as *mut u8
    );
    unsafe {
        (*dctx).dictUses = ZSTD_use_once;
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_DCtx_refPrefix(
    dctx: *mut ZSTD_DCtx_s,
    prefix: *const (),
    prefixSize: u64,
) -> u64 {
    ZSTD_DCtx_refPrefix_advanced(dctx, prefix, prefixSize, ZSTD_dct_rawContent)
}

/// ZSTD_initDStream_usingDict() :
/// return : expected size, aka ZSTD_startingInputLength().
/// this function cannot fail
#[unsafe(no_mangle)]
extern "C" fn ZSTD_initDStream_usingDict(
    zds: *mut ZSTD_DCtx_s,
    dict: *const (),
    dictSize: u64,
) -> u64 {
    DEBUGLOG!();
    FORWARD_IF_ERROR!(
        ZSTD_DCtx_reset(zds, ZSTD_reset_session_only),
        c"".as_ptr() as *mut u8
    );
    FORWARD_IF_ERROR!(
        ZSTD_DCtx_loadDictionary(zds, dict, dictSize),
        c"".as_ptr() as *mut u8
    );
    ZSTD_startingInputLength(unsafe { (*zds).format })
}

/// note : this variant can't fail
#[unsafe(no_mangle)]
extern "C" fn ZSTD_initDStream(zds: *mut ZSTD_DCtx_s) -> u64 {
    DEBUGLOG!();
    FORWARD_IF_ERROR!(
        ZSTD_DCtx_reset(zds, ZSTD_reset_session_only),
        c"".as_ptr() as *mut u8
    );
    FORWARD_IF_ERROR!(
        ZSTD_DCtx_refDDict(zds, core::ptr::null::<ZSTD_DDict_s>()),
        c"".as_ptr() as *mut u8
    );
    ZSTD_startingInputLength(unsafe { (*zds).format })
}

/// ZSTD_initDStream_usingDDict() :
/// ddict will just be referenced, and must outlive decompression session
/// this function cannot fail
#[unsafe(no_mangle)]
extern "C" fn ZSTD_initDStream_usingDDict(
    dctx: *mut ZSTD_DCtx_s,
    ddict: *const ZSTD_DDict_s,
) -> u64 {
    DEBUGLOG!();
    FORWARD_IF_ERROR!(
        ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only),
        c"".as_ptr() as *mut u8
    );
    FORWARD_IF_ERROR!(ZSTD_DCtx_refDDict(dctx, ddict), c"".as_ptr() as *mut u8);
    ZSTD_startingInputLength(unsafe { (*dctx).format })
}

/// ZSTD_resetDStream() :
/// return : expected size, aka ZSTD_startingInputLength().
/// this function cannot fail
#[unsafe(no_mangle)]
extern "C" fn ZSTD_resetDStream(dctx: *mut ZSTD_DCtx_s) -> u64 {
    DEBUGLOG!();
    FORWARD_IF_ERROR!(
        ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only),
        c"".as_ptr() as *mut u8
    );
    ZSTD_startingInputLength(unsafe { (*dctx).format })
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_DCtx_refDDict(
    dctx: *mut ZSTD_DCtx_s,
    ddict: *const ZSTD_DDict_s,
) -> u64 {
    RETURN_ERROR_IF__6!(
        (unsafe { (*dctx).streamStage }) != zdss_init,
        c"".as_ptr() as *mut u8
    );
    ZSTD_clearDict(dctx);
    if !::slate_support::opaque_is_null(ddict) {
        unsafe {
            (*dctx).ddict = ddict;
            (*dctx).dictUses = ZSTD_use_indefinitely;
        }
        if (unsafe { (*dctx).refMultipleDDicts }) == ZSTD_rmd_refMultipleDDicts {
            if ::slate_support::opaque_is_null(unsafe { (*dctx).ddictSet }) {
                unsafe {
                    (*dctx).ddictSet = ZSTD_createDDictHashSet((*dctx).customMem);
                }
                if ::slate_support::opaque_is_null(unsafe { (*dctx).ddictSet }) {
                    RETURN_ERROR__7!(
                        c"Failed to allocate memory for hash set!".as_ptr() as *mut u8
                    );
                }
            }
            0i32; // Impossible: ddictSet cannot have been allocated if static dctx
            unsafe {
                FORWARD_IF_ERROR!(
                    ZSTD_DDictHashSet_addDDict(
                        (*dctx).ddictSet,
                        ddict,
                        (*dctx).customMem,
                    ),
                    c"".as_ptr() as *mut u8
                );
            }
        }
    }
    0
}

/// ZSTD_DCtx_setMaxWindowSize() :
/// note : no direct equivalence in ZSTD_DCtx_setParameter,
/// since this version sets windowSize, and the other sets windowLog
#[unsafe(no_mangle)]
extern "C" fn ZSTD_DCtx_setMaxWindowSize(
    dctx: *mut ZSTD_DCtx_s,
    maxWindowSize: u64,
) -> u64 {
    let bounds: __SlateRecord_zstd_lib_h_523 = ZSTD_dParam_getBounds(
        ZSTD_d_windowLogMax,
    );
    let min: u64 = (1i32 as u64) << bounds.lowerBound;
    let max: u64 = (1i32 as u64) << bounds.upperBound;
    RETURN_ERROR_IF__6!(
        (unsafe { (*dctx).streamStage }) != zdss_init,
        c"".as_ptr() as *mut u8
    );
    RETURN_ERROR_IF__8!(maxWindowSize < min, c"".as_ptr() as *mut u8);
    RETURN_ERROR_IF__8!(maxWindowSize > max, c"".as_ptr() as *mut u8);
    unsafe {
        (*dctx).maxWindowSize = maxWindowSize;
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_DCtx_setFormat(dctx: *mut ZSTD_DCtx_s, format: u32) -> u64 {
    ZSTD_DCtx_setParameter(dctx, ZSTD_d_format!() as u32, format as i32)
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_dParam_getBounds(dParam: u32) -> __SlateRecord_zstd_lib_h_523 {
    let mut bounds: __SlateRecord_zstd_lib_h_523 = __SlateRecord_zstd_lib_h_523 {
        error: 0,
        lowerBound: 0,
        upperBound: 0,
    };
    match dParam {
        ZSTD_d_windowLogMax => {
            bounds.lowerBound = ZSTD_WINDOWLOG_ABSOLUTEMIN;
            bounds.upperBound = if (core::mem::size_of::<u64>() as u64) == 4 {
                30
            } else {
                31
            };
            return bounds;
        }
        ZSTD_d_experimentalParam1 => {
            bounds.lowerBound = ZSTD_f_zstd1 as i32;
            bounds.upperBound = ZSTD_f_zstd1_magicless as i32;
            ZSTD_STATIC_ASSERT!();
            return bounds;
        }
        ZSTD_d_experimentalParam2 => {
            bounds.lowerBound = ZSTD_bm_buffered as i32;
            bounds.upperBound = ZSTD_bm_stable as i32;
            return bounds;
        }
        ZSTD_d_experimentalParam3 => {
            bounds.lowerBound = ZSTD_d_validateChecksum as i32;
            bounds.upperBound = ZSTD_d_ignoreChecksum as i32;
            return bounds;
        }
        ZSTD_d_experimentalParam4 => {
            bounds.lowerBound = ZSTD_rmd_refSingleDDict as i32;
            bounds.upperBound = ZSTD_rmd_refMultipleDDicts as i32;
            return bounds;
        }
        ZSTD_d_experimentalParam5 => {
            bounds.lowerBound = 0;
            bounds.upperBound = 1;
            return bounds;
        }
        ZSTD_d_experimentalParam6 => {
            bounds.lowerBound = ZSTD_BLOCKSIZE_MAX_MIN;
            bounds.upperBound = ZSTD_BLOCKSIZE_MAX;
            return bounds;
        }
        _ => {}
    }
    bounds.error = ERROR__10!();
    return bounds;
}

/// ZSTD_dParam_withinBounds:
/// @return 1 if value is within dParam bounds,
/// 0 otherwise
fn ZSTD_dParam_withinBounds(dParam: u32, value: i32) -> i32 {
    let bounds: __SlateRecord_zstd_lib_h_523 = ZSTD_dParam_getBounds(dParam);
    if ERR_isError(bounds.error) != 0 {
        return 0;
    }
    if value < bounds.lowerBound {
        return 0;
    }
    if value > bounds.upperBound {
        return 0;
    }
    1
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_DCtx_getParameter(
    dctx: *mut ZSTD_DCtx_s,
    param: u32,
    value: *mut i32,
) -> u64 {
    match param {
        ZSTD_d_windowLogMax => {
            unsafe {
                *value = ZSTD_highbit32((*dctx).maxWindowSize as u32) as i32;
            }
            return 0;
        }
        ZSTD_d_experimentalParam1 => {
            unsafe {
                *value = (*dctx).format as i32;
            }
            return 0;
        }
        ZSTD_d_experimentalParam2 => {
            unsafe {
                *value = (*dctx).outBufferMode as i32;
            }
            return 0;
        }
        ZSTD_d_experimentalParam3 => {
            unsafe {
                *value = (*dctx).forceIgnoreChecksum as i32;
            }
            return 0;
        }
        ZSTD_d_experimentalParam4 => {
            unsafe {
                *value = (*dctx).refMultipleDDicts as i32;
            }
            return 0;
        }
        ZSTD_d_experimentalParam5 => {
            unsafe {
                *value = (*dctx).disableHufAsm;
            }
            return 0;
        }
        ZSTD_d_experimentalParam6 => {
            unsafe {
                *value = (*dctx).maxBlockSizeParam;
            }
            return 0;
        }
        _ => {}
    }
    RETURN_ERROR__2!(c"".as_ptr() as *mut u8);
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_DCtx_setParameter(
    dctx: *mut ZSTD_DCtx_s,
    dParam: u32,
    mut value: i32,
) -> u64 {
    RETURN_ERROR_IF__6!(
        (unsafe { (*dctx).streamStage }) != zdss_init,
        c"".as_ptr() as *mut u8
    );
    match dParam {
        ZSTD_d_windowLogMax => {
            if value == 0 {
                value = ZSTD_WINDOWLOG_LIMIT_DEFAULT;
            }
            CHECK_DBOUNDS!(ZSTD_d_windowLogMax as i32, value);
            unsafe {
                (*dctx).maxWindowSize = (1i32 as u64) << value;
            }
            return 0;
        }
        ZSTD_d_experimentalParam1 => {
            CHECK_DBOUNDS!(ZSTD_d_format!(), value);
            unsafe {
                (*dctx).format = (value as u32) as u32;
            }
            return 0;
        }
        ZSTD_d_experimentalParam2 => {
            CHECK_DBOUNDS!(ZSTD_d_stableOutBuffer!(), value);
            unsafe {
                (*dctx).outBufferMode = (value as u32) as u32;
            }
            return 0;
        }
        ZSTD_d_experimentalParam3 => {
            CHECK_DBOUNDS!(ZSTD_d_forceIgnoreChecksum!(), value);
            unsafe {
                (*dctx).forceIgnoreChecksum = (value as u32) as u32;
            }
            return 0;
        }
        ZSTD_d_experimentalParam4 => {
            CHECK_DBOUNDS!(ZSTD_d_refMultipleDDicts!(), value);
            if (unsafe { (*dctx).staticSize }) != 0 {
                RETURN_ERROR__2!(
                    c"Static dctx does not support multiple DDicts!".as_ptr() as *mut u8
                );
            }
            unsafe {
                (*dctx).refMultipleDDicts = (value as u32) as u32;
            }
            return 0;
        }
        ZSTD_d_experimentalParam5 => {
            CHECK_DBOUNDS!(ZSTD_d_disableHuffmanAssembly!(), value);
            unsafe {
                (*dctx).disableHufAsm = (value != 0) as i32;
            }
            return 0;
        }
        ZSTD_d_experimentalParam6 => {
            if value != 0 {
                CHECK_DBOUNDS!(ZSTD_d_maxBlockSize!(), value);
            }
            unsafe {
                (*dctx).maxBlockSizeParam = value;
            }
            return 0;
        }
        _ => {}
    }
    RETURN_ERROR__2!(c"".as_ptr() as *mut u8);
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_DCtx_reset(dctx: *mut ZSTD_DCtx_s, reset: u32) -> u64 {
    if reset == ZSTD_reset_session_only || reset == ZSTD_reset_session_and_parameters {
        unsafe {
            (*dctx).streamStage = zdss_init;
            (*dctx).noForwardProgress = 0;
            (*dctx).isFrameDecompression = 1;
        }
    }
    if reset == ZSTD_reset_parameters || reset == ZSTD_reset_session_and_parameters {
        RETURN_ERROR_IF__6!(
            (unsafe { (*dctx).streamStage }) != zdss_init,
            c"".as_ptr() as *mut u8
        );
        ZSTD_clearDict(dctx);
        ZSTD_DCtx_resetParameters(dctx);
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_sizeof_DStream(dctx: *const ZSTD_DCtx_s) -> u64 {
    ZSTD_sizeof_DCtx(dctx)
}

fn ZSTD_decodingBufferSize_internal(
    windowSize: u64,
    frameContentSize: u64,
    blockSizeMax: u64,
) -> u64 {
    let blockSize: u64 = MIN!(
        (if windowSize < ((1i32 << 17i32) as u64) {
            windowSize
        } else {
            (1i32 << 17i32) as u64
        }) as u64,
        blockSizeMax
    );
    // We need blockSize + WILDCOPY_OVERLENGTH worth of buffer so that if a block
    // ends at windowSize + WILDCOPY_OVERLENGTH + 1 bytes, we can start writing
    // the block at the beginning of the output buffer, and maintain a full window.
    //
    // We need another blockSize worth of buffer so that we can store split
    // literals at the end of the block without overwriting the extDict window.
    let neededRBSize: u64 = windowSize
        .wrapping_add(blockSize.wrapping_mul(2))
        .wrapping_add(WILDCOPY_OVERLENGTH.wrapping_mul(2) as u64);
    let neededSize: u64 = MIN!(frameContentSize, neededRBSize);
    let minRBSize: u64 = neededSize as u64;
    RETURN_ERROR_IF__7!((minRBSize as u64) != neededSize, c"".as_ptr() as *mut u8);
    minRBSize
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decodingBufferSize_min(
    windowSize: u64,
    frameContentSize: u64,
) -> u64 {
    ZSTD_decodingBufferSize_internal(
        windowSize,
        frameContentSize,
        ZSTD_BLOCKSIZE_MAX as u64,
    )
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_estimateDStreamSize(windowSize: u64) -> u64 {
    let blockSize: u64 = MIN__2!(windowSize, 1i32 << 17i32);
    let inBuffSize: u64 = blockSize; // no block can be larger
    let outBuffSize: u64 = ZSTD_decodingBufferSize_min(
        windowSize,
        ZSTD_CONTENTSIZE_UNKNOWN!(),
    );
    ZSTD_estimateDCtxSize().wrapping_add(inBuffSize).wrapping_add(outBuffSize)
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_estimateDStreamSize_fromFrame(src: *const (), srcSize: u64) -> u64 {
    let windowSizeMax: u32 = 1u32
        << if (core::mem::size_of::<u64>() as u64) == 4 {
            30i32
        } else {
            31i32
        }; // note : should be user-selectable, but requires an additional parameter (or a dctx)
    let mut zfh: __SlateRecord_zstd_lib_h_1479 = __SlateRecord_zstd_lib_h_1479::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(zfh) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 48usize) };
    }
    let err: u64 = ZSTD_getFrameHeader(core::ptr::addr_of_mut!(zfh), src, srcSize);
    if ERR_isError(err) != 0 {
        return err;
    }
    RETURN_ERROR_IF__3!(err > 0, c"".as_ptr() as *mut u8);
    RETURN_ERROR_IF__7!(
        zfh.windowSize > (windowSizeMax as u64),
        c"".as_ptr() as *mut u8
    );
    ZSTD_estimateDStreamSize(zfh.windowSize as u64)
}

// *****   Decompression   *****
fn ZSTD_DCtx_isOverflow(
    zds: *mut ZSTD_DCtx_s,
    neededInBuffSize: u64,
    neededOutBuffSize: u64,
) -> i32 {
    ((unsafe { (*zds).inBuffSize.wrapping_add((*zds).outBuffSize) })
        >= neededInBuffSize
            .wrapping_add(neededOutBuffSize)
            .wrapping_mul(ZSTD_WORKSPACETOOLARGE_FACTOR as u64)) as i32
}

fn ZSTD_DCtx_updateOversizedDuration(
    zds: *mut ZSTD_DCtx_s,
    neededInBuffSize: u64,
    neededOutBuffSize: u64,
) {
    if ZSTD_DCtx_isOverflow(zds, neededInBuffSize, neededOutBuffSize) != 0 {
        unsafe {
            (*zds).oversizedDuration = (*zds).oversizedDuration.wrapping_add(1);
        }
    } else {
        unsafe {
            (*zds).oversizedDuration = 0;
        }
    }
}

fn ZSTD_DCtx_isOversizedTooLong(zds: *mut ZSTD_DCtx_s) -> i32 {
    ((unsafe { (*zds).oversizedDuration })
        >= (ZSTD_WORKSPACETOOLARGE_MAXDURATION as u64)) as i32
}

/// Checks that the output buffer hasn't changed if ZSTD_obm_stable is used.
fn ZSTD_checkOutBuffer(zds: *const ZSTD_DCtx_s, output: *const ZSTD_outBuffer_s) -> u64 {
    let expect: ZSTD_outBuffer_s = unsafe { (*zds).expectedOutBuffer };
    // No requirement when ZSTD_obm_stable is not enabled.
    if (unsafe { (*zds).outBufferMode }) != ZSTD_bm_stable {
        return 0;
    }
    // Any buffer is allowed in zdss_init, this must be the same for every other call until
    // the context is reset.
    if (unsafe { (*zds).streamStage }) == zdss_init {
        return 0;
    }
    // The buffer must match our expectation exactly.
    if expect.dst == unsafe { (*output).dst } && expect.pos == unsafe { (*output).pos }
        && expect.size == unsafe { (*output).size } {
        return 0;
    }
    RETURN_ERROR__8!(
        c"ZSTD_d_stableOutBuffer enabled but output differs!".as_ptr() as *mut u8
    );
}

/// Calls ZSTD_decompressContinue() with the right parameters for ZSTD_decompressStream()
/// and updates the stage and the output buffer state. This call is extracted so it can be
/// used both when reading directly from the ZSTD_inBuffer, and in buffered input mode.
/// NOTE: You must break after calling this function since the streamStage is modified.
fn ZSTD_decompressContinueStream(
    zds: *mut ZSTD_DCtx_s,
    op: &mut *mut u8,
    oend: *mut u8,
    src: *const (),
    srcSize: u64,
) -> u64 {
    let isSkipFrame: i32 = ZSTD_isSkipFrame(zds);
    if (unsafe { (*zds).outBufferMode }) == ZSTD_bm_buffered {
        let dstSize: u64 = if isSkipFrame != 0 {
            0
        } else {
            unsafe { (*zds).outBuffSize.wrapping_sub((*zds).outStart) }
        };
        let decodedSize: u64 = ZSTD_decompressContinue(
            zds,
            unsafe {
                (*zds).outBuff.wrapping_offset((*zds).outStart as isize) as *mut ()
            },
            dstSize,
            src,
            srcSize,
        );
        FORWARD_IF_ERROR!(decodedSize, c"".as_ptr() as *mut u8);
        if decodedSize == 0 && isSkipFrame == 0 {
            unsafe {
                (*zds).streamStage = zdss_read;
            }
        } else {
            unsafe {
                (*zds).outEnd = (*zds).outStart.wrapping_add(decodedSize);
                (*zds).streamStage = zdss_flush;
            }
        }
    } else {
        // Write directly into the output buffer
        let dstSize: u64 = if isSkipFrame != 0 {
            0
        } else {
            unsafe { (oend.offset_from(*op as *mut u8) as i64) as u64 }
        };
        let decodedSize: u64 = ZSTD_decompressContinue(
            zds,
            *op as *mut (),
            dstSize,
            src,
            srcSize,
        );
        FORWARD_IF_ERROR!(decodedSize, c"".as_ptr() as *mut u8);
        *op = (*op).wrapping_offset(decodedSize as isize);
        // Flushing is not needed.
        unsafe {
            (*zds).streamStage = zdss_read;
        }
        0i32;
        0i32;
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressStream(
    zds: *mut ZSTD_DCtx_s,
    output: *mut ZSTD_outBuffer_s,
    input: *mut ZSTD_inBuffer_s,
) -> u64 {
    let src: *const u8 = unsafe { (*input).src as *const u8 };
    let istart: *const u8 = if (unsafe { (*input).pos }) != 0 {
        src.wrapping_offset(unsafe { (*input).pos as isize })
    } else {
        src
    };
    let iend: *const u8 = if (unsafe { (*input).size }) != 0 {
        src.wrapping_offset(unsafe { (*input).size as isize })
    } else {
        src
    };
    let mut ip: *const u8 = istart;
    let dst: *mut u8 = unsafe { (*output).dst as *mut u8 };
    let ostart: *mut u8 = if (unsafe { (*output).pos }) != 0 {
        dst.wrapping_offset(unsafe { (*output).pos as isize })
    } else {
        dst
    };
    let oend: *mut u8 = if (unsafe { (*output).size }) != 0 {
        dst.wrapping_offset(unsafe { (*output).size as isize })
    } else {
        dst
    };
    let mut op: *mut u8 = ostart;
    let mut someMoreWork: bool = true;
    DEBUGLOG!();
    0i32;
    unsafe {
        RETURN_ERROR_IF__17!(
            (*input).pos > (*input).size,
            c"forbidden. in: pos: %u   vs size: %u".as_ptr() as *mut u8,
            (*input).pos as u32,
            (*input).size as u32
        );
        RETURN_ERROR_IF__14!(
            (*output).pos > (*output).size,
            c"forbidden. out: pos: %u   vs size: %u".as_ptr() as *mut u8,
            (*output).pos as u32,
            (*output).size as u32
        );
    }
    DEBUGLOG!();
    FORWARD_IF_ERROR!(
        ZSTD_checkOutBuffer(
            zds as *const ZSTD_DCtx_s,
            output as *const ZSTD_outBuffer_s,
        ),
        c"".as_ptr() as *mut u8
    );
    while someMoreWork {
        let mut __t0: i64 = unsafe {
            match (*zds).streamStage {
                zdss_init => 0,
                zdss_loadHeader => 1,
                zdss_read => 2,
                zdss_load => 3,
                zdss_flush => 4,
                _ => 5,
            }
        };
        loop {
            match __t0 {
                0 => {
                    DEBUGLOG!();
                    unsafe {
                        (*zds).streamStage = zdss_loadHeader;
                        (*zds).outEnd = 0;
                        (*zds).outStart = 0;
                        (*zds).inPos = 0;
                        (*zds).lhSize = 0;
                        (*zds).hostageByte = 0;
                        (*zds).expectedOutBuffer = *output;
                    }
                    __t0 = 1;
                    continue;
                }
                1 => {
                    DEBUGLOG!();
                    let hSize: u64 = unsafe {
                        ZSTD_getFrameHeader_advanced(
                            core::ptr::addr_of_mut!((*zds).fParams),
                            (*zds).headerBuffer.as_mut_ptr() as *const (),
                            (*zds).lhSize,
                            (*zds).format,
                        )
                    };
                    if (unsafe { (*zds).refMultipleDDicts }) != 0
                        && !::slate_support::opaque_is_null(unsafe { (*zds).ddictSet }) {
                        ZSTD_DCtx_selectFrameDDict(zds);
                    }
                    if ERR_isError(hSize) != 0 {
                        return hSize; // error
                    }
                    if hSize != 0 {
                        // need more input
                        let toLoad: u64 = hSize
                            .wrapping_sub(
                                unsafe { (*zds).lhSize },
                            ); // if hSize!=0, hSize > zds->lhSize
                        let remainingInput: u64 = unsafe {
                            (iend.offset_from(ip as *const u8) as i64) as u64
                        };
                        0i32;
                        if toLoad > remainingInput {
                            // not enough input to load full header
                            if remainingInput > 0 {
                                unsafe {
                                    ZSTD_memcpy!(
                                        (*zds).headerBuffer
                                            .as_mut_ptr()
                                            .wrapping_offset((*zds).lhSize as isize),
                                        ip,
                                        remainingInput
                                    );
                                    (*zds).lhSize = (*zds).lhSize.wrapping_add(remainingInput);
                                }
                            }
                            unsafe {
                                (*input).pos = (*input).size;
                            }
                            // check first few bytes
                            unsafe {
                                FORWARD_IF_ERROR!(
                                    ZSTD_getFrameHeader_advanced(
                                        core::ptr::addr_of_mut!((*zds).fParams),
                                        (*zds).headerBuffer.as_mut_ptr() as *const (),
                                        (*zds).lhSize,
                                        (*zds).format,
                                    ),
                                    c"First few bytes detected incorrect".as_ptr() as *mut u8
                                );
                            }
                            // return hint input size
                            return MAX!(
                                    (if (unsafe { (*zds).format }) == ZSTD_f_zstd1 {
                                        6i32
                                    } else {
                                        2i32
                                    }) as u64,
                                    hSize
                                )
                                .wrapping_sub(unsafe { (*zds).lhSize })
                                .wrapping_add(
                                    unsafe { ZSTD_blockHeaderSize },
                                ); // remaining header bytes + next block header
                        }
                        0i32;
                        unsafe {
                            ZSTD_memcpy!(
                                (*zds).headerBuffer
                                    .as_mut_ptr()
                                    .wrapping_offset((*zds).lhSize as isize),
                                ip,
                                toLoad
                            );
                            (*zds).lhSize = hSize;
                        }
                        ip = ip.wrapping_offset(toLoad as isize);
                        break;
                    }
                    // check for single-pass mode opportunity
                    if (unsafe { (*zds).fParams.frameContentSize })
                        != ZSTD_CONTENTSIZE_UNKNOWN!()
                        && (unsafe { (*zds).fParams.frameType }) != ZSTD_skippableFrame
                        && unsafe {
                            (((oend.offset_from(op as *mut u8) as i64) as u64) as u64)
                                >= (*zds).fParams.frameContentSize
                        } {
                        let cSize: u64 = unsafe {
                            ZSTD_findFrameCompressedSize_advanced(
                                istart as *const (),
                                (iend.offset_from(istart as *const u8) as i64) as u64,
                                (*zds).format,
                            )
                        };
                        if cSize
                            <= unsafe {
                                (iend.offset_from(istart as *const u8) as i64) as u64
                            } {
                            // shortcut : using single-pass mode
                            let decompressedSize: u64 = ZSTD_decompress_usingDDict(
                                zds,
                                op as *mut (),
                                unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
                                istart as *const (),
                                cSize,
                                ZSTD_getDDict(zds),
                            );
                            if ERR_isError(decompressedSize) != 0 {
                                return decompressedSize;
                            }
                            DEBUGLOG!();
                            0i32;
                            ip = istart.wrapping_offset(cSize as isize);
                            op = if !::slate_support::opaque_is_null(op) {
                                op.wrapping_offset(decompressedSize as isize)
                            } else {
                                op
                            }; // can occur if frameContentSize = 0 (empty frame)
                            unsafe {
                                (*zds).expected = 0;
                                (*zds).streamStage = zdss_init;
                            }
                            someMoreWork = false;
                            break;
                        }
                    }
                    // Check output buffer is large enough for ZSTD_odm_stable.
                    if (unsafe { (*zds).outBufferMode }) == ZSTD_bm_stable
                        && (unsafe { (*zds).fParams.frameType }) != ZSTD_skippableFrame
                        && (unsafe { (*zds).fParams.frameContentSize })
                            != ZSTD_CONTENTSIZE_UNKNOWN!()
                        && unsafe {
                            (((oend.offset_from(op as *mut u8) as i64) as u64) as u64)
                                < (*zds).fParams.frameContentSize
                        } {
                        RETURN_ERROR__6!(
                            c"ZSTD_obm_stable passed but ZSTD_outBuffer is too small"
                                .as_ptr() as *mut u8
                        );
                    }
                    // Consume header (see ZSTDds_decodeFrameHeader)
                    DEBUGLOG!();
                    FORWARD_IF_ERROR!(
                        ZSTD_decompressBegin_usingDDict(zds, ZSTD_getDDict(zds)),
                        c"".as_ptr() as *mut u8
                    );
                    if (unsafe { (*zds).format }) == ZSTD_f_zstd1
                        && MEM_readLE32(
                            unsafe { (*zds).headerBuffer.as_mut_ptr() as *const () },
                        ) & ZSTD_MAGIC_SKIPPABLE_MASK
                            == (ZSTD_MAGIC_SKIPPABLE_START as u32) {
                        // skippable frame
                        unsafe {
                            (*zds).expected = MEM_readLE32(
                                (*zds).headerBuffer
                                    .as_mut_ptr()
                                    .wrapping_offset(ZSTD_FRAMEIDSIZE as isize) as *const (),
                            ) as u64;
                            (*zds).stage = ZSTDds_skipFrame;
                        }
                    } else {
                        unsafe {
                            FORWARD_IF_ERROR!(
                                ZSTD_decodeFrameHeader(
                                    zds,
                                    (*zds).headerBuffer.as_mut_ptr() as *const (),
                                    (*zds).lhSize,
                                ),
                                c"".as_ptr() as *mut u8
                            );
                            (*zds).expected = ZSTD_blockHeaderSize;
                            (*zds).stage = ZSTDds_decodeBlockHeader;
                        }
                    }
                    // control buffer memory usage
                    DEBUGLOG!();
                    unsafe {
                        (*zds).fParams.windowSize = MAX__5!(
                            (*zds).fParams.windowSize,
                            1u32 << 10i32
                        );
                        RETURN_ERROR_IF__7!(
                            (*zds).fParams.windowSize > (*zds).maxWindowSize,
                            c"".as_ptr() as *mut u8
                        );
                    }
                    if (unsafe { (*zds).maxBlockSizeParam }) != 0 {
                        unsafe {
                            (*zds).fParams.blockSizeMax = MIN!(
                                (*zds).fParams.blockSizeMax,
                                (*zds).maxBlockSizeParam as u32
                            );
                        }
                    }
                    // Adapt buffer sizes to frame header instructions
                    let neededInBuffSize: u64 = unsafe {
                        MAX__2!((*zds).fParams.blockSizeMax, 4i32) as u64
                    }; // frame checksum
                    let neededOutBuffSize: u64 = if (unsafe { (*zds).outBufferMode })
                        == ZSTD_bm_buffered {
                        unsafe {
                            ZSTD_decodingBufferSize_internal(
                                (*zds).fParams.windowSize,
                                (*zds).fParams.frameContentSize,
                                (*zds).fParams.blockSizeMax as u64,
                            )
                        }
                    } else {
                        0
                    };
                    ZSTD_DCtx_updateOversizedDuration(
                        zds,
                        neededInBuffSize,
                        neededOutBuffSize,
                    );
                    let tooSmall: bool = (unsafe { (*zds).inBuffSize })
                        < neededInBuffSize
                        || (unsafe { (*zds).outBuffSize }) < neededOutBuffSize;
                    let tooLarge: i32 = ZSTD_DCtx_isOversizedTooLong(zds);
                    if tooSmall || tooLarge != 0 {
                        let bufferSize: u64 = neededInBuffSize
                            .wrapping_add(neededOutBuffSize);
                        DEBUGLOG!();
                        DEBUGLOG!();
                        if (unsafe { (*zds).staticSize }) != 0 {
                            // static DCtx
                            DEBUGLOG!();
                            0i32; // controlled at init
                            RETURN_ERROR_IF__5!(
                                bufferSize
                                    > unsafe {
                                        (*zds).staticSize
                                            .wrapping_sub(core::mem::size_of::<ZSTD_DCtx_s>() as u64)
                                    },
                                c"".as_ptr() as *mut u8
                            );
                        } else {
                            unsafe {
                                ZSTD_customFree((*zds).inBuff as *mut (), (*zds).customMem)
                            };
                            unsafe {
                                (*zds).inBuffSize = 0;
                                (*zds).outBuffSize = 0;
                                (*zds).inBuff = ZSTD_customMalloc(
                                    bufferSize,
                                    (*zds).customMem,
                                ) as *mut u8;
                            }
                            RETURN_ERROR_IF__5!(
                                ::slate_support::opaque_is_null(unsafe { (*zds).inBuff }),
                                c"".as_ptr() as *mut u8
                            );
                        }
                        unsafe {
                            (*zds).inBuffSize = neededInBuffSize;
                            (*zds).outBuff = (*zds).inBuff
                                .wrapping_offset((*zds).inBuffSize as isize);
                            (*zds).outBuffSize = neededOutBuffSize;
                        }
                    }
                    unsafe {
                        (*zds).streamStage = zdss_read;
                    }
                    __t0 = 2;
                    continue;
                }
                2 => {
                    DEBUGLOG!();
                    let neededInSize: u64 = ZSTD_nextSrcSizeToDecompressWithInputSize(
                        zds,
                        unsafe { (iend.offset_from(ip as *const u8) as i64) as u64 },
                    );
                    DEBUGLOG!();
                    if neededInSize == 0 {
                        // end of frame
                        unsafe {
                            (*zds).streamStage = zdss_init;
                        }
                        someMoreWork = false;
                        break;
                    }
                    if (unsafe { (iend.offset_from(ip as *const u8) as i64) as u64 })
                        >= neededInSize {
                        // decode directly from src
                        FORWARD_IF_ERROR!(
                            ZSTD_decompressContinueStream(
                                zds,
                                &mut op,
                                oend,
                                ip as *const (),
                                neededInSize,
                            ),
                            c"".as_ptr() as *mut u8
                        );
                        0i32;
                        ip = ip.wrapping_offset(neededInSize as isize);
                        // Function modifies the stage so we must break
                        break;
                    }
                    if ip == iend {
                        someMoreWork = false;
                        break;
                    } // no more input
                    unsafe {
                        (*zds).streamStage = zdss_load;
                    }
                    __t0 = 3;
                    continue;
                }
                3 => {
                    let neededInSize: u64 = ZSTD_nextSrcSizeToDecompress(zds);
                    let toLoad: u64 = neededInSize.wrapping_sub(unsafe { (*zds).inPos });
                    let isSkipFrame: i32 = ZSTD_isSkipFrame(zds);
                    let mut loadedSize: u64 = 0;
                    // At this point we shouldn't be decompressing a block that we can stream.
                    0i32;
                    if isSkipFrame != 0 {
                        loadedSize = unsafe {
                            MIN!(
                                toLoad,
                                (iend.offset_from(ip as *const u8) as i64) as u64
                            )
                        };
                    } else {
                        RETURN_ERROR_IF!(
                            toLoad
                                > unsafe { (*zds).inBuffSize.wrapping_sub((*zds).inPos) },
                            c"should never happen".as_ptr() as *mut u8
                        );
                        loadedSize = unsafe {
                            ZSTD_limitCopy(
                                (*zds).inBuff.wrapping_offset((*zds).inPos as isize)
                                    as *mut (),
                                toLoad,
                                ip as *const (),
                                (iend.offset_from(ip as *const u8) as i64) as u64,
                            )
                        };
                    }
                    if loadedSize != 0 {
                        // ip may be NULL
                        ip = ip.wrapping_offset(loadedSize as isize);
                        unsafe {
                            (*zds).inPos = (*zds).inPos.wrapping_add(loadedSize);
                        }
                    }
                    if loadedSize < toLoad {
                        someMoreWork = false;
                    } else {
                        // not enough input, wait for more
                        // decode loaded input
                        unsafe {
                            (*zds).inPos = 0;
                        } // input is consumed
                        FORWARD_IF_ERROR!(
                            {
                                let __t1 = unsafe { (*zds).inBuff as *const () };
                                ZSTD_decompressContinueStream(
                                    zds,
                                    &mut op,
                                    oend,
                                    __t1,
                                    neededInSize,
                                )
                            },
                            c"".as_ptr() as *mut u8
                        );
                        // Function modifies the stage so we must break
                    }
                    break;
                }
                4 => {
                    let toFlushSize: u64 = unsafe {
                        (*zds).outEnd.wrapping_sub((*zds).outStart)
                    };
                    let flushedSize: u64 = unsafe {
                        ZSTD_limitCopy(
                            op as *mut (),
                            (oend.offset_from(op as *mut u8) as i64) as u64,
                            (*zds).outBuff.wrapping_offset((*zds).outStart as isize)
                                as *const (),
                            toFlushSize,
                        )
                    };
                    op = if !::slate_support::opaque_is_null(op) {
                        op.wrapping_offset(flushedSize as isize)
                    } else {
                        op
                    };
                    unsafe {
                        (*zds).outStart = (*zds).outStart.wrapping_add(flushedSize);
                    }
                    if flushedSize == toFlushSize {
                        // flush completed
                        unsafe {
                            (*zds).streamStage = zdss_read;
                        }
                        if unsafe {
                            (*zds).outBuffSize < (*zds).fParams.frameContentSize
                                && (*zds).outStart
                                    .wrapping_add((*zds).fParams.blockSizeMax as u64)
                                    > (*zds).outBuffSize
                        } {
                            DEBUGLOG!();
                            unsafe {
                                (*zds).outEnd = 0;
                                (*zds).outStart = 0;
                            }
                        }
                        break;
                    }
                    // cannot complete flush
                    someMoreWork = false;
                    break;
                }
                5 => {
                    0i32; // impossible
                    RETURN_ERROR!(
                        c"impossible to reach".as_ptr() as *mut u8
                    ); // some compilers require default to do something
                }
                _ => {
                    break;
                }
            }
        }
    }
    // result
    unsafe {
        (*input).pos = (ip.offset_from(((*input).src as *const u8) as *const u8) as i64)
            as u64;
        (*output).pos = (op.offset_from(((*output).dst as *mut u8) as *mut u8) as i64)
            as u64;
    }
    // Update the expected output buffer for ZSTD_obm_stable.
    unsafe {
        (*zds).expectedOutBuffer = *output;
    }
    if ip == istart && op == ostart {
        // no forward progress
        unsafe {
            (*zds).noForwardProgress = (*zds).noForwardProgress.wrapping_add(1);
        }
        if (unsafe { (*zds).noForwardProgress }) >= ZSTD_NO_FORWARD_PROGRESS_MAX {
            RETURN_ERROR_IF__16!(op == oend, c"".as_ptr() as *mut u8);
            RETURN_ERROR_IF__13!(ip == iend, c"".as_ptr() as *mut u8);
            0i32;
        }
    } else {
        unsafe {
            (*zds).noForwardProgress = 0;
        }
    }
    let mut nextSrcSizeHint: u64 = ZSTD_nextSrcSizeToDecompress(zds);
    if nextSrcSizeHint == 0 {
        // frame fully decoded
        if unsafe { (*zds).outEnd == (*zds).outStart } {
            // output fully flushed
            if (unsafe { (*zds).hostageByte }) != 0 {
                if unsafe { (*input).pos >= (*input).size } {
                    // can't release hostage (not present)
                    unsafe {
                        (*zds).streamStage = zdss_read;
                    }
                    return 1;
                }
                unsafe {
                    (*input).pos = (*input).pos.wrapping_add(1);
                } // release hostage
            } // zds->hostageByte
            return 0;
        } // zds->outEnd == zds->outStart
        if (unsafe { (*zds).hostageByte }) == 0 {
            // output not fully flushed; keep last byte as hostage; will be released when all output is flushed
            unsafe {
                (*input).pos = (*input).pos.wrapping_sub(1);
            } // note : pos > 0, otherwise, impossible to finish reading last block
            unsafe {
                (*zds).hostageByte = 1;
            }
        }
        return 1;
    } // nextSrcSizeHint==0
    nextSrcSizeHint = nextSrcSizeHint
        .wrapping_add(
            unsafe {
                ZSTD_blockHeaderSize
                    .wrapping_mul(
                        ((ZSTD_nextInputType(zds) == ZSTDnit_block) as i32) as u64,
                    )
            },
        ); // preload header of next block
    0i32;
    nextSrcSizeHint = nextSrcSizeHint
        .wrapping_sub(unsafe { (*zds).inPos }); // part already loaded
    nextSrcSizeHint
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressStream_simpleArgs(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    dstCapacity: u64,
    dstPos: *mut u64,
    src: *const (),
    srcSize: u64,
    srcPos: *mut u64,
) -> u64 {
    let mut output: ZSTD_outBuffer_s = ZSTD_outBuffer_s::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(output) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut input: ZSTD_inBuffer_s = ZSTD_inBuffer_s::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(input) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    output.dst = dst;
    output.size = dstCapacity;
    output.pos = unsafe { *dstPos };
    input.src = src;
    input.size = srcSize;
    input.pos = unsafe { *srcPos };
    let cErr: u64 = ZSTD_decompressStream(
        dctx,
        core::ptr::addr_of_mut!(output),
        core::ptr::addr_of_mut!(input),
    );
    unsafe {
        *dstPos = output.pos;
        *srcPos = input.pos;
    }
    cErr
}
