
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
//! kcsan_check_read - check regular read access for races
//!
//! @ptr: address of access
//! @size: size of access
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! cpuid(1): Processor Info and Feature Bits.
//! Compiler-specific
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
// __swahw32 - return a word-swapped 32-bit value
// @x: value to wordswap
//
// __swahw32(0x12340000) is 0x00001234
// __swahb32 - return a high and low byte-swapped 32-bit value
// @x: value to byteswap
//
// __swahb32(0x12345678) is 0x34127856
// disable assert (default)
// cpuid(7): Extended Features.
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
const ADVANCED_SEQS: i32 = 8i32;

macro_rules! BOUNDED {
    ($min:expr, $val:expr, $max:expr) => {
        MAX!($min, if ($val) < $max { $val } else { $max })
    };
}

macro_rules! COPY16 {
    ($d:expr, $s:expr) => {
        ZSTD_copy16(($d) as *mut (), ($s) as *const ());
        $d = $d.wrapping_offset(16 as isize);
        $s = $s.wrapping_offset(16 as isize);
    };
}

macro_rules! COPY8__2 {
    ($d:expr, $s:expr) => {
        ZSTD_copy8(($d) as *mut (), ($s) as *const ());
        $d = $d.wrapping_offset(8 as isize);
        $s = $s.wrapping_offset(8 as isize);
    };
}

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

macro_rules! ERROR {
    () => {
        ZSTD_ERROR__3!()
    };
}

macro_rules! ERROR__2 {
    () => {
        ZSTD_ERROR__2!()
    };
}

macro_rules! ERROR__17 {
    () => {
        ZSTD_ERROR__22!()
    };
}

macro_rules! ERROR__7 {
    () => {
        ZSTD_ERROR__6!()
    };
}

macro_rules! ERROR__6 {
    () => {
        ZSTD_ERROR!()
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

macro_rules! FSE_TABLESTEP {
    ($tableSize:expr) => {
        (($tableSize) >> 1i32).wrapping_add(($tableSize) >> 3i32).wrapping_add(3)
    };
}

/// Tell the compiler that a branch is likely or unlikely.
/// Only use these macros if it causes the compiler to generate better code.
/// If you can remove a LIKELY/UNLIKELY annotation without speed changes in gcc
/// and clang, please do.
macro_rules! LIKELY {
    ($x:expr) => {
        ($x) as i64
    };
}

const LLFSELog: i32 = 9i32;

const LONGNBSEQ: i32 = 0x7f00i32;

macro_rules! MAX {
    ($a:expr, $b:expr) => {
        if ($a) > $b { $a } else { $b }
    };
}

macro_rules! MAX__4 {
    ($a:expr, $b:expr) => {
        if ($a) > ((($b) as i32) as u32) { $a } else { (($b) as i32) as u32 }
    };
}

/// litCSize
/// RLE or RAW
/// for a non-null block
macro_rules! MIN_CBLOCK_SIZE {
    () => {
        1i32.wrapping_add(1i32)
    };
}

const MIN_LITERALS_FOR_4_STREAMS: i32 = 6i32;

const MIN_SEQUENCES_SIZE: i32 = 1i32;

macro_rules! MIN__3 {
    ($a:expr, $b:expr) => {
        {
            let __v: u64 = if ($a) < $b {
                $a
            } else {
                $b
            };
            __v
        }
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

macro_rules! PREFETCH_AREA {
    ($p:expr, $s:expr) => {
        let _ptr: *const u8 = ($p) as *const u8;
        let _size: u64 = ($s) as u64;
        let mut _pos: u64 = 0;
        _pos = 0;
        while _pos < _size {
            PREFETCH_L2!();
            _pos = _pos.wrapping_add(64);
        }
    };
}

/// rw==read
/// locality
macro_rules! PREFETCH_L1 {
    () => {};
}

/// rw==read
/// locality
macro_rules! PREFETCH_L2 {
    () => {};
}

macro_rules! PREFIX {
    () => {
        ZSTD_error_maxCode as i32
    };
}

macro_rules! PREFIX__4 {
    () => {
        ZSTD_error_dstSize_tooSmall as i32
    };
}

macro_rules! PREFIX__5 {
    () => {
        ZSTD_error_GENERIC as i32
    };
}

macro_rules! PREFIX__18 {
    () => {
        ZSTD_error_literals_headerWrong as i32
    };
}

macro_rules! PREFIX__2 {
    () => {
        ZSTD_error_corruption_detected as i32
    };
}

macro_rules! PREFIX__3 {
    () => {
        ZSTD_error_srcSize_wrong as i32
    };
}

macro_rules! PREFIX__7 {
    () => {
        ZSTD_error_dictionary_corrupted as i32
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
macro_rules! RETURN_ERROR_IF__11 {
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
                return ERROR__17!();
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

macro_rules! SEQSYMBOL_TABLE_SIZE {
    ($log:expr) => {
        1i32.wrapping_add(1i32 << $log)
    };
}

macro_rules! STORED_SEQS_MASK {
    () => {
        8i32.wrapping_sub(1i32)
    };
}

const STREAM_ACCUMULATOR_MIN_32: i32 = 25i32;

const STREAM_ACCUMULATOR_MIN_64: i32 = 57i32;

macro_rules! UNLIKELY {
    ($x:expr) => {
        ($x) as i64
    };
}

const WILDCOPY_OVERLENGTH: i32 = 32i32;

const WILDCOPY_VECLEN: i32 = 16i32;

const ZSTD_BLOCKSIZE_MAX: i32 = 1i32 << 17i32;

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

macro_rules! ZSTD_ERROR__2 {
    () => {
        PREFIX__3!().wrapping_neg() as u64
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

macro_rules! ZSTD_ERROR__22 {
    () => {
        PREFIX__18!().wrapping_neg() as u64
    };
}

const ZSTD_REP_NUM: i32 = 3i32;

/// ---- static assert (debug) ---
macro_rules! ZSTD_STATIC_ASSERT {
    () => {
        DEBUG_STATIC_ASSERT!();
    };
}

macro_rules! ZSTD_memcpy__4 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::copy_nonoverlapping(
                (($s) as *const ()) as *const u8,
                (($d) as *mut ()) as *mut u8,
                (($n) as u64) as usize,
            )
        };
    };
}

macro_rules! ZSTD_memcpy__6 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::copy_nonoverlapping(
                ($s) as *const u8,
                ($d) as *mut u8,
                (($n) as u64) as usize,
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

macro_rules! ZSTD_memmove__2 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::copy(($s) as *const u8, ($d) as *mut u8, (($n) as u64) as usize)
        };
    };
}

macro_rules! ZSTD_memmove {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::copy(
                (($s) as *const ()) as *const u8,
                (($d) as *mut ()) as *mut u8,
                ($n) as usize,
            )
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

macro_rules! ZSTD_memset__4 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::write_bytes(
                (($d) as *mut ()) as *mut u8,
                (($s) as i32) as u8,
                (($n) as u64) as usize,
            )
        };
    };
}

macro_rules! ZSTD_memset__3 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::write_bytes(
                (($d) as *mut ()) as *mut u8,
                (($s) as i32) as u8,
                ($n) as usize,
            )
        };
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
macro_rules! __put_unaligned_t__2 {
    ($val:expr, $ptr:expr) => {
        let mut __put_unaligned_val: u64 = $val;
        unsafe {
            core::ptr::copy_nonoverlapping(
                core::ptr::addr_of_mut!(__put_unaligned_val) as *const u8,
                (($ptr) as *mut ()) as *mut u8,
                (core::mem::size_of::<u64>() as u64) as usize,
            )
        };
    };
}

macro_rules! put_unaligned {
    ($val:expr, $ptr:expr) => {
        __put_unaligned_t__2!($val, $ptr);
    };
}

unsafe extern "C" {
    #[link_name = "memcpy"]
    fn __builtin_memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn FSE_readNCount(
        arg0: *mut i16,
        arg1: *mut u32,
        arg2: *mut u32,
        arg3: *const (),
        arg4: u64,
    ) -> u64;
    #[link_name = "memset"]
    fn __builtin_memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn HUF_decompress1X_usingDTable(
        arg0: *mut (),
        arg1: u64,
        arg2: *const (),
        arg3: u64,
        arg4: *const u32,
        arg5: i32,
    ) -> u64;
    fn HUF_decompress1X1_DCtx_wksp(
        arg0: *mut u32,
        arg1: *mut (),
        arg2: u64,
        arg3: *const (),
        arg4: u64,
        arg5: *mut (),
        arg6: u64,
        arg7: i32,
    ) -> u64;
    fn HUF_decompress4X_usingDTable(
        arg0: *mut (),
        arg1: u64,
        arg2: *const (),
        arg3: u64,
        arg4: *const u32,
        arg5: i32,
    ) -> u64;
    fn HUF_decompress4X_hufOnly_wksp(
        arg0: *mut u32,
        arg1: *mut (),
        arg2: u64,
        arg3: *const (),
        arg4: u64,
        arg5: *mut (),
        arg6: u64,
        arg7: i32,
    ) -> u64;
    #[link_name = "memmove"]
    fn __builtin_memmove(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn __builtin_prefetch(arg0: *const (), ...);
}

// FORCE_INLINE_TEMPLATE is used to define C "templates", which take constant
// parameters. They must be inlined for the compiler to eliminate the constant
// branches.
// force no inlining
// target attribute
// Target attribute for BMI2 dynamic dispatch.
// Enable lzcnt, bmi, and bmi2.
// We test for bmi1 & bmi2. lzcnt is included in bmi1.
// Define ZSTD_FALLTHROUGH macro for annotating switch case with the 'fallthrough' attribute.
// - C23: https://en.cppreference.com/w/c/language/attributes/fallthrough
// - CPP17: https://en.cppreference.com/w/cpp/language/attributes/fallthrough
// - Else: __attribute__((__fallthrough__))
// Zstd relies on pointer overflow in its decompressor.
// We add this attribute to functions that rely on pointer overflow.
//
// older versions of clang [3.7, 5.0) will warn that pointer-overflow is ignored.
/// Optional: only supported since gcc >= 15, clang >= 19
///
///   gcc: https://gcc.gnu.org/onlinedocs/gcc/Other-Builtins.html#index-_005f_005fbuiltin_005fcounted_005fby_005fref
/// clang: https://clang.llvm.org/docs/LanguageExtensions.html#builtin-counted-by-ref
fn ZSTD_wrappedPtrAdd(ptr: *const u8, add: i64) -> *const u8 {
    ptr.wrapping_offset(add as isize)
}

fn ZSTD_wrappedPtrSub(ptr: *const u8, sub: i64) -> *const u8 {
    ptr.wrapping_offset(-(sub as isize))
}

fn ZSTD_maybeNullPtrAdd(ptr: *mut u8, add: i64) -> *mut u8 {
    if add > 0 { ptr.wrapping_offset(add as isize) } else { ptr }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ZSTD_DDict_s {}

fn get_unaligned_le16(p: *const ()) -> u16 {
    (__get_unaligned_t__3!(u16, p) as u16) as u16
}

fn get_unaligned_le32(p: *const ()) -> u32 {
    (__get_unaligned_t!(u32, p) as u32) as u32
}

fn get_unaligned_le64(p: *const ()) -> u64 {
    (__get_unaligned_t__4!(u64, p) as u64) as u64
}

fn MEM_32bits() -> u32 {
    ((core::mem::size_of::<u64>() as u64) == 4) as u32
}

fn MEM_64bits() -> u32 {
    ((core::mem::size_of::<u64>() as u64) == 8) as u32
}

fn MEM_write64(memPtr: *mut (), value: u64) {
    put_unaligned!(value, memPtr as *mut u64);
}

fn MEM_readLE16(memPtr: *const ()) -> u16 {
    get_unaligned_le16(memPtr)
}

fn MEM_readLE24(memPtr: *const ()) -> u32 {
    (MEM_readLE16(memPtr) as i32)
        .wrapping_add(
            (unsafe { *(memPtr as *const u8).wrapping_offset(2 as isize) as i32 })
                << 16i32,
        ) as u32
}

fn MEM_readLE32(memPtr: *const ()) -> u32 {
    get_unaligned_le32(memPtr)
}

fn MEM_readLE64(memPtr: *const ()) -> u64 {
    get_unaligned_le64(memPtr)
}

fn MEM_readLEST(memPtr: *const ()) -> u64 {
    if MEM_32bits() != 0 {
        return MEM_readLE32(memPtr) as u64;
    } else {
        return MEM_readLE64(memPtr) as u64;
    }
}

fn ERR_isError(code: u64) -> u32 {
    (code > ERROR__6!()) as u32
}

const ZSTD_error_GENERIC: u32 = 1;

const ZSTD_error_corruption_detected: u32 = 20;

const ZSTD_error_literals_headerWrong: u32 = 24;

const ZSTD_error_dictionary_corrupted: u32 = 30;

const ZSTD_error_dstSize_tooSmall: u32 = 70;

const ZSTD_error_srcSize_wrong: u32 = 72;

const ZSTD_error_maxCode: u32 = 120;

const BIT_DStream_unfinished: u32 = 0;

const BIT_DStream_endOfBuffer: u32 = 1;

const BIT_DStream_completed: u32 = 2;

const BIT_DStream_overflow: u32 = 3;

const HUF_flags_disableAsm: u32 = 16;

const bt_rle: u32 = 1;

const bt_reserved: u32 = 3;

const set_basic: u32 = 0;

const set_rle: u32 = 1;

const set_compressed: u32 = 2;

const set_repeat: u32 = 3;

const ZSTD_no_overlap: u32 = 0;

const ZSTD_overlap_src_before_dst: u32 = 1;

const ZSTD_not_in_dst: u32 = 0;

const ZSTD_in_dst: u32 = 1;

const ZSTD_split: u32 = 2;

const not_streaming: u32 = 0;

const ZSTD_lo_isRegularOffset: u32 = 0;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

unsafe extern "C" fn _force_has_format_string(format: *const u8, mut __va_args: ...) {
    format;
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
struct __SlateRecord_bitstream_h_84 {
    bitContainer: u64,
    bitsConsumed: u32,
    ptr: *const u8,
    start: *const u8,
    limitPtr: *const u8,
}

impl __SlateRecord_bitstream_h_84 {
    const ZERO: Self = Self {
        bitContainer: 0u64,
        bitsConsumed: 0u32,
        ptr: core::ptr::null(),
        start: core::ptr::null(),
        limitPtr: core::ptr::null(),
    };
}

fn BIT_initDStream(
    bitD: &mut __SlateRecord_bitstream_h_84,
    srcBuffer: *const (),
    srcSize: u64,
) -> u64 {
    if srcSize < 1 {
        ZSTD_memset!(
            bitD as *mut __SlateRecord_bitstream_h_84,
            0i32,
            core::mem::size_of::<__SlateRecord_bitstream_h_84>() as u64
        );
        return ERROR__2!();
    }
    (*bitD).start = srcBuffer as *const u8;
    (*bitD).limitPtr = (*bitD).start
        .wrapping_offset((core::mem::size_of::<u64>() as u64) as isize);
    if srcSize >= (core::mem::size_of::<u64>() as u64) {
        // normal case
        (*bitD).ptr = (srcBuffer as *const u8)
            .wrapping_offset(srcSize as isize)
            .wrapping_offset(-((core::mem::size_of::<u64>() as u64) as isize));
        (*bitD).bitContainer = MEM_readLEST((*bitD).ptr as *const ());
        let lastByte: u8 = unsafe {
            *(srcBuffer as *const u8).wrapping_offset(srcSize.wrapping_sub(1) as isize)
        };
        (*bitD).bitsConsumed = if lastByte != 0 {
            8u32.wrapping_sub(ZSTD_highbit32(lastByte as u32))
        } else {
            0
        }; // ensures bitsConsumed is always set
        if (lastByte as i32) == 0 {
            return ERROR__3!();
        } // endMark not present
    } else {
        (*bitD).ptr = (*bitD).start;
        (*bitD).bitContainer = unsafe { *((*bitD).start as *const u8) as u64 };
        match srcSize {
            7 => {
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(6 as isize) as u64
                        })
                            << (core::mem::size_of::<u64>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(16),
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(5 as isize) as u64
                        })
                            << (core::mem::size_of::<u64>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(24),
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(4 as isize) as u64
                        })
                            << (core::mem::size_of::<u64>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(32),
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(3 as isize) as u64
                        }) << 24i32,
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(2 as isize) as u64
                        }) << 16i32,
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(1 as isize) as u64
                        }) << 8i32,
                    );
            }
            6 => {
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(5 as isize) as u64
                        })
                            << (core::mem::size_of::<u64>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(24),
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(4 as isize) as u64
                        })
                            << (core::mem::size_of::<u64>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(32),
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(3 as isize) as u64
                        }) << 24i32,
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(2 as isize) as u64
                        }) << 16i32,
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(1 as isize) as u64
                        }) << 8i32,
                    );
            }
            5 => {
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(4 as isize) as u64
                        })
                            << (core::mem::size_of::<u64>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(32),
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(3 as isize) as u64
                        }) << 24i32,
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(2 as isize) as u64
                        }) << 16i32,
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(1 as isize) as u64
                        }) << 8i32,
                    );
            }
            4 => {
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(3 as isize) as u64
                        }) << 24i32,
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(2 as isize) as u64
                        }) << 16i32,
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(1 as isize) as u64
                        }) << 8i32,
                    );
            }
            3 => {
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(2 as isize) as u64
                        }) << 16i32,
                    );
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(1 as isize) as u64
                        }) << 8i32,
                    );
            }
            2 => {
                (*bitD).bitContainer = (*bitD).bitContainer
                    .wrapping_add(
                        (unsafe {
                            *(srcBuffer as *const u8).wrapping_offset(1 as isize) as u64
                        }) << 8i32,
                    );
            }
            _ => {}
        }
        let lastByte: u8 = unsafe {
            *(srcBuffer as *const u8).wrapping_offset(srcSize.wrapping_sub(1) as isize)
        };
        (*bitD).bitsConsumed = if lastByte != 0 {
            8u32.wrapping_sub(ZSTD_highbit32(lastByte as u32))
        } else {
            0
        };
        if (lastByte as i32) == 0 {
            return ERROR!();
        } // endMark not present
        (*bitD).bitsConsumed = (*bitD).bitsConsumed
            .wrapping_add(
                ((core::mem::size_of::<u64>() as u64).wrapping_sub(srcSize) as u32)
                    .wrapping_mul(8),
            );
    }
    srcSize
}

#[inline(always)]
fn BIT_reloadDStream(bitD: &mut __SlateRecord_bitstream_h_84) -> u32 {
    // note : once in overflow mode, a bitstream remains in this mode until it's reset
    if UNLIKELY!(
        ((*bitD).bitsConsumed as u64)
            > (core::mem::size_of::<u64>() as u64).wrapping_mul(8)
    ) != 0 {
        (*bitD).ptr = core::ptr::addr_of!(zeroFilled)
            as *const u8; // aliasing is allowed for char
        // overflow detected, erroneous scenario or end of stream: no update
        return BIT_DStream_overflow;
    }
    0i32;
    if (*bitD).ptr >= (*bitD).limitPtr {
        return BIT_reloadDStream_internal(bitD);
    }
    if (*bitD).ptr == (*bitD).start {
        // reached end of bitStream => no update
        if ((*bitD).bitsConsumed as u64)
            < (core::mem::size_of::<u64>() as u64).wrapping_mul(8) {
            return BIT_DStream_endOfBuffer;
        }
        return BIT_DStream_completed;
    }
    // start < ptr < limitPtr => cautious update
    let mut nbBytes: u32 = (*bitD).bitsConsumed >> 3i32;
    let mut result: u32 = BIT_DStream_unfinished;
    if (*bitD).ptr.wrapping_offset(-(nbBytes as isize)) < (*bitD).start {
        nbBytes = unsafe {
            ((*bitD).ptr.offset_from((*bitD).start as *const u8) as i64) as u32
        }; // ptr > start
        result = BIT_DStream_endOfBuffer;
    }
    (*bitD).ptr = (*bitD).ptr.wrapping_offset(-(nbBytes as isize));
    (*bitD).bitsConsumed = (*bitD).bitsConsumed.wrapping_sub(nbBytes.wrapping_mul(8));
    (*bitD).bitContainer = MEM_readLEST(
        (*bitD).ptr as *const (),
    ); // reminder : srcSize > sizeof(bitD->bitContainer), otherwise bitD->ptr == bitD->start
    result
}

#[inline(always)]
fn BIT_getMiddleBits(bitContainer: u64, start: u32, nbBits: u32) -> u64 {
    let regMask: u32 = (core::mem::size_of::<u64>() as u64)
        .wrapping_mul(8)
        .wrapping_sub(1) as u32;
    // if start > regMask, bitstream is corrupted, and result is undefined
    0i32;
    // x86 transform & ((1 << nbBits) - 1) to bzhi instruction, it is better
    // than accessing memory. When bmi2 instruction is not present, we consider
    // such cpus old (pre-Haswell, 2013) and their performance is not of that
    // importance.
    bitContainer >> (start & regMask) & ((1i32 as u64) << nbBits).wrapping_sub(1)
}

#[inline(always)]
fn BIT_lookBits(bitD: &__SlateRecord_bitstream_h_84, nbBits: u32) -> u64 {
    // arbitrate between double-shift and shift+mask
    //
    // if bitD->bitsConsumed + nbBits > sizeof(bitD->bitContainer)*8,
    // bitstream is likely corrupted, and result is undefined
    BIT_getMiddleBits(
        (*bitD).bitContainer,
        (core::mem::size_of::<u64>() as u64)
            .wrapping_mul(8)
            .wrapping_sub((*bitD).bitsConsumed as u64)
            .wrapping_sub(nbBits as u64) as u32,
        nbBits,
    )
}

fn BIT_lookBitsFast(bitD: &__SlateRecord_bitstream_h_84, nbBits: u32) -> u64 {
    let regMask: u32 = (core::mem::size_of::<u64>() as u64)
        .wrapping_mul(8)
        .wrapping_sub(1) as u32;
    0i32;
    (*bitD).bitContainer << ((*bitD).bitsConsumed & regMask)
        >> (regMask.wrapping_add(1).wrapping_sub(nbBits) & regMask)
}

#[inline(always)]
fn BIT_skipBits(bitD: &mut __SlateRecord_bitstream_h_84, nbBits: u32) {
    (*bitD).bitsConsumed = (*bitD).bitsConsumed.wrapping_add(nbBits);
}

#[inline(always)]
fn BIT_readBits(bitD: &mut __SlateRecord_bitstream_h_84, nbBits: u32) -> u64 {
    let value: u64 = BIT_lookBits(bitD, nbBits);
    BIT_skipBits(bitD, nbBits);
    value
}

fn BIT_readBitsFast(bitD: &mut __SlateRecord_bitstream_h_84, nbBits: u32) -> u64 {
    let value: u64 = BIT_lookBitsFast(bitD, nbBits);
    0i32;
    BIT_skipBits(bitD, nbBits);
    value
}

fn BIT_reloadDStream_internal(bitD: &mut __SlateRecord_bitstream_h_84) -> u32 {
    0i32;
    (*bitD).ptr = (*bitD).ptr
        .wrapping_offset(-(((*bitD).bitsConsumed >> 3i32) as isize));
    0i32;
    (*bitD).bitsConsumed &= 7;
    (*bitD).bitContainer = MEM_readLEST((*bitD).ptr as *const ());
    BIT_DStream_unfinished
}

static zeroFilled: u64 = 0;

fn BIT_endOfDStream(DStream: &__SlateRecord_bitstream_h_84) -> u32 {
    ((*DStream).ptr == (*DStream).start
        && ((*DStream).bitsConsumed as u64)
            == (core::mem::size_of::<u64>() as u64).wrapping_mul(8)) as u32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ZSTD_outBuffer_s {
    dst: *mut (),
    size: u64,
    pos: u64,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_lib_h_1837 {
    customAlloc: Option<unsafe extern "C" fn(*mut (), u64) -> *mut ()>,
    customFree: Option<unsafe extern "C" fn(*mut (), *mut ())>,
    opaque: *mut (),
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
// C standard doesn't allow `static const` variable to be init using another `static const` variable
static ZSTD_blockHeaderSize: u64 = 3;

// Assumption : MaxOff < MaxLL,MaxML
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
fn ZSTD_copy8(dst: *mut (), src: *const ()) {
    ZSTD_memcpy__6!(dst, src, 8i32);
}

fn ZSTD_copy16(dst: *mut (), src: *const ()) {
    ZSTD_memmove__2!(dst, src, 16i32);
}

#[inline(always)]
fn ZSTD_wildcopy(dst: *mut (), src: *const (), length: i64, ovtype: u32) {
    let diff: i64 = unsafe {
        (dst as *mut u8).offset_from((src as *const u8) as *mut u8) as i64
    };
    let mut ip: *const u8 = src as *const u8;
    let mut op: *mut u8 = dst as *mut u8;
    let oend: *mut u8 = op.wrapping_offset(length as isize);
    if ovtype == ZSTD_overlap_src_before_dst && diff < (WILDCOPY_VECLEN as i64) {
        // Handle short offset copies.
        loop {
            COPY8__2!(op, ip);
            if op >= oend {
                break;
            }
        }
    } else {
        0i32;
        // Separate out the first COPY16() call because the copy length is
        // almost certain to be short, so the branches have different
        // probabilities. Since it is almost certain to be short, only do
        // one COPY16() in the first call. Then, do two calls per loop since
        // at that point it is more likely to have a high trip count.
        ZSTD_copy16(op as *mut (), ip as *const ());
        if 16 >= length {
            return;
        }
        op = op.wrapping_offset(16 as isize);
        ip = ip.wrapping_offset(16 as isize);
        loop {
            COPY16!(op, ip);
            COPY16!(op, ip);
            if op >= oend {
                break;
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_internal_h_291 {
    blockType: u32,
    lastBlock: u32,
    origSize: u32,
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
struct __SlateRecord_zstd_decompress_internal_h_63 {
    fastMode: u32,
    tableLog: u32,
}

impl __SlateRecord_zstd_decompress_internal_h_63 {
    const ZERO: Self = Self {
        fastMode: 0u32,
        tableLog: 0u32,
    };
}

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

fn ZSTD_DCtx_get_bmi2(dctx: *const ZSTD_DCtx_s) -> i32 {
    unsafe { (*dctx).bmi2 }
}

// zstd_decompress_block :
// this module takes care of decompressing _compressed_ block
// Dependencies
// ZSTD_memcpy, ZSTD_memmove, ZSTD_memset
// prefetch
// bmi2
// low level memory routines
// ZSTD_DCtx
// ZSTD_DDictDictContent
// ZSTD_highbit32
// Macros
/// These two optional macros force the use one way or another of the two
/// ZSTD_decompressSequences implementations. You can't force in both directions
/// at the same time.
/// Memory operations
fn ZSTD_copy4(dst: *mut (), src: *const ()) {
    ZSTD_memcpy__6!(dst, src, 4i32);
}

// Block decoding
fn ZSTD_blockSizeMax(dctx: *const ZSTD_DCtx_s) -> u64 {
    let blockSizeMax: u64 = (if (unsafe { (*dctx).isFrameDecompression }) != 0 {
        unsafe { (*dctx).fParams.blockSizeMax }
    } else {
        ZSTD_BLOCKSIZE_MAX as u32
    }) as u64;
    0i32;
    blockSizeMax
}

/// ZSTD_getcBlockSize() :
/// Provides the size of compressed block from block header `src`
#[unsafe(no_mangle)]
extern "C" fn ZSTD_getcBlockSize(
    src: *const (),
    srcSize: u64,
    bpPtr: *mut __SlateRecord_zstd_internal_h_291,
) -> u64 {
    RETURN_ERROR_IF__3!(
        srcSize < unsafe { ZSTD_blockHeaderSize },
        c"".as_ptr() as *mut u8
    );
    let cBlockHeader: u32 = MEM_readLE24(src);
    let cSize: u32 = cBlockHeader >> 3i32;
    unsafe {
        (*bpPtr).lastBlock = cBlockHeader & 1;
        (*bpPtr).blockType = (cBlockHeader >> 1i32 & 3) as u32;
        (*bpPtr).origSize = cSize;
    } // only useful for RLE
    if (unsafe { (*bpPtr).blockType }) == bt_rle {
        return 1;
    }
    RETURN_ERROR_IF!(
        (unsafe { (*bpPtr).blockType }) == bt_reserved,
        c"".as_ptr() as *mut u8
    );
    cSize as u64
}

/// Allocate buffer for literals, either overlapping current dst, or split between dst and litExtraBuffer, or stored entirely within litExtraBuffer
fn ZSTD_allocateLiteralsBuffer(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    dstCapacity: u64,
    litSize: u64,
    streaming: u32,
    expectedWriteSize: u64,
    splitImmediately: u32,
) {
    let blockSizeMax: u64 = ZSTD_blockSizeMax(dctx as *const ZSTD_DCtx_s);
    0i32;
    0i32;
    0i32;
    if streaming == not_streaming
        && dstCapacity
            > blockSizeMax
                .wrapping_add(WILDCOPY_OVERLENGTH as u64)
                .wrapping_add(litSize)
                .wrapping_add(WILDCOPY_OVERLENGTH as u64) {
        // If we aren't streaming, we can just put the literals after the output
        // of the current block. We don't need to worry about overwriting the
        // extDict of our window, because it doesn't exist.
        // So if we have space after the end of the block, just put it there.
        unsafe {
            (*dctx).litBuffer = (dst as *mut u8)
                .wrapping_offset(blockSizeMax as isize)
                .wrapping_offset(WILDCOPY_OVERLENGTH as isize);
            (*dctx).litBufferEnd = (*dctx).litBuffer.wrapping_offset(litSize as isize)
                as *const u8;
            (*dctx).litBufferLocation = ZSTD_in_dst;
        }
    } else {
        if litSize <= (BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as u64) {
            // Literals fit entirely within the extra buffer, put them there to avoid
            // having to split the literals.
            unsafe {
                (*dctx).litBuffer = (*dctx).litExtraBuffer.as_mut_ptr();
                (*dctx).litBufferEnd = (*dctx).litBuffer
                    .wrapping_offset(litSize as isize) as *const u8;
                (*dctx).litBufferLocation = ZSTD_not_in_dst;
            }
        } else {
            0i32;
            // Literals must be split between the output block and the extra lit
            // buffer. We fill the extra lit buffer with the tail of the literals,
            // and put the rest of the literals at the end of the block, with
            // WILDCOPY_OVERLENGTH of buffer room to allow for overreads.
            // This MUST not write more than our maxBlockSize beyond dst, because in
            // streaming mode, that could overwrite part of our extDict window.
            if splitImmediately != 0 {
                // won't fit in litExtraBuffer, so it will be split between end of dst and extra buffer
                unsafe {
                    (*dctx).litBuffer = (dst as *mut u8)
                        .wrapping_offset(expectedWriteSize as isize)
                        .wrapping_offset(-(litSize as isize))
                        .wrapping_offset(
                            BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize,
                        )
                        .wrapping_offset(-(WILDCOPY_OVERLENGTH as isize));
                    (*dctx).litBufferEnd = (*dctx).litBuffer
                        .wrapping_offset(litSize as isize)
                        .wrapping_offset(
                            -(BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize),
                        ) as *const u8;
                }
            } else {
                // initially this will be stored entirely in dst during huffman decoding, it will partially be shifted to litExtraBuffer after
                unsafe {
                    (*dctx).litBuffer = (dst as *mut u8)
                        .wrapping_offset(expectedWriteSize as isize)
                        .wrapping_offset(-(litSize as isize));
                    (*dctx).litBufferEnd = (dst as *mut u8)
                        .wrapping_offset(expectedWriteSize as isize) as *const u8;
                }
            }
            unsafe {
                (*dctx).litBufferLocation = ZSTD_split;
            }
            0i32;
        }
    }
}

// ZSTD_decodeLiteralsBlock() :
// Where it is possible to do so without being stomped by the output during decompression, the literals block will be stored
// in the dstBuffer.  If there is room to do so, it will be stored in full in the excess dst space after where the current
// block will be output.  Otherwise it will be stored at the end of the current dst blockspace, with a small portion being
// stored in dctx->litExtraBuffer to help keep it "ahead" of the current output write.
//
// @return : nb of bytes read from src (< srcSize )
//  note : symbol not declared but exposed for fullbench
/// # Arguments
///
/// * `srcSize` - note : srcSize < BLOCKSIZE
fn ZSTD_decodeLiteralsBlock(
    dctx: *mut ZSTD_DCtx_s,
    src: *const (),
    srcSize: u64,
    dst: *mut (),
    dstCapacity: u64,
    streaming: u32,
) -> u64 {
    DEBUGLOG!();
    RETURN_ERROR_IF!(srcSize < (MIN_CBLOCK_SIZE!() as u64), c"".as_ptr() as *mut u8);
    let istart: *const u8 = src as *const u8;
    let litEncType: u32 = (((unsafe { *istart.wrapping_offset(0 as isize) as i32 }) & 3)
        as u32) as u32;
    let blockSizeMax: u64 = ZSTD_blockSizeMax(dctx as *const ZSTD_DCtx_s);
    match litEncType {
        set_repeat => {
            DEBUGLOG!();
            RETURN_ERROR_IF__4!(
                (unsafe { (*dctx).litEntropy }) == 0,
                c"".as_ptr() as *mut u8
            );
            RETURN_ERROR_IF!(
                srcSize < 5,
                c"srcSize >= MIN_CBLOCK_SIZE == 2; here we need up to 5 for case 3"
                    .as_ptr() as *mut u8
            );
            let mut lhSize: u64 = 0;
            let mut litSize: u64 = 0;
            let mut litCSize: u64 = 0;
            let mut singleStream: bool = false;
            let lhlCode: u32 = ((unsafe { *istart.wrapping_offset(0 as isize) as i32 })
                >> 2i32 & 3) as u32;
            let lhc: u32 = MEM_readLE32(istart as *const ());
            let mut hufSuccess: u64 = 0;
            let expectedWriteSize: u64 = MIN!(blockSizeMax, dstCapacity);
            let flags: i32 = 0
                | ((ZSTD_DCtx_get_bmi2(dctx as *const ZSTD_DCtx_s) != 0) as i32)
                | if (unsafe { (*dctx).disableHufAsm }) != 0 {
                    HUF_flags_disableAsm as i32
                } else {
                    0
                };
            match lhlCode {
                2 => {
                    lhSize = 4; // 2 - 2 - 14 - 14
                    litSize = (lhc >> 4i32 & 0x3fff) as u64;
                    litCSize = (lhc >> 18i32) as u64;
                }
                3 => {
                    lhSize = 5; // 2 - 2 - 18 - 18
                    litSize = (lhc >> 4i32 & 0x3ffff) as u64;
                    litCSize = ((lhc >> 22i32) as u64)
                        .wrapping_add(
                            (unsafe { *istart.wrapping_offset(4 as isize) as u64 })
                                << 10i32,
                        );
                }
                _ => {
                    singleStream = lhlCode
                        == 0; // note : default is impossible, since lhlCode into [0..3]
                    // 2 - 2 - 10 - 10
                    lhSize = 3;
                    litSize = (lhc >> 4i32 & 0x3ff) as u64;
                    litCSize = (lhc >> 14i32 & 0x3ff) as u64;
                }
            }
            RETURN_ERROR_IF__2!(
                litSize > 0 && ::slate_support::opaque_is_null(dst),
                c"NULL not handled".as_ptr() as *mut u8
            );
            RETURN_ERROR_IF!(litSize > blockSizeMax, c"".as_ptr() as *mut u8);
            if !singleStream {
                RETURN_ERROR_IF__11!(
                    litSize < (MIN_LITERALS_FOR_4_STREAMS as u64),
                    c"Not enough literals (%zu) for the 4-streams mode (min %u)".as_ptr()
                        as *mut u8,
                    litSize,
                    MIN_LITERALS_FOR_4_STREAMS
                );
            }
            RETURN_ERROR_IF!(
                litCSize.wrapping_add(lhSize) > srcSize,
                c"".as_ptr() as *mut u8
            );
            RETURN_ERROR_IF__2!(expectedWriteSize < litSize, c"".as_ptr() as *mut u8);
            ZSTD_allocateLiteralsBuffer(
                dctx,
                dst,
                dstCapacity,
                litSize,
                streaming,
                expectedWriteSize,
                0u32,
            );
            // prefetch huffman table if cold
            if (unsafe { (*dctx).ddictIsCold }) != 0 && litSize > 768 {
                // heuristic
                unsafe {
                    PREFETCH_AREA!(
                        (*dctx).HUFptr,
                        core::mem::size_of::<[u32; 4097]>() as u64
                    );
                }
            }
            if litEncType == set_repeat {
                if singleStream {
                    hufSuccess = unsafe {
                        HUF_decompress1X_usingDTable(
                            (*dctx).litBuffer as *mut (),
                            litSize,
                            istart.wrapping_offset(lhSize as isize) as *const (),
                            litCSize,
                            (*dctx).HUFptr,
                            flags,
                        )
                    };
                } else {
                    0i32;
                    hufSuccess = unsafe {
                        HUF_decompress4X_usingDTable(
                            (*dctx).litBuffer as *mut (),
                            litSize,
                            istart.wrapping_offset(lhSize as isize) as *const (),
                            litCSize,
                            (*dctx).HUFptr,
                            flags,
                        )
                    };
                }
            } else {
                if singleStream {
                    hufSuccess = unsafe {
                        HUF_decompress1X1_DCtx_wksp(
                            (*dctx).entropy.hufTable.as_mut_ptr(),
                            (*dctx).litBuffer as *mut (),
                            litSize,
                            istart.wrapping_offset(lhSize as isize) as *const (),
                            litCSize,
                            (*dctx).workspace.as_mut_ptr() as *mut (),
                            core::mem::size_of::<[u32; 640]>() as u64,
                            flags,
                        )
                    };
                } else {
                    hufSuccess = unsafe {
                        HUF_decompress4X_hufOnly_wksp(
                            (*dctx).entropy.hufTable.as_mut_ptr(),
                            (*dctx).litBuffer as *mut (),
                            litSize,
                            istart.wrapping_offset(lhSize as isize) as *const (),
                            litCSize,
                            (*dctx).workspace.as_mut_ptr() as *mut (),
                            core::mem::size_of::<[u32; 640]>() as u64,
                            flags,
                        )
                    };
                }
            }
            if (unsafe { (*dctx).litBufferLocation }) == ZSTD_split {
                0i32;
                unsafe {
                    ZSTD_memcpy__4!(
                        (*dctx).litExtraBuffer.as_mut_ptr(),
                        (*dctx).litBufferEnd
                            .wrapping_offset(
                                -(BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize),
                            ),
                        BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32)
                    );
                    ZSTD_memmove!(
                        (*dctx).litBuffer
                            .wrapping_offset(
                                BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize,
                            )
                            .wrapping_offset(-(WILDCOPY_OVERLENGTH as isize)),
                        (*dctx).litBuffer,
                        litSize
                            .wrapping_sub(
                                BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as u64,
                            )
                    );
                    (*dctx).litBuffer = (*dctx).litBuffer
                        .wrapping_offset(
                            BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32)
                                .wrapping_sub(WILDCOPY_OVERLENGTH) as isize,
                        );
                    (*dctx).litBufferEnd = (*dctx).litBufferEnd
                        .wrapping_offset(-(WILDCOPY_OVERLENGTH as isize));
                }
                0i32;
            }
            RETURN_ERROR_IF!(ERR_isError(hufSuccess) != 0, c"".as_ptr() as *mut u8);
            unsafe {
                (*dctx).litPtr = (*dctx).litBuffer as *const u8;
                (*dctx).litSize = litSize;
                (*dctx).litEntropy = 1;
            }
            if litEncType == set_compressed {
                unsafe {
                    (*dctx).HUFptr = (*dctx).entropy.hufTable.as_mut_ptr() as *const u32;
                }
            }
            return litCSize.wrapping_add(lhSize);
        }
        set_compressed => {
            RETURN_ERROR_IF!(
                srcSize < 5,
                c"srcSize >= MIN_CBLOCK_SIZE == 2; here we need up to 5 for case 3"
                    .as_ptr() as *mut u8
            );
            let mut lhSize: u64 = 0;
            let mut litSize: u64 = 0;
            let mut litCSize: u64 = 0;
            let mut singleStream: bool = false;
            let lhlCode: u32 = ((unsafe { *istart.wrapping_offset(0 as isize) as i32 })
                >> 2i32 & 3) as u32;
            let lhc: u32 = MEM_readLE32(istart as *const ());
            let mut hufSuccess: u64 = 0;
            let expectedWriteSize: u64 = MIN!(blockSizeMax, dstCapacity);
            let flags: i32 = 0
                | ((ZSTD_DCtx_get_bmi2(dctx as *const ZSTD_DCtx_s) != 0) as i32)
                | if (unsafe { (*dctx).disableHufAsm }) != 0 {
                    HUF_flags_disableAsm as i32
                } else {
                    0
                };
            match lhlCode {
                2 => {
                    lhSize = 4; // 2 - 2 - 14 - 14
                    litSize = (lhc >> 4i32 & 0x3fff) as u64;
                    litCSize = (lhc >> 18i32) as u64;
                }
                3 => {
                    lhSize = 5; // 2 - 2 - 18 - 18
                    litSize = (lhc >> 4i32 & 0x3ffff) as u64;
                    litCSize = ((lhc >> 22i32) as u64)
                        .wrapping_add(
                            (unsafe { *istart.wrapping_offset(4 as isize) as u64 })
                                << 10i32,
                        );
                }
                _ => {
                    singleStream = lhlCode
                        == 0; // note : default is impossible, since lhlCode into [0..3]
                    // 2 - 2 - 10 - 10
                    lhSize = 3;
                    litSize = (lhc >> 4i32 & 0x3ff) as u64;
                    litCSize = (lhc >> 14i32 & 0x3ff) as u64;
                }
            }
            RETURN_ERROR_IF__2!(
                litSize > 0 && ::slate_support::opaque_is_null(dst),
                c"NULL not handled".as_ptr() as *mut u8
            );
            RETURN_ERROR_IF!(litSize > blockSizeMax, c"".as_ptr() as *mut u8);
            if !singleStream {
                RETURN_ERROR_IF__11!(
                    litSize < (MIN_LITERALS_FOR_4_STREAMS as u64),
                    c"Not enough literals (%zu) for the 4-streams mode (min %u)".as_ptr()
                        as *mut u8,
                    litSize,
                    MIN_LITERALS_FOR_4_STREAMS
                );
            }
            RETURN_ERROR_IF!(
                litCSize.wrapping_add(lhSize) > srcSize,
                c"".as_ptr() as *mut u8
            );
            RETURN_ERROR_IF__2!(expectedWriteSize < litSize, c"".as_ptr() as *mut u8);
            ZSTD_allocateLiteralsBuffer(
                dctx,
                dst,
                dstCapacity,
                litSize,
                streaming,
                expectedWriteSize,
                0u32,
            );
            // prefetch huffman table if cold
            if (unsafe { (*dctx).ddictIsCold }) != 0 && litSize > 768 {
                // heuristic
                unsafe {
                    PREFETCH_AREA!(
                        (*dctx).HUFptr,
                        core::mem::size_of::<[u32; 4097]>() as u64
                    );
                }
            }
            if litEncType == set_repeat {
                if singleStream {
                    hufSuccess = unsafe {
                        HUF_decompress1X_usingDTable(
                            (*dctx).litBuffer as *mut (),
                            litSize,
                            istart.wrapping_offset(lhSize as isize) as *const (),
                            litCSize,
                            (*dctx).HUFptr,
                            flags,
                        )
                    };
                } else {
                    0i32;
                    hufSuccess = unsafe {
                        HUF_decompress4X_usingDTable(
                            (*dctx).litBuffer as *mut (),
                            litSize,
                            istart.wrapping_offset(lhSize as isize) as *const (),
                            litCSize,
                            (*dctx).HUFptr,
                            flags,
                        )
                    };
                }
            } else {
                if singleStream {
                    hufSuccess = unsafe {
                        HUF_decompress1X1_DCtx_wksp(
                            (*dctx).entropy.hufTable.as_mut_ptr(),
                            (*dctx).litBuffer as *mut (),
                            litSize,
                            istart.wrapping_offset(lhSize as isize) as *const (),
                            litCSize,
                            (*dctx).workspace.as_mut_ptr() as *mut (),
                            core::mem::size_of::<[u32; 640]>() as u64,
                            flags,
                        )
                    };
                } else {
                    hufSuccess = unsafe {
                        HUF_decompress4X_hufOnly_wksp(
                            (*dctx).entropy.hufTable.as_mut_ptr(),
                            (*dctx).litBuffer as *mut (),
                            litSize,
                            istart.wrapping_offset(lhSize as isize) as *const (),
                            litCSize,
                            (*dctx).workspace.as_mut_ptr() as *mut (),
                            core::mem::size_of::<[u32; 640]>() as u64,
                            flags,
                        )
                    };
                }
            }
            if (unsafe { (*dctx).litBufferLocation }) == ZSTD_split {
                0i32;
                unsafe {
                    ZSTD_memcpy__4!(
                        (*dctx).litExtraBuffer.as_mut_ptr(),
                        (*dctx).litBufferEnd
                            .wrapping_offset(
                                -(BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize),
                            ),
                        BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32)
                    );
                    ZSTD_memmove!(
                        (*dctx).litBuffer
                            .wrapping_offset(
                                BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize,
                            )
                            .wrapping_offset(-(WILDCOPY_OVERLENGTH as isize)),
                        (*dctx).litBuffer,
                        litSize
                            .wrapping_sub(
                                BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as u64,
                            )
                    );
                    (*dctx).litBuffer = (*dctx).litBuffer
                        .wrapping_offset(
                            BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32)
                                .wrapping_sub(WILDCOPY_OVERLENGTH) as isize,
                        );
                    (*dctx).litBufferEnd = (*dctx).litBufferEnd
                        .wrapping_offset(-(WILDCOPY_OVERLENGTH as isize));
                }
                0i32;
            }
            RETURN_ERROR_IF!(ERR_isError(hufSuccess) != 0, c"".as_ptr() as *mut u8);
            unsafe {
                (*dctx).litPtr = (*dctx).litBuffer as *const u8;
                (*dctx).litSize = litSize;
                (*dctx).litEntropy = 1;
            }
            if litEncType == set_compressed {
                unsafe {
                    (*dctx).HUFptr = (*dctx).entropy.hufTable.as_mut_ptr() as *const u32;
                }
            }
            return litCSize.wrapping_add(lhSize);
        }
        set_basic => {
            let mut litSize: u64 = 0;
            let mut lhSize: u64 = 0;
            let lhlCode: u32 = ((unsafe { *istart.wrapping_offset(0 as isize) as i32 })
                >> 2i32 & 3) as u32;
            let expectedWriteSize: u64 = MIN!(blockSizeMax, dstCapacity);
            match lhlCode {
                1 => {
                    lhSize = 2;
                    litSize = ((MEM_readLE16(istart as *const ()) as i32) >> 4i32)
                        as u64;
                }
                3 => {
                    lhSize = 3;
                    RETURN_ERROR_IF!(
                        srcSize < 3,
                        c"srcSize >= MIN_CBLOCK_SIZE == 2; here we need lhSize = 3"
                            .as_ptr() as *mut u8
                    );
                    litSize = (MEM_readLE24(istart as *const ()) >> 4i32) as u64;
                }
                _ => {
                    lhSize = 1; // note : default is impossible, since lhlCode into [0..3]
                    litSize = ((unsafe { *istart.wrapping_offset(0 as isize) as i32 })
                        >> 3i32) as u64;
                }
            }
            RETURN_ERROR_IF__2!(
                litSize > 0 && ::slate_support::opaque_is_null(dst),
                c"NULL not handled".as_ptr() as *mut u8
            );
            RETURN_ERROR_IF!(litSize > blockSizeMax, c"".as_ptr() as *mut u8);
            RETURN_ERROR_IF__2!(expectedWriteSize < litSize, c"".as_ptr() as *mut u8);
            ZSTD_allocateLiteralsBuffer(
                dctx,
                dst,
                dstCapacity,
                litSize,
                streaming,
                expectedWriteSize,
                1u32,
            );
            if lhSize.wrapping_add(litSize).wrapping_add(WILDCOPY_OVERLENGTH as u64)
                > srcSize {
                // risk reading beyond src buffer with wildcopy
                RETURN_ERROR_IF!(
                    litSize.wrapping_add(lhSize) > srcSize,
                    c"".as_ptr() as *mut u8
                );
                if (unsafe { (*dctx).litBufferLocation }) == ZSTD_split {
                    unsafe {
                        ZSTD_memcpy!(
                            (*dctx).litBuffer,
                            istart.wrapping_offset(lhSize as isize),
                            litSize
                                .wrapping_sub(
                                    BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as u64,
                                )
                        );
                        ZSTD_memcpy__4!(
                            (*dctx).litExtraBuffer.as_mut_ptr(),
                            istart
                                .wrapping_offset(lhSize as isize)
                                .wrapping_offset(litSize as isize)
                                .wrapping_offset(
                                    -(BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize),
                                ),
                            BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32)
                        );
                    }
                } else {
                    unsafe {
                        ZSTD_memcpy!(
                            (*dctx).litBuffer,
                            istart.wrapping_offset(lhSize as isize),
                            litSize
                        );
                    }
                }
                unsafe {
                    (*dctx).litPtr = (*dctx).litBuffer as *const u8;
                    (*dctx).litSize = litSize;
                }
                return lhSize.wrapping_add(litSize);
            }
            // direct reference into compressed stream
            unsafe {
                (*dctx).litPtr = istart.wrapping_offset(lhSize as isize);
                (*dctx).litSize = litSize;
                (*dctx).litBufferEnd = (*dctx).litPtr.wrapping_offset(litSize as isize);
                (*dctx).litBufferLocation = ZSTD_not_in_dst;
            }
            return lhSize.wrapping_add(litSize);
        }
        set_rle => {
            let lhlCode: u32 = ((unsafe { *istart.wrapping_offset(0 as isize) as i32 })
                >> 2i32 & 3) as u32;
            let mut litSize: u64 = 0;
            let mut lhSize: u64 = 0;
            let expectedWriteSize: u64 = MIN!(blockSizeMax, dstCapacity);
            match lhlCode {
                1 => {
                    lhSize = 2;
                    RETURN_ERROR_IF!(
                        srcSize < 3,
                        c"srcSize >= MIN_CBLOCK_SIZE == 2; here we need lhSize+1 = 3"
                            .as_ptr() as *mut u8
                    );
                    litSize = ((MEM_readLE16(istart as *const ()) as i32) >> 4i32)
                        as u64;
                }
                3 => {
                    lhSize = 3;
                    RETURN_ERROR_IF!(
                        srcSize < 4,
                        c"srcSize >= MIN_CBLOCK_SIZE == 2; here we need lhSize+1 = 4"
                            .as_ptr() as *mut u8
                    );
                    litSize = (MEM_readLE24(istart as *const ()) >> 4i32) as u64;
                }
                _ => {
                    lhSize = 1; // note : default is impossible, since lhlCode into [0..3]
                    litSize = ((unsafe { *istart.wrapping_offset(0 as isize) as i32 })
                        >> 3i32) as u64;
                }
            }
            RETURN_ERROR_IF__2!(
                litSize > 0 && ::slate_support::opaque_is_null(dst),
                c"NULL not handled".as_ptr() as *mut u8
            );
            RETURN_ERROR_IF!(litSize > blockSizeMax, c"".as_ptr() as *mut u8);
            RETURN_ERROR_IF__2!(expectedWriteSize < litSize, c"".as_ptr() as *mut u8);
            ZSTD_allocateLiteralsBuffer(
                dctx,
                dst,
                dstCapacity,
                litSize,
                streaming,
                expectedWriteSize,
                1u32,
            );
            if (unsafe { (*dctx).litBufferLocation }) == ZSTD_split {
                unsafe {
                    ZSTD_memset__3!(
                        (*dctx).litBuffer,
                        *istart.wrapping_offset(lhSize as isize),
                        litSize
                            .wrapping_sub(
                                BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as u64,
                            )
                    );
                    ZSTD_memset__4!(
                        (*dctx).litExtraBuffer.as_mut_ptr(),
                        *istart.wrapping_offset(lhSize as isize),
                        BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32)
                    );
                }
            } else {
                unsafe {
                    ZSTD_memset__3!(
                        (*dctx).litBuffer,
                        *istart.wrapping_offset(lhSize as isize),
                        litSize
                    );
                }
            }
            unsafe {
                (*dctx).litPtr = (*dctx).litBuffer as *const u8;
                (*dctx).litSize = litSize;
            }
            return lhSize.wrapping_add(1);
        }
        _ => {
            RETURN_ERROR__3!(c"impossible".as_ptr() as *mut u8);
        }
    }
    unsafe { core::mem::zeroed() }
}

/// Hidden declaration for fullbench
#[unsafe(no_mangle)]
extern "C" fn ZSTD_decodeLiteralsBlock_wrapper(
    dctx: *mut ZSTD_DCtx_s,
    src: *const (),
    srcSize: u64,
    dst: *mut (),
    dstCapacity: u64,
) -> u64 {
    unsafe {
        (*dctx).isFrameDecompression = 0;
    }
    ZSTD_decodeLiteralsBlock(dctx, src, srcSize, dst, dstCapacity, not_streaming)
}

// Default FSE distribution tables.
// These are pre-calculated FSE decoding tables using default distributions as defined in specification :
// https://github.com/facebook/zstd/blob/release/doc/zstd_compression_format.md#default-distributions
// They were generated programmatically with following method :
// - start from default distributions, present in /lib/common/zstd_internal.h
// - generate tables normally, using ZSTD_buildFSETable()
// - printout the content of tables
// - prettify output, report below, test with fuzzer to ensure it's correct
/// Default FSE distribution table for Literal Lengths
/// header : fastMode, tableLog
/// nextState, nbAddBits, nbBits, baseVal
/// LL_defaultDTable
static LL_defaultDTable: __SlateAlign16<[__SlateRecord_zstd_decompress_internal_h_68; 65]> = __SlateAlign16(
    [
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 1u16,
            nbAdditionalBits: 1u8,
            nbBits: 1u8,
            baseValue: 6u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 0u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 16u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 0u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 1u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 3u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 4u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 6u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 7u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 9u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 10u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 12u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 14u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 1u8,
            nbBits: 5u8,
            baseValue: 16u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 1u8,
            nbBits: 5u8,
            baseValue: 20u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 1u8,
            nbBits: 5u8,
            baseValue: 22u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 2u8,
            nbBits: 5u8,
            baseValue: 28u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 3u8,
            nbBits: 5u8,
            baseValue: 32u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 4u8,
            nbBits: 5u8,
            baseValue: 48u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 6u8,
            nbBits: 5u8,
            baseValue: 64u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 7u8,
            nbBits: 5u8,
            baseValue: 128u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 8u8,
            nbBits: 6u8,
            baseValue: 256u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 10u8,
            nbBits: 6u8,
            baseValue: 1024u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 12u8,
            nbBits: 6u8,
            baseValue: 4096u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 0u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 1u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 2u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 4u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 5u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 7u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 8u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 10u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 11u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 13u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 1u8,
            nbBits: 5u8,
            baseValue: 16u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 1u8,
            nbBits: 5u8,
            baseValue: 18u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 1u8,
            nbBits: 5u8,
            baseValue: 22u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 2u8,
            nbBits: 5u8,
            baseValue: 24u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 3u8,
            nbBits: 5u8,
            baseValue: 32u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 3u8,
            nbBits: 5u8,
            baseValue: 40u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 6u8,
            nbBits: 4u8,
            baseValue: 64u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 16u16,
            nbAdditionalBits: 6u8,
            nbBits: 4u8,
            baseValue: 64u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 7u8,
            nbBits: 5u8,
            baseValue: 128u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 9u8,
            nbBits: 6u8,
            baseValue: 512u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 11u8,
            nbBits: 6u8,
            baseValue: 2048u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 48u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 0u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 16u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 1u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 2u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 3u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 5u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 6u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 8u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 9u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 11u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 12u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 15u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 1u8,
            nbBits: 5u8,
            baseValue: 18u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 1u8,
            nbBits: 5u8,
            baseValue: 20u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 2u8,
            nbBits: 5u8,
            baseValue: 24u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 2u8,
            nbBits: 5u8,
            baseValue: 28u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 3u8,
            nbBits: 5u8,
            baseValue: 40u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 4u8,
            nbBits: 5u8,
            baseValue: 48u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 16u8,
            nbBits: 6u8,
            baseValue: 65536u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 15u8,
            nbBits: 6u8,
            baseValue: 32768u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 14u8,
            nbBits: 6u8,
            baseValue: 16384u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 13u8,
            nbBits: 6u8,
            baseValue: 8192u32,
        },
    ],
);

/// Default FSE distribution table for Offset Codes
/// header : fastMode, tableLog
/// nextState, nbAddBits, nbBits, baseVal
/// OF_defaultDTable
static OF_defaultDTable: __SlateAlign16<[__SlateRecord_zstd_decompress_internal_h_68; 33]> = __SlateAlign16(
    [
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 1u16,
            nbAdditionalBits: 1u8,
            nbBits: 1u8,
            baseValue: 5u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 0u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 6u8,
            nbBits: 4u8,
            baseValue: 61u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 9u8,
            nbBits: 5u8,
            baseValue: 509u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 15u8,
            nbBits: 5u8,
            baseValue: 32765u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 21u8,
            nbBits: 5u8,
            baseValue: 2097149u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 3u8,
            nbBits: 5u8,
            baseValue: 5u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 7u8,
            nbBits: 4u8,
            baseValue: 125u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 12u8,
            nbBits: 5u8,
            baseValue: 4093u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 18u8,
            nbBits: 5u8,
            baseValue: 262141u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 23u8,
            nbBits: 5u8,
            baseValue: 8388605u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 5u8,
            nbBits: 5u8,
            baseValue: 29u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 8u8,
            nbBits: 4u8,
            baseValue: 253u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 14u8,
            nbBits: 5u8,
            baseValue: 16381u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 20u8,
            nbBits: 5u8,
            baseValue: 1048573u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 2u8,
            nbBits: 5u8,
            baseValue: 1u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 16u16,
            nbAdditionalBits: 7u8,
            nbBits: 4u8,
            baseValue: 125u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 11u8,
            nbBits: 5u8,
            baseValue: 2045u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 17u8,
            nbBits: 5u8,
            baseValue: 131069u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 22u8,
            nbBits: 5u8,
            baseValue: 4194301u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 4u8,
            nbBits: 5u8,
            baseValue: 13u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 16u16,
            nbAdditionalBits: 8u8,
            nbBits: 4u8,
            baseValue: 253u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 13u8,
            nbBits: 5u8,
            baseValue: 8189u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 19u8,
            nbBits: 5u8,
            baseValue: 524285u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 1u8,
            nbBits: 5u8,
            baseValue: 1u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 16u16,
            nbAdditionalBits: 6u8,
            nbBits: 4u8,
            baseValue: 61u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 10u8,
            nbBits: 5u8,
            baseValue: 1021u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 16u8,
            nbBits: 5u8,
            baseValue: 65533u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 28u8,
            nbBits: 5u8,
            baseValue: 268435453u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 27u8,
            nbBits: 5u8,
            baseValue: 134217725u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 26u8,
            nbBits: 5u8,
            baseValue: 67108861u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 25u8,
            nbBits: 5u8,
            baseValue: 33554429u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 24u8,
            nbBits: 5u8,
            baseValue: 16777213u32,
        },
    ],
);

/// Default FSE distribution table for Match Lengths
/// header : fastMode, tableLog
/// nextState, nbAddBits, nbBits, baseVal
/// ML_defaultDTable
static ML_defaultDTable: __SlateAlign16<[__SlateRecord_zstd_decompress_internal_h_68; 65]> = __SlateAlign16(
    [
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 1u16,
            nbAdditionalBits: 1u8,
            nbBits: 1u8,
            baseValue: 6u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 3u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 4u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 5u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 6u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 8u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 9u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 11u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 13u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 16u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 19u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 22u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 25u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 28u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 31u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 34u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 1u8,
            nbBits: 6u8,
            baseValue: 37u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 1u8,
            nbBits: 6u8,
            baseValue: 41u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 2u8,
            nbBits: 6u8,
            baseValue: 47u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 3u8,
            nbBits: 6u8,
            baseValue: 59u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 4u8,
            nbBits: 6u8,
            baseValue: 83u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 7u8,
            nbBits: 6u8,
            baseValue: 131u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 9u8,
            nbBits: 6u8,
            baseValue: 515u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 16u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 4u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 5u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 6u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 7u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 9u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 10u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 12u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 15u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 18u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 21u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 24u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 27u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 30u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 33u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 1u8,
            nbBits: 6u8,
            baseValue: 35u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 1u8,
            nbBits: 6u8,
            baseValue: 39u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 2u8,
            nbBits: 6u8,
            baseValue: 43u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 3u8,
            nbBits: 6u8,
            baseValue: 51u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 4u8,
            nbBits: 6u8,
            baseValue: 67u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 5u8,
            nbBits: 6u8,
            baseValue: 99u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 8u8,
            nbBits: 6u8,
            baseValue: 259u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 4u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 48u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 4u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 16u16,
            nbAdditionalBits: 0u8,
            nbBits: 4u8,
            baseValue: 5u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 7u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 8u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 10u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 32u16,
            nbAdditionalBits: 0u8,
            nbBits: 5u8,
            baseValue: 11u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 14u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 17u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 20u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 23u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 26u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 29u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 0u8,
            nbBits: 6u8,
            baseValue: 32u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 16u8,
            nbBits: 6u8,
            baseValue: 65539u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 15u8,
            nbBits: 6u8,
            baseValue: 32771u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 14u8,
            nbBits: 6u8,
            baseValue: 16387u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 13u8,
            nbBits: 6u8,
            baseValue: 8195u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 12u8,
            nbBits: 6u8,
            baseValue: 4099u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 11u8,
            nbBits: 6u8,
            baseValue: 2051u32,
        },
        __SlateRecord_zstd_decompress_internal_h_68 {
            nextState: 0u16,
            nbAdditionalBits: 10u8,
            nbBits: 6u8,
            baseValue: 1027u32,
        },
    ],
);

fn ZSTD_buildSeqTable_rle(
    dt: *mut __SlateRecord_zstd_decompress_internal_h_68,
    baseValue: u32,
    nbAddBits: u8,
) {
    let ptr: *mut () = dt as *mut ();
    let DTableH: *mut __SlateRecord_zstd_decompress_internal_h_63 = ptr
        as *mut __SlateRecord_zstd_decompress_internal_h_63;
    let cell: *mut __SlateRecord_zstd_decompress_internal_h_68 = dt
        .wrapping_offset(1 as isize);
    unsafe {
        (*DTableH).tableLog = 0;
        (*DTableH).fastMode = 0;
        (*cell).nbBits = 0;
        (*cell).nextState = 0;
    }
    0i32;
    unsafe {
        (*cell).nbAdditionalBits = nbAddBits;
        (*cell).baseValue = baseValue;
    }
}

/// ZSTD_buildFSETable() :
/// generate FSE decoding table for one symbol (ll, ml or off)
/// cannot fail if input is valid =>
/// all inputs are presumed validated at this stage
#[inline(always)]
fn ZSTD_buildFSETable_body(
    dt: *mut __SlateRecord_zstd_decompress_internal_h_68,
    normalizedCounter: *const i16,
    maxSymbolValue: u32,
    baseValue: *const u32,
    nbAdditionalBits: *const u8,
    tableLog: u32,
    wksp: *mut (),
    wkspSize: u64,
) {
    let tableDecode: *mut __SlateRecord_zstd_decompress_internal_h_68 = dt
        .wrapping_offset(1 as isize);
    let maxSV1: u32 = maxSymbolValue.wrapping_add(1);
    let tableSize: u32 = (1i32 << tableLog) as u32;
    let symbolNext: *mut u16 = wksp as *mut u16;
    let spread: *mut u8 = symbolNext
        .wrapping_offset(MAX!(35i32, 52i32) as isize)
        .wrapping_offset(1 as isize) as *mut u8;
    let mut highThreshold: u32 = tableSize.wrapping_sub(1);
    // Sanity Checks
    0i32;
    0i32;
    0i32;
    wkspSize;
    // Init, lay down lowprob symbols
    let mut DTableH: __SlateRecord_zstd_decompress_internal_h_63 = __SlateRecord_zstd_decompress_internal_h_63::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(DTableH) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize) };
    }
    DTableH.tableLog = tableLog;
    DTableH.fastMode = 1;
    let largeLimit: i16 = (1i32 << tableLog.wrapping_sub(1)) as i16;
    for s in 0..maxSV1 {
        if (unsafe { *normalizedCounter.wrapping_offset(s as isize) as i32 }) == -1 {
            let __v0: u32 = highThreshold;
            highThreshold = __v0.wrapping_sub(1);
            unsafe {
                (*tableDecode.wrapping_offset(__v0 as isize)).baseValue = s;
                *symbolNext.wrapping_offset(s as isize) = 1;
            }
        } else {
            if (unsafe { *normalizedCounter.wrapping_offset(s as isize) as i32 })
                >= (largeLimit as i32) {
                DTableH.fastMode = 0;
            }
            0i32;
            unsafe {
                *symbolNext.wrapping_offset(s as isize) = *normalizedCounter
                    .wrapping_offset(s as isize) as u16;
            }
        }
    }
    ZSTD_memcpy!(
        dt,
        core::ptr::addr_of_mut!(DTableH),
        core::mem::size_of::<__SlateRecord_zstd_decompress_internal_h_63>() as u64
    );
    // Spread symbols
    0i32;
    // Specialized symbol spreading for the case when there are
    // no low probability (-1 count) symbols. When compressing
    // small blocks we avoid low probability symbols to hit this
    // case, since header decoding speed matters more.
    if highThreshold == tableSize.wrapping_sub(1) {
        let tableMask: u64 = tableSize.wrapping_sub(1) as u64;
        let step: u64 = FSE_TABLESTEP!(tableSize) as u64;
        // First lay down the symbols in order.
        // We use a uint64_t to lay down 8 bytes at a time. This reduces branch
        // misses since small blocks generally have small table logs, so nearly
        // all symbols have counts <= 8. We ensure we have 8 bytes at the end of
        // our buffer to handle the over-write.
        let add: u64 = 0x0101010101010101;
        let mut pos: u64 = 0;
        let mut sv: u64 = 0;
        let mut s: u32 = 0;
        s = 0;
        while s < maxSV1 {
            let mut i: i32 = 0;
            let n: i32 = unsafe {
                *normalizedCounter.wrapping_offset(s as isize) as i32
            };
            MEM_write64(spread.wrapping_offset(pos as isize) as *mut (), sv);
            i = 8;
            while i < n {
                MEM_write64(
                    spread.wrapping_offset(pos as isize).wrapping_offset(i as isize)
                        as *mut (),
                    sv,
                );
                i = i.wrapping_add(8);
            }
            0i32;
            pos = pos.wrapping_add(n as u64);
            s = s.wrapping_add(1);
            sv = sv.wrapping_add(add);
        }
        // Now we spread those positions across the table.
        // The benefit of doing it in two stages is that we avoid the
        // variable size inner loop, which caused lots of branch misses.
        // Now we can run through all the positions without any branch misses.
        // We unroll the loop twice, since that is what empirically worked best.
        let mut position: u64 = 0;
        let mut s: u64 = 0;
        let unroll: u64 = 2;
        0i32; // FSE_MIN_TABLELOG is 5
        s = 0;
        while s < (tableSize as u64) {
            for u in 0..unroll {
                let uPosition: u64 = position.wrapping_add(u.wrapping_mul(step))
                    & tableMask;
                unsafe {
                    (*tableDecode.wrapping_offset(uPosition as isize)).baseValue = *spread
                        .wrapping_offset(s.wrapping_add(u) as isize) as u32;
                }
            }
            position = position.wrapping_add(unroll.wrapping_mul(step)) & tableMask;
            s = s.wrapping_add(unroll);
        }
        0i32;
    } else {
        let tableMask: u32 = tableSize.wrapping_sub(1);
        let step: u32 = FSE_TABLESTEP!(tableSize);
        let mut position: u32 = 0;
        for s in 0..maxSV1 {
            let n: i32 = unsafe {
                *normalizedCounter.wrapping_offset(s as isize) as i32
            };
            for i in 0..n {
                unsafe {
                    (*tableDecode.wrapping_offset(position as isize)).baseValue = s;
                }
                position = position.wrapping_add(step) & tableMask;
                while UNLIKELY!(position > highThreshold) != 0 {
                    position = position.wrapping_add(step) & tableMask;
                } // lowprob area
            }
        }
        0i32; // position must reach all cells once, otherwise normalizedCounter is incorrect
    }
    // Build Decoding table
    for u in 0..tableSize {
        let symbol: u32 = unsafe {
            (*tableDecode.wrapping_offset(u as isize)).baseValue
        };
        let __v9: *mut u16 = symbolNext.wrapping_offset(symbol as isize);
        let __v10: u16 = unsafe { *__v9 };
        unsafe {
            *__v9 = (__v10 as i32).wrapping_add(1) as u16;
        }
        let nextState: u32 = __v10 as u32;
        unsafe {
            (*tableDecode.wrapping_offset(u as isize)).nbBits = tableLog
                .wrapping_sub(ZSTD_highbit32(nextState)) as u8;
            (*tableDecode.wrapping_offset(u as isize)).nextState = (nextState
                    << ((*tableDecode.wrapping_offset(u as isize)).nbBits as i32))
                .wrapping_sub(tableSize) as u16;
        }
        0i32;
        unsafe {
            (*tableDecode.wrapping_offset(u as isize)).nbAdditionalBits = *nbAdditionalBits
                .wrapping_offset(symbol as isize);
            (*tableDecode.wrapping_offset(u as isize)).baseValue = *baseValue
                .wrapping_offset(symbol as isize);
        }
    }
}

/// Avoids the FORCE_INLINE of the _body() function.
fn ZSTD_buildFSETable_body_default(
    dt: *mut __SlateRecord_zstd_decompress_internal_h_68,
    normalizedCounter: *const i16,
    maxSymbolValue: u32,
    baseValue: *const u32,
    nbAdditionalBits: *const u8,
    tableLog: u32,
    wksp: *mut (),
    wkspSize: u64,
) {
    ZSTD_buildFSETable_body(
        dt,
        normalizedCounter,
        maxSymbolValue,
        baseValue,
        nbAdditionalBits,
        tableLog,
        wksp,
        wkspSize,
    );
}

#[target_feature(enable = "lzcnt,bmi1,bmi2")]
unsafe fn ZSTD_buildFSETable_body_bmi2(
    dt: *mut __SlateRecord_zstd_decompress_internal_h_68,
    normalizedCounter: *const i16,
    maxSymbolValue: u32,
    baseValue: *const u32,
    nbAdditionalBits: *const u8,
    tableLog: u32,
    wksp: *mut (),
    wkspSize: u64,
) {
    ZSTD_buildFSETable_body(
        dt,
        normalizedCounter,
        maxSymbolValue,
        baseValue,
        nbAdditionalBits,
        tableLog,
        wksp,
        wkspSize,
    );
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_buildFSETable(
    dt: *mut __SlateRecord_zstd_decompress_internal_h_68,
    normalizedCounter: *const i16,
    maxSymbolValue: u32,
    baseValue: *const u32,
    nbAdditionalBits: *const u8,
    tableLog: u32,
    wksp: *mut (),
    wkspSize: u64,
    bmi2: i32,
) {
    if bmi2 != 0 {
        unsafe {
            ZSTD_buildFSETable_body_bmi2(
                dt,
                normalizedCounter,
                maxSymbolValue,
                baseValue,
                nbAdditionalBits,
                tableLog,
                wksp,
                wkspSize,
            )
        };
        return;
    }
    bmi2;
    ZSTD_buildFSETable_body_default(
        dt,
        normalizedCounter,
        maxSymbolValue,
        baseValue,
        nbAdditionalBits,
        tableLog,
        wksp,
        wkspSize,
    );
}

/// ZSTD_buildSeqTable() :
/// @return : nb bytes read from src,
///           or an error code if it fails
fn ZSTD_buildSeqTable(
    DTableSpace: *mut __SlateRecord_zstd_decompress_internal_h_68,
    DTablePtr: *mut *const __SlateRecord_zstd_decompress_internal_h_68,
    r#type: u32,
    mut max: u32,
    maxLog: u32,
    src: *const (),
    srcSize: u64,
    baseValue: *const u32,
    nbAdditionalBits: *const u8,
    defaultTable: *const __SlateRecord_zstd_decompress_internal_h_68,
    flagRepeatTable: u32,
    ddictIsCold: i32,
    nbSeq: i32,
    wksp: *mut u32,
    wkspSize: u64,
    bmi2: i32,
) -> u64 {
    match r#type {
        set_rle => {
            RETURN_ERROR_IF__3!(!(srcSize != 0), c"".as_ptr() as *mut u8);
            RETURN_ERROR_IF!(
                (unsafe { *(src as *const u8) as u32 }) > max,
                c"".as_ptr() as *mut u8
            );
            let symbol: u32 = unsafe { *(src as *const u8) as u32 };
            let baseline: u32 = unsafe { *baseValue.wrapping_offset(symbol as isize) };
            let nbBits: u8 = unsafe {
                *nbAdditionalBits.wrapping_offset(symbol as isize)
            };
            ZSTD_buildSeqTable_rle(DTableSpace, baseline, nbBits);
            unsafe {
                *DTablePtr = DTableSpace
                    as *const __SlateRecord_zstd_decompress_internal_h_68;
            }
            return 1;
        }
        set_basic => {
            unsafe {
                *DTablePtr = defaultTable;
            }
            return 0;
        }
        set_repeat => {
            RETURN_ERROR_IF!(!(flagRepeatTable != 0), c"".as_ptr() as *mut u8);
            // prefetch FSE table if used
            if ddictIsCold != 0 && nbSeq > 24 {
                // heuristic
                let pStart: *const () = unsafe { *DTablePtr as *const () };
                let pSize: u64 = (core::mem::size_of::<__SlateRecord_zstd_decompress_internal_h_68>()
                        as u64)
                    .wrapping_mul(SEQSYMBOL_TABLE_SIZE!(maxLog) as u64);
                PREFETCH_AREA!(pStart, pSize);
            }
            return 0;
        }
        set_compressed => {
            let mut tableLog: u32 = 0;
            let mut norm: __SlateAlign16<[i16; 53]> = __SlateAlign16([0i16; 53]);
            let headerSize: u64 = unsafe {
                FSE_readNCount(
                    norm.0.as_mut_ptr(),
                    core::ptr::addr_of_mut!(max),
                    core::ptr::addr_of_mut!(tableLog),
                    src,
                    srcSize,
                )
            };
            RETURN_ERROR_IF!(ERR_isError(headerSize) != 0, c"".as_ptr() as *mut u8);
            RETURN_ERROR_IF!(tableLog > maxLog, c"".as_ptr() as *mut u8);
            ZSTD_buildFSETable(
                DTableSpace,
                norm.0.as_mut_ptr() as *const i16,
                max,
                baseValue,
                nbAdditionalBits,
                tableLog,
                wksp as *mut (),
                wkspSize,
                bmi2,
            );
            unsafe {
                *DTablePtr = DTableSpace
                    as *const __SlateRecord_zstd_decompress_internal_h_68;
            }
            return headerSize;
        }
        _ => {
            0i32;
            RETURN_ERROR!(c"impossible".as_ptr() as *mut u8);
        }
    }
    unsafe { core::mem::zeroed() }
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decodeSeqHeaders(
    dctx: *mut ZSTD_DCtx_s,
    nbSeqPtr: *mut i32,
    src: *const (),
    srcSize: u64,
) -> u64 {
    let istart: *const u8 = src as *const u8;
    let iend: *const u8 = istart.wrapping_offset(srcSize as isize);
    let mut ip: *const u8 = istart;
    let mut nbSeq: i32 = 0;
    DEBUGLOG!();
    // check
    RETURN_ERROR_IF__3!(srcSize < (MIN_SEQUENCES_SIZE as u64), c"".as_ptr() as *mut u8);
    // SeqHead
    let __v0: *const u8 = ip;
    ip = __v0.wrapping_offset(1 as isize);
    nbSeq = unsafe { *__v0 as i32 };
    if nbSeq > 0x7f {
        if nbSeq == 0xff {
            RETURN_ERROR_IF__3!(
                ip.wrapping_offset(2 as isize) > iend,
                c"".as_ptr() as *mut u8
            );
            nbSeq = (MEM_readLE16(ip as *const ()) as i32).wrapping_add(LONGNBSEQ);
            ip = ip.wrapping_offset(2 as isize);
        } else {
            RETURN_ERROR_IF__3!(ip >= iend, c"".as_ptr() as *mut u8);
            let __v1: *const u8 = ip;
            ip = __v1.wrapping_offset(1 as isize);
            nbSeq = (nbSeq.wrapping_sub(0x80) << 8i32)
                .wrapping_add(unsafe { *__v1 as i32 });
        }
    }
    unsafe {
        *nbSeqPtr = nbSeq;
    }
    if nbSeq == 0 {
        // No sequence : section ends immediately
        RETURN_ERROR_IF!(
            ip != iend,
            c"extraneous data present in the Sequences section".as_ptr() as *mut u8
        );
        return unsafe { (ip.offset_from(istart as *const u8) as i64) as u64 };
    }
    // FSE table descriptors
    RETURN_ERROR_IF__3!(
        ip.wrapping_offset(1 as isize) > iend,
        c"".as_ptr() as *mut u8
    ); // minimum possible size: 1 byte for symbol encoding types
    RETURN_ERROR_IF!(
        (unsafe { *ip as i32 }) & 3 != 0,
        c"".as_ptr() as *mut u8
    ); // The last field, Reserved, must be all-zeroes.
    let LLtype: u32 = (((unsafe { *ip as i32 }) >> 6i32) as u32) as u32;
    let OFtype: u32 = (((unsafe { *ip as i32 }) >> 4i32 & 3) as u32) as u32;
    let MLtype: u32 = (((unsafe { *ip as i32 }) >> 2i32 & 3) as u32) as u32;
    ip = ip.wrapping_offset(1 as isize);
    // Build DTables
    let llhSize: u64 = unsafe {
        ZSTD_buildSeqTable(
            (*dctx).entropy.LLTable.as_mut_ptr(),
            core::ptr::addr_of_mut!((*dctx).LLTptr),
            LLtype,
            MaxLL as u32,
            LLFSELog as u32,
            ip as *const (),
            (iend.offset_from(ip as *const u8) as i64) as u64,
            core::ptr::addr_of!(LL_base.0) as *const u32,
            core::ptr::addr_of!(LL_bits.0) as *const u8,
            core::ptr::addr_of!(LL_defaultDTable.0)
                as *const __SlateRecord_zstd_decompress_internal_h_68,
            (*dctx).fseEntropy,
            (*dctx).ddictIsCold,
            nbSeq,
            (*dctx).workspace.as_mut_ptr(),
            core::mem::size_of::<[u32; 640]>() as u64,
            ZSTD_DCtx_get_bmi2(dctx as *const ZSTD_DCtx_s),
        )
    };
    RETURN_ERROR_IF!(
        ERR_isError(llhSize) != 0,
        c"ZSTD_buildSeqTable failed".as_ptr() as *mut u8
    );
    ip = ip.wrapping_offset(llhSize as isize);
    let ofhSize: u64 = unsafe {
        ZSTD_buildSeqTable(
            (*dctx).entropy.OFTable.as_mut_ptr(),
            core::ptr::addr_of_mut!((*dctx).OFTptr),
            OFtype,
            MaxOff as u32,
            OffFSELog as u32,
            ip as *const (),
            (iend.offset_from(ip as *const u8) as i64) as u64,
            core::ptr::addr_of!(OF_base.0) as *const u32,
            core::ptr::addr_of!(OF_bits.0) as *const u8,
            core::ptr::addr_of!(OF_defaultDTable.0)
                as *const __SlateRecord_zstd_decompress_internal_h_68,
            (*dctx).fseEntropy,
            (*dctx).ddictIsCold,
            nbSeq,
            (*dctx).workspace.as_mut_ptr(),
            core::mem::size_of::<[u32; 640]>() as u64,
            ZSTD_DCtx_get_bmi2(dctx as *const ZSTD_DCtx_s),
        )
    };
    RETURN_ERROR_IF!(
        ERR_isError(ofhSize) != 0,
        c"ZSTD_buildSeqTable failed".as_ptr() as *mut u8
    );
    ip = ip.wrapping_offset(ofhSize as isize);
    let mlhSize: u64 = unsafe {
        ZSTD_buildSeqTable(
            (*dctx).entropy.MLTable.as_mut_ptr(),
            core::ptr::addr_of_mut!((*dctx).MLTptr),
            MLtype,
            MaxML as u32,
            MLFSELog as u32,
            ip as *const (),
            (iend.offset_from(ip as *const u8) as i64) as u64,
            core::ptr::addr_of!(ML_base.0) as *const u32,
            core::ptr::addr_of!(ML_bits.0) as *const u8,
            core::ptr::addr_of!(ML_defaultDTable.0)
                as *const __SlateRecord_zstd_decompress_internal_h_68,
            (*dctx).fseEntropy,
            (*dctx).ddictIsCold,
            nbSeq,
            (*dctx).workspace.as_mut_ptr(),
            core::mem::size_of::<[u32; 640]>() as u64,
            ZSTD_DCtx_get_bmi2(dctx as *const ZSTD_DCtx_s),
        )
    };
    RETURN_ERROR_IF!(
        ERR_isError(mlhSize) != 0,
        c"ZSTD_buildSeqTable failed".as_ptr() as *mut u8
    );
    ip = ip.wrapping_offset(mlhSize as isize);
    unsafe { (ip.offset_from(istart as *const u8) as i64) as u64 }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_decompress_block_c_779 {
    litLength: u64,
    matchLength: u64,
    offset: u64,
}

impl __SlateRecord_zstd_decompress_block_c_779 {
    const ZERO: Self = Self {
        litLength: 0u64,
        matchLength: 0u64,
        offset: 0u64,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_decompress_block_c_785 {
    state: u64,
    table: *const __SlateRecord_zstd_decompress_internal_h_68,
}

impl __SlateRecord_zstd_decompress_block_c_785 {
    const ZERO: Self = Self {
        state: 0u64,
        table: core::ptr::null(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_decompress_block_c_790 {
    DStream: __SlateRecord_bitstream_h_84,
    stateLL: __SlateRecord_zstd_decompress_block_c_785,
    stateOffb: __SlateRecord_zstd_decompress_block_c_785,
    stateML: __SlateRecord_zstd_decompress_block_c_785,
    prevOffset: [u64; 3],
}

impl __SlateRecord_zstd_decompress_block_c_790 {
    const ZERO: Self = Self {
        DStream: __SlateRecord_bitstream_h_84::ZERO,
        stateLL: __SlateRecord_zstd_decompress_block_c_785::ZERO,
        stateOffb: __SlateRecord_zstd_decompress_block_c_785::ZERO,
        stateML: __SlateRecord_zstd_decompress_block_c_785::ZERO,
        prevOffset: [0u64; 3],
    };
}

/// ZSTD_overlapCopy8() :
/// Copies 8 bytes from ip to op and updates op and ip where ip <= op.
/// If the offset is < 8 then the offset is spread to at least 8 bytes.
///
/// Precondition: *ip <= *op
/// Postcondition: *op - *op >= 8
#[inline(always)]
fn ZSTD_overlapCopy8(op: &mut *mut u8, ip: &mut *const u8, offset: u64) {
    0i32;
    if offset < 8 {
        // close range match, overlap
        // added
        // subtracted
        let sub2: i32 = dec64table.0[offset as usize];
        unsafe {
            *(*op).wrapping_offset(0 as isize) = *(*ip).wrapping_offset(0 as isize);
            *(*op).wrapping_offset(1 as isize) = *(*ip).wrapping_offset(1 as isize);
            *(*op).wrapping_offset(2 as isize) = *(*ip).wrapping_offset(2 as isize);
            *(*op).wrapping_offset(3 as isize) = *(*ip).wrapping_offset(3 as isize);
        }
        *ip = (*ip).wrapping_offset(dec32table.0[offset as usize] as isize);
        ZSTD_copy4((*op).wrapping_offset(4 as isize) as *mut (), *ip as *const ());
        *ip = (*ip).wrapping_offset(-(sub2 as isize));
    } else {
        ZSTD_copy8(*op as *mut (), *ip as *const ());
    }
    *ip = (*ip).wrapping_offset(8 as isize);
    *op = (*op).wrapping_offset(8 as isize);
    0i32;
}

static dec32table: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [0u32, 1u32, 2u32, 1u32, 4u32, 4u32, 4u32, 4u32],
);

static dec64table: __SlateAlign16<[i32; 8]> = __SlateAlign16(
    [8i32, 8i32, 8i32, 7i32, 8i32, 9i32, 10i32, 11i32],
);

/// ZSTD_safecopy() :
/// Specialized version of memcpy() that is allowed to READ up to WILDCOPY_OVERLENGTH past the input buffer
/// and write up to 16 bytes past oend_w (op >= oend_w is allowed).
/// This function is only called in the uncommon case where the sequence is near the end of the block. It
/// should be fast for a single long sequence, but can be slow for several short sequences.
///
/// @param ovtype controls the overlap detection
///        - ZSTD_no_overlap: The source and destination are guaranteed to be at least WILDCOPY_VECLEN bytes apart.
///        - ZSTD_overlap_src_before_dst: The src and dst may overlap and may be any distance apart.
///          The src buffer must be before the dst buffer.
fn ZSTD_safecopy(
    mut op: *mut u8,
    oend_w: *const u8,
    mut ip: *const u8,
    mut length: i64,
    ovtype: u32,
) {
    let diff: i64 = unsafe { op.offset_from(ip as *mut u8) as i64 };
    let oend: *mut u8 = op.wrapping_offset(length as isize);
    0i32;
    if length < 8 {
        // Handle short lengths.
        while op < oend {
            let __v0: *const u8 = ip;
            ip = __v0.wrapping_offset(1 as isize);
            let __v1: u8 = unsafe { *__v0 };
            let __v2: *mut u8 = op;
            op = __v2.wrapping_offset(1 as isize);
            unsafe {
                *__v2 = __v1;
            }
        }
        return;
    }
    if ovtype == ZSTD_overlap_src_before_dst {
        // Copy 8 bytes and ensure the offset >= 8 when there can be overlap.
        0i32;
        ZSTD_overlapCopy8(&mut op, &mut ip, diff as u64);
        length = length.wrapping_sub(8);
        0i32;
        0i32;
    }
    if oend <= (oend_w as *mut u8) {
        // No risk of overwrite.
        ZSTD_wildcopy(op as *mut (), ip as *const (), length, ovtype);
        return;
    }
    if op <= (oend_w as *mut u8) {
        // Wildcopy until we get close to the end.
        0i32;
        ZSTD_wildcopy(
            op as *mut (),
            ip as *const (),
            unsafe { oend_w.offset_from(op as *const u8) as i64 },
            ovtype,
        );
        ip = ip
            .wrapping_offset(
                unsafe { (oend_w.offset_from(op as *const u8) as i64) as isize },
            );
        op = op
            .wrapping_offset(
                unsafe { (oend_w.offset_from(op as *const u8) as i64) as isize },
            );
    }
    // Handle the leftovers.
    while op < oend {
        let __v4: *const u8 = ip;
        ip = __v4.wrapping_offset(1 as isize);
        let __v5: u8 = unsafe { *__v4 };
        let __v6: *mut u8 = op;
        op = __v6.wrapping_offset(1 as isize);
        unsafe {
            *__v6 = __v5;
        }
    }
}

/// ZSTD_safecopyDstBeforeSrc():
/// This version allows overlap with dst before src, or handles the non-overlap case with dst after src
/// Kept separate from more common ZSTD_safecopy case to avoid performance impact to the safecopy common case
fn ZSTD_safecopyDstBeforeSrc(mut op: *mut u8, mut ip: *const u8, length: i64) {
    let diff: i64 = unsafe { op.offset_from(ip as *mut u8) as i64 };
    let oend: *mut u8 = op.wrapping_offset(length as isize);
    if length < 8 || diff > -8 {
        // Handle short lengths, close overlaps, and dst not before src.
        while op < oend {
            let __v0: *const u8 = ip;
            ip = __v0.wrapping_offset(1 as isize);
            let __v1: *mut u8 = op;
            op = __v1.wrapping_offset(1 as isize);
            unsafe {
                *__v1 = *__v0;
            }
        }
        return;
    }
    if op <= oend.wrapping_offset(-(WILDCOPY_OVERLENGTH as isize))
        && diff < (WILDCOPY_VECLEN.wrapping_neg() as i64) {
        ZSTD_wildcopy(
            op as *mut (),
            ip as *const (),
            unsafe {
                oend
                    .wrapping_offset(-(WILDCOPY_OVERLENGTH as isize))
                    .offset_from(op as *mut u8) as i64
            },
            ZSTD_no_overlap,
        );
        ip = ip
            .wrapping_offset(
                unsafe {
                    (oend
                        .wrapping_offset(-(WILDCOPY_OVERLENGTH as isize))
                        .offset_from(op as *mut u8) as i64) as isize
                },
            );
        op = op
            .wrapping_offset(
                unsafe {
                    (oend
                        .wrapping_offset(-(WILDCOPY_OVERLENGTH as isize))
                        .offset_from(op as *mut u8) as i64) as isize
                },
            );
    }
    // Handle the leftovers.
    while op < oend {
        let __v3: *const u8 = ip;
        ip = __v3.wrapping_offset(1 as isize);
        let __v4: *mut u8 = op;
        op = __v4.wrapping_offset(1 as isize);
        unsafe {
            *__v4 = *__v3;
        }
    }
}

/// ZSTD_execSequenceEnd():
/// This version handles cases that are near the end of the output buffer. It requires
/// more careful checks to make sure there is no overflow. By separating out these hard
/// and unlikely cases, we can speed up the common cases.
///
/// NOTE: This function needs to be fast for a single long sequence, but doesn't need
/// to be optimized for many small sequences, since those fall into ZSTD_execSequence().
#[inline(never)]
fn ZSTD_execSequenceEnd(
    mut op: *mut u8,
    oend: *mut u8,
    mut sequence: __SlateRecord_zstd_decompress_block_c_779,
    litPtr: &mut *const u8,
    litLimit: *const u8,
    prefixStart: *const u8,
    virtualStart: *const u8,
    dictEnd: *const u8,
) -> u64 {
    let oLitEnd: *mut u8 = op.wrapping_offset(sequence.litLength as isize);
    let sequenceLength: u64 = sequence.litLength.wrapping_add(sequence.matchLength);
    let iLitEnd: *const u8 = (*litPtr).wrapping_offset(sequence.litLength as isize);
    let mut r#match: *const u8 = oLitEnd.wrapping_offset(-(sequence.offset as isize))
        as *const u8;
    let oend_w: *mut u8 = oend.wrapping_offset(-(WILDCOPY_OVERLENGTH as isize));
    // bounds checks : careful of address space overflow in 32-bit mode
    RETURN_ERROR_IF__2!(
        sequenceLength > unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
        c"last match must fit within dstBuffer".as_ptr() as *mut u8
    );
    RETURN_ERROR_IF!(
        sequence.litLength
            > unsafe { (litLimit.offset_from(*litPtr as *const u8) as i64) as u64 },
        c"try to read beyond literal buffer".as_ptr() as *mut u8
    );
    0i32;
    0i32;
    // copy literals
    ZSTD_safecopy(
        op,
        oend_w as *const u8,
        *litPtr,
        sequence.litLength as i64,
        ZSTD_no_overlap,
    );
    op = oLitEnd;
    *litPtr = iLitEnd;
    // copy Match
    if sequence.offset
        > unsafe { (oLitEnd.offset_from(prefixStart as *mut u8) as i64) as u64 } {
        // offset beyond prefix
        RETURN_ERROR_IF!(
            sequence.offset
                > unsafe {
                    (oLitEnd.offset_from(virtualStart as *mut u8) as i64) as u64
                },
            c"".as_ptr() as *mut u8
        );
        r#match = dictEnd
            .wrapping_offset(
                -unsafe {
                    (prefixStart.offset_from(r#match as *const u8) as i64) as isize
                },
            );
        if r#match.wrapping_offset(sequence.matchLength as isize) <= dictEnd {
            ZSTD_memmove!(oLitEnd, r#match, sequence.matchLength);
            return sequenceLength;
        }
        // span extDict & currentPrefixSegment
        let length1: u64 = unsafe {
            (dictEnd.offset_from(r#match as *const u8) as i64) as u64
        };
        ZSTD_memmove!(oLitEnd, r#match, length1);
        op = oLitEnd.wrapping_offset(length1 as isize);
        sequence.matchLength = sequence.matchLength.wrapping_sub(length1);
        r#match = prefixStart;
    }
    ZSTD_safecopy(
        op,
        oend_w as *const u8,
        r#match,
        sequence.matchLength as i64,
        ZSTD_overlap_src_before_dst,
    );
    sequenceLength
}

/// ZSTD_execSequenceEndSplitLitBuffer():
/// This version is intended to be used during instances where the litBuffer is still split.  It is kept separate to avoid performance impact for the good case.
#[inline(never)]
fn ZSTD_execSequenceEndSplitLitBuffer(
    mut op: *mut u8,
    oend: *mut u8,
    oend_w: *const u8,
    mut sequence: __SlateRecord_zstd_decompress_block_c_779,
    litPtr: &mut *const u8,
    litLimit: *const u8,
    prefixStart: *const u8,
    virtualStart: *const u8,
    dictEnd: *const u8,
) -> u64 {
    let oLitEnd: *mut u8 = op.wrapping_offset(sequence.litLength as isize);
    let sequenceLength: u64 = sequence.litLength.wrapping_add(sequence.matchLength);
    let iLitEnd: *const u8 = (*litPtr).wrapping_offset(sequence.litLength as isize);
    let mut r#match: *const u8 = oLitEnd.wrapping_offset(-(sequence.offset as isize))
        as *const u8;
    // bounds checks : careful of address space overflow in 32-bit mode
    RETURN_ERROR_IF__2!(
        sequenceLength > unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
        c"last match must fit within dstBuffer".as_ptr() as *mut u8
    );
    RETURN_ERROR_IF!(
        sequence.litLength
            > unsafe { (litLimit.offset_from(*litPtr as *const u8) as i64) as u64 },
        c"try to read beyond literal buffer".as_ptr() as *mut u8
    );
    0i32;
    0i32;
    // copy literals
    RETURN_ERROR_IF__2!(
        op > (*litPtr as *mut u8)
            && op < ((*litPtr).wrapping_offset(sequence.litLength as isize) as *mut u8),
        c"output should not catch up to and overwrite literal buffer".as_ptr() as *mut u8
    );
    ZSTD_safecopyDstBeforeSrc(op, *litPtr, sequence.litLength as i64);
    op = oLitEnd;
    *litPtr = iLitEnd;
    // copy Match
    if sequence.offset
        > unsafe { (oLitEnd.offset_from(prefixStart as *mut u8) as i64) as u64 } {
        // offset beyond prefix
        RETURN_ERROR_IF!(
            sequence.offset
                > unsafe {
                    (oLitEnd.offset_from(virtualStart as *mut u8) as i64) as u64
                },
            c"".as_ptr() as *mut u8
        );
        r#match = dictEnd
            .wrapping_offset(
                -unsafe {
                    (prefixStart.offset_from(r#match as *const u8) as i64) as isize
                },
            );
        if r#match.wrapping_offset(sequence.matchLength as isize) <= dictEnd {
            ZSTD_memmove!(oLitEnd, r#match, sequence.matchLength);
            return sequenceLength;
        }
        // span extDict & currentPrefixSegment
        let length1: u64 = unsafe {
            (dictEnd.offset_from(r#match as *const u8) as i64) as u64
        };
        ZSTD_memmove!(oLitEnd, r#match, length1);
        op = oLitEnd.wrapping_offset(length1 as isize);
        sequence.matchLength = sequence.matchLength.wrapping_sub(length1);
        r#match = prefixStart;
    }
    ZSTD_safecopy(
        op,
        oend_w,
        r#match,
        sequence.matchLength as i64,
        ZSTD_overlap_src_before_dst,
    );
    sequenceLength
}

#[inline(always)]
fn ZSTD_execSequence(
    mut op: *mut u8,
    oend: *mut u8,
    mut sequence: __SlateRecord_zstd_decompress_block_c_779,
    litPtr: &mut *const u8,
    litLimit: *const u8,
    prefixStart: *const u8,
    virtualStart: *const u8,
    dictEnd: *const u8,
) -> u64 {
    let oLitEnd: *mut u8 = op.wrapping_offset(sequence.litLength as isize);
    let sequenceLength: u64 = sequence.litLength.wrapping_add(sequence.matchLength);
    let oMatchEnd: *mut u8 = op
        .wrapping_offset(
            sequenceLength as isize,
        ); // risk : address space overflow (32-bits)
    let oend_w: *mut u8 = oend
        .wrapping_offset(
            -(WILDCOPY_OVERLENGTH as isize),
        ); // risk : address space underflow on oend=NULL
    let iLitEnd: *const u8 = (*litPtr).wrapping_offset(sequence.litLength as isize);
    let mut r#match: *const u8 = oLitEnd.wrapping_offset(-(sequence.offset as isize))
        as *const u8;
    0i32; // Precondition
    0i32; // No underflow
    // Handle edge cases in a slow path:
    // - Read beyond end of literals
    // - Match end is within WILDCOPY_OVERLIMIT of oend
    // - 32-bit mode and the match length overflows
    if ((iLitEnd > litLimit || oMatchEnd > oend_w
        || MEM_32bits() != 0
            && (unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 })
                < sequenceLength.wrapping_add(WILDCOPY_OVERLENGTH as u64)) as i64) != 0 {
        return ZSTD_execSequenceEnd(
            op,
            oend,
            sequence,
            litPtr,
            litLimit,
            prefixStart,
            virtualStart,
            dictEnd,
        );
    }
    // Assumptions (everything else goes into ZSTD_execSequenceEnd())
    0i32; // No overflow
    0i32; // Non-zero match & no overflow
    0i32; // No underflow
    0i32; // Literal length is in bounds
    0i32; // Can wildcopy literals
    0i32; // Can wildcopy matches
    // Copy Literals:
    // Split out litLength <= 16 since it is nearly always true. +1.6% on gcc-9.
    // We likely don't need the full 32-byte wildcopy.
    0i32;
    ZSTD_copy16(op as *mut (), *litPtr as *const ());
    if UNLIKELY!(sequence.litLength > 16) != 0 {
        ZSTD_wildcopy(
            op.wrapping_offset(16 as isize) as *mut (),
            (*litPtr).wrapping_offset(16 as isize) as *const (),
            sequence.litLength.wrapping_sub(16) as i64,
            ZSTD_no_overlap,
        );
    }
    op = oLitEnd;
    *litPtr = iLitEnd; // update for next sequence
    // Copy Match
    if sequence.offset
        > unsafe { (oLitEnd.offset_from(prefixStart as *mut u8) as i64) as u64 } {
        // offset beyond prefix -> go into extDict
        RETURN_ERROR_IF!(
            UNLIKELY!(
                sequence.offset
                    > unsafe {
                        (oLitEnd.offset_from(virtualStart as *mut u8) as i64) as u64
                    }
            ) != 0,
            c"".as_ptr() as *mut u8
        );
        r#match = dictEnd
            .wrapping_offset(
                unsafe {
                    (r#match.offset_from(prefixStart as *const u8) as i64) as isize
                },
            );
        if r#match.wrapping_offset(sequence.matchLength as isize) <= dictEnd {
            ZSTD_memmove!(oLitEnd, r#match, sequence.matchLength);
            return sequenceLength;
        }
        // span extDict & currentPrefixSegment
        let length1: u64 = unsafe {
            (dictEnd.offset_from(r#match as *const u8) as i64) as u64
        };
        ZSTD_memmove!(oLitEnd, r#match, length1);
        op = oLitEnd.wrapping_offset(length1 as isize);
        sequence.matchLength = sequence.matchLength.wrapping_sub(length1);
        r#match = prefixStart;
    }
    // Match within prefix of 1 or more bytes
    0i32;
    0i32;
    0i32;
    0i32;
    // Nearly all offsets are >= WILDCOPY_VECLEN bytes, which means we can use wildcopy
    // without overlap checking.
    if LIKELY!(sequence.offset >= (WILDCOPY_VECLEN as u64)) != 0 {
        // We bet on a full wildcopy for matches, since we expect matches to be
        // longer than literals (in general). In silesia, ~10% of matches are longer
        // than 16 bytes.
        ZSTD_wildcopy(
            op as *mut (),
            r#match as *const (),
            sequence.matchLength as i64,
            ZSTD_no_overlap,
        );
        return sequenceLength;
    }
    0i32;
    // Copy 8 bytes and spread the offset to be >= 8.
    {
        let __t0 = sequence.offset;
        ZSTD_overlapCopy8(&mut op, &mut r#match, __t0)
    };
    // If the match length is > 8 bytes, then continue with the wildcopy.
    if sequence.matchLength > 8 {
        0i32;
        ZSTD_wildcopy(
            op as *mut (),
            r#match as *const (),
            (sequence.matchLength as i64).wrapping_sub(8),
            ZSTD_overlap_src_before_dst,
        );
    }
    sequenceLength
}

#[inline(always)]
fn ZSTD_execSequenceSplitLitBuffer(
    mut op: *mut u8,
    oend: *mut u8,
    oend_w: *const u8,
    mut sequence: __SlateRecord_zstd_decompress_block_c_779,
    litPtr: &mut *const u8,
    litLimit: *const u8,
    prefixStart: *const u8,
    virtualStart: *const u8,
    dictEnd: *const u8,
) -> u64 {
    let oLitEnd: *mut u8 = op.wrapping_offset(sequence.litLength as isize);
    let sequenceLength: u64 = sequence.litLength.wrapping_add(sequence.matchLength);
    let oMatchEnd: *mut u8 = op
        .wrapping_offset(
            sequenceLength as isize,
        ); // risk : address space overflow (32-bits)
    let iLitEnd: *const u8 = (*litPtr).wrapping_offset(sequence.litLength as isize);
    let mut r#match: *const u8 = oLitEnd.wrapping_offset(-(sequence.offset as isize))
        as *const u8;
    0i32; // Precondition
    0i32; // No underflow
    // Handle edge cases in a slow path:
    // - Read beyond end of literals
    // - Match end is within WILDCOPY_OVERLIMIT of oend
    // - 32-bit mode and the match length overflows
    if ((iLitEnd > litLimit || oMatchEnd > (oend_w as *mut u8)
        || MEM_32bits() != 0
            && (unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 })
                < sequenceLength.wrapping_add(WILDCOPY_OVERLENGTH as u64)) as i64) != 0 {
        return ZSTD_execSequenceEndSplitLitBuffer(
            op,
            oend,
            oend_w,
            sequence,
            litPtr,
            litLimit,
            prefixStart,
            virtualStart,
            dictEnd,
        );
    }
    // Assumptions (everything else goes into ZSTD_execSequenceEnd())
    0i32; // No overflow
    0i32; // Non-zero match & no overflow
    0i32; // No underflow
    0i32; // Literal length is in bounds
    0i32; // Can wildcopy literals
    0i32; // Can wildcopy matches
    // Copy Literals:
    // Split out litLength <= 16 since it is nearly always true. +1.6% on gcc-9.
    // We likely don't need the full 32-byte wildcopy.
    0i32;
    ZSTD_copy16(op as *mut (), *litPtr as *const ());
    if UNLIKELY!(sequence.litLength > 16) != 0 {
        ZSTD_wildcopy(
            op.wrapping_offset(16 as isize) as *mut (),
            (*litPtr).wrapping_offset(16 as isize) as *const (),
            sequence.litLength.wrapping_sub(16) as i64,
            ZSTD_no_overlap,
        );
    }
    op = oLitEnd;
    *litPtr = iLitEnd; // update for next sequence
    // Copy Match
    if sequence.offset
        > unsafe { (oLitEnd.offset_from(prefixStart as *mut u8) as i64) as u64 } {
        // offset beyond prefix -> go into extDict
        RETURN_ERROR_IF!(
            UNLIKELY!(
                sequence.offset
                    > unsafe {
                        (oLitEnd.offset_from(virtualStart as *mut u8) as i64) as u64
                    }
            ) != 0,
            c"".as_ptr() as *mut u8
        );
        r#match = dictEnd
            .wrapping_offset(
                unsafe {
                    (r#match.offset_from(prefixStart as *const u8) as i64) as isize
                },
            );
        if r#match.wrapping_offset(sequence.matchLength as isize) <= dictEnd {
            ZSTD_memmove!(oLitEnd, r#match, sequence.matchLength);
            return sequenceLength;
        }
        // span extDict & currentPrefixSegment
        let length1: u64 = unsafe {
            (dictEnd.offset_from(r#match as *const u8) as i64) as u64
        };
        ZSTD_memmove!(oLitEnd, r#match, length1);
        op = oLitEnd.wrapping_offset(length1 as isize);
        sequence.matchLength = sequence.matchLength.wrapping_sub(length1);
        r#match = prefixStart;
    }
    // Match within prefix of 1 or more bytes
    0i32;
    0i32;
    0i32;
    0i32;
    // Nearly all offsets are >= WILDCOPY_VECLEN bytes, which means we can use wildcopy
    // without overlap checking.
    if LIKELY!(sequence.offset >= (WILDCOPY_VECLEN as u64)) != 0 {
        // We bet on a full wildcopy for matches, since we expect matches to be
        // longer than literals (in general). In silesia, ~10% of matches are longer
        // than 16 bytes.
        ZSTD_wildcopy(
            op as *mut (),
            r#match as *const (),
            sequence.matchLength as i64,
            ZSTD_no_overlap,
        );
        return sequenceLength;
    }
    0i32;
    // Copy 8 bytes and spread the offset to be >= 8.
    {
        let __t0 = sequence.offset;
        ZSTD_overlapCopy8(&mut op, &mut r#match, __t0)
    };
    // If the match length is > 8 bytes, then continue with the wildcopy.
    if sequence.matchLength > 8 {
        0i32;
        ZSTD_wildcopy(
            op as *mut (),
            r#match as *const (),
            (sequence.matchLength as i64).wrapping_sub(8),
            ZSTD_overlap_src_before_dst,
        );
    }
    sequenceLength
}

fn ZSTD_initFseState(
    DStatePtr: &mut __SlateRecord_zstd_decompress_block_c_785,
    bitD: &mut __SlateRecord_bitstream_h_84,
    dt: *const __SlateRecord_zstd_decompress_internal_h_68,
) {
    let ptr: *const () = dt as *const ();
    let DTableH: *const __SlateRecord_zstd_decompress_internal_h_63 = ptr
        as *const __SlateRecord_zstd_decompress_internal_h_63;
    (*DStatePtr).state = {
        let __t0 = unsafe { (*DTableH).tableLog };
        BIT_readBits(bitD, __t0)
    };
    DEBUGLOG!();
    BIT_reloadDStream(bitD);
    (*DStatePtr).table = dt.wrapping_offset(1 as isize);
}

#[inline(always)]
fn ZSTD_updateFseStateWithDInfo(
    DStatePtr: &mut __SlateRecord_zstd_decompress_block_c_785,
    bitD: &mut __SlateRecord_bitstream_h_84,
    nextState: u16,
    nbBits: u32,
) {
    let lowBits: u64 = BIT_readBits(bitD, nbBits);
    (*DStatePtr).state = (nextState as u64).wrapping_add(lowBits);
}

// We need to add at most (ZSTD_WINDOWLOG_MAX_32 - 1) bits to read the maximum
// offset bits. But we can only read at most STREAM_ACCUMULATOR_MIN_32
// bits before reloading. This value is the maximum number of bytes we read
// after reloading when we are decoding long offsets.
/// ZSTD_decodeSequence():
/// @p longOffsets : tells the decoder to reload more bit while decoding large offsets
///                  only used in 32-bit mode
/// @return : Sequence (litL + matchL + offset)
#[inline(always)]
fn ZSTD_decodeSequence(
    seqState: &mut __SlateRecord_zstd_decompress_block_c_790,
    longOffsets: u32,
    isLastSeq: i32,
) -> __SlateRecord_zstd_decompress_block_c_779 {
    let mut seq: __SlateRecord_zstd_decompress_block_c_779 = __SlateRecord_zstd_decompress_block_c_779::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(seq) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    // ZSTD_seqSymbol is a 64 bits wide structure.
    // It can be loaded in one operation
    // and its fields extracted by simply shifting or bit-extracting on aarch64.
    // GCC doesn't recognize this and generates more unnecessary ldr/ldrb/ldrh
    // operations that cause performance drop. This can be avoided by using this
    // ZSTD_memcpy hack.
    let llDInfo: *const __SlateRecord_zstd_decompress_internal_h_68 = (*seqState).stateLL.table
        .wrapping_offset((*seqState).stateLL.state as isize);
    let mlDInfo: *const __SlateRecord_zstd_decompress_internal_h_68 = (*seqState).stateML.table
        .wrapping_offset((*seqState).stateML.state as isize);
    let ofDInfo: *const __SlateRecord_zstd_decompress_internal_h_68 = (*seqState).stateOffb.table
        .wrapping_offset((*seqState).stateOffb.state as isize);
    seq.matchLength = unsafe { (*mlDInfo).baseValue as u64 };
    seq.litLength = unsafe { (*llDInfo).baseValue as u64 };
    let ofBase: u32 = unsafe { (*ofDInfo).baseValue };
    let llBits: u8 = unsafe { (*llDInfo).nbAdditionalBits };
    let mlBits: u8 = unsafe { (*mlDInfo).nbAdditionalBits };
    let ofBits: u8 = unsafe { (*ofDInfo).nbAdditionalBits };
    let totalBits: u8 = (llBits as i32)
        .wrapping_add(mlBits as i32)
        .wrapping_add(ofBits as i32) as u8;
    let llNext: u16 = unsafe { (*llDInfo).nextState };
    let mlNext: u16 = unsafe { (*mlDInfo).nextState };
    let ofNext: u16 = unsafe { (*ofDInfo).nextState };
    let llnbBits: u32 = unsafe { (*llDInfo).nbBits as u32 };
    let mlnbBits: u32 = unsafe { (*mlDInfo).nbBits as u32 };
    let ofnbBits: u32 = unsafe { (*ofDInfo).nbBits as u32 };
    0i32;
    0i32;
    0i32;
    // As gcc has better branch and block analyzers, sometimes it is only
    // valuable to mark likeliness for clang, it gives around 3-4% of
    // performance.
    // sequence
    let mut offset: u64 = 0;
    if (ofBits as i32) > 1 {
        ZSTD_STATIC_ASSERT!();
        ZSTD_STATIC_ASSERT!();
        ZSTD_STATIC_ASSERT!();
        ZSTD_STATIC_ASSERT!();
        if MEM_32bits() != 0 && longOffsets != 0
            && (ofBits as i32) >= STREAM_ACCUMULATOR_MIN_32 {
            // Always read extra bits, this keeps the logic simple,
            // avoids branches, and avoids accidentally reading 0 bits.
            let extraBits: u32 = (if true { 30i32.wrapping_sub(25i32) } else { 0i32 })
                as u32;
            offset = (ofBase as u64)
                .wrapping_add(
                    ({
                        let __t0 = (ofBits as u32).wrapping_sub(extraBits);
                        BIT_readBitsFast(&mut (*seqState).DStream, __t0)
                    }) << extraBits,
                );
            BIT_reloadDStream(&mut (*seqState).DStream);
            offset = offset
                .wrapping_add(BIT_readBitsFast(&mut (*seqState).DStream, extraBits));
        } else {
            offset = (ofBase as u64)
                .wrapping_add(
                    BIT_readBitsFast(&mut (*seqState).DStream, ofBits as u32),
                ); // >0
            // <=  (ZSTD_WINDOWLOG_MAX-1) bits
            if MEM_32bits() != 0 {
                BIT_reloadDStream(&mut (*seqState).DStream);
            }
        }
        unsafe {
            *(*seqState).prevOffset.as_mut_ptr().wrapping_offset(2 as isize) = *(*seqState).prevOffset
                .as_mut_ptr()
                .wrapping_offset(1 as isize);
            *(*seqState).prevOffset.as_mut_ptr().wrapping_offset(1 as isize) = *(*seqState).prevOffset
                .as_mut_ptr()
                .wrapping_offset(0 as isize);
            *(*seqState).prevOffset.as_mut_ptr().wrapping_offset(0 as isize) = offset;
        }
    } else {
        let ll0: u32 = ((unsafe { (*llDInfo).baseValue }) == 0) as u32;
        if LIKELY!((ofBits as i32) == 0) != 0 {
            offset = unsafe {
                *(*seqState).prevOffset.as_mut_ptr().wrapping_offset(ll0 as isize)
            };
            unsafe {
                *(*seqState).prevOffset.as_mut_ptr().wrapping_offset(1 as isize) = *(*seqState).prevOffset
                    .as_mut_ptr()
                    .wrapping_offset(((ll0 == 0) as i32) as isize);
                *(*seqState).prevOffset.as_mut_ptr().wrapping_offset(0 as isize) = offset;
            }
        } else {
            offset = (ofBase.wrapping_add(ll0) as u64)
                .wrapping_add(BIT_readBitsFast(&mut (*seqState).DStream, 1u32));
            let mut temp: u64 = unsafe {
                if offset == 3 {
                    (*(*seqState).prevOffset.as_mut_ptr().wrapping_offset(0 as isize))
                        .wrapping_sub(1)
                } else {
                    *(*seqState).prevOffset.as_mut_ptr().wrapping_offset(offset as isize)
                }
            };
            temp = temp
                .wrapping_sub(
                    ((temp == 0) as i32) as u64,
                ); // 0 is not valid: input corrupted => force offset to -1 => corruption detected at execSequence
            if offset != 1 {
                unsafe {
                    *(*seqState).prevOffset.as_mut_ptr().wrapping_offset(2 as isize) = *(*seqState).prevOffset
                        .as_mut_ptr()
                        .wrapping_offset(1 as isize);
                }
            }
            unsafe {
                *(*seqState).prevOffset.as_mut_ptr().wrapping_offset(1 as isize) = *(*seqState).prevOffset
                    .as_mut_ptr()
                    .wrapping_offset(0 as isize);
            }
            offset = temp;
            unsafe {
                *(*seqState).prevOffset.as_mut_ptr().wrapping_offset(0 as isize) = temp;
            }
        }
    }
    seq.offset = offset;
    if (mlBits as i32) > 0 {
        let __v0: u64 = BIT_readBitsFast(&mut (*seqState).DStream, mlBits as u32);
        seq.matchLength = seq.matchLength.wrapping_add(__v0);
    } // >0
    if MEM_32bits() != 0
        && (mlBits as i32).wrapping_add(llBits as i32)
            >= STREAM_ACCUMULATOR_MIN_32
                .wrapping_sub(if true { 30i32.wrapping_sub(25i32) } else { 0 }) {
        BIT_reloadDStream(&mut (*seqState).DStream);
    }
    if MEM_64bits() != 0
        && UNLIKELY!(
            (totalBits as i32)
                >= STREAM_ACCUMULATOR_MIN_64
                    .wrapping_sub(
                        LLFSELog.wrapping_add(MLFSELog).wrapping_add(OffFSELog),
                    )
        ) != 0 {
        BIT_reloadDStream(&mut (*seqState).DStream);
    }
    // Ensure there are enough bits to read the rest of data in 64-bit mode.
    ZSTD_STATIC_ASSERT!();
    if (llBits as i32) > 0 {
        let __v1: u64 = BIT_readBitsFast(&mut (*seqState).DStream, llBits as u32);
        seq.litLength = seq.litLength.wrapping_add(__v1);
    } // >0
    if MEM_32bits() != 0 {
        BIT_reloadDStream(&mut (*seqState).DStream);
    }
    DEBUGLOG!();
    if isLastSeq == 0 {
        // don't update FSE state for last Sequence
        ZSTD_updateFseStateWithDInfo(
            &mut (*seqState).stateLL,
            &mut (*seqState).DStream,
            llNext,
            llnbBits,
        ); // <=  9 bits
        ZSTD_updateFseStateWithDInfo(
            &mut (*seqState).stateML,
            &mut (*seqState).DStream,
            mlNext,
            mlnbBits,
        ); // <=  9 bits
        if MEM_32bits() != 0 {
            BIT_reloadDStream(&mut (*seqState).DStream);
        } // <= 18 bits
        ZSTD_updateFseStateWithDInfo(
            &mut (*seqState).stateOffb,
            &mut (*seqState).DStream,
            ofNext,
            ofnbBits,
        ); // <=  8 bits
        BIT_reloadDStream(&mut (*seqState).DStream);
    }
    return seq;
}

#[inline(always)]
fn ZSTD_decompressSequences_bodySplitLitBuffer(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    mut nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    let ip: *const u8 = seqStart as *const u8;
    let iend: *const u8 = ip.wrapping_offset(seqSize as isize);
    let ostart: *mut u8 = dst as *mut u8;
    let oend: *mut u8 = ZSTD_maybeNullPtrAdd(ostart, maxDstSize as i64);
    let mut op: *mut u8 = ostart;
    let mut litPtr: *const u8 = unsafe { (*dctx).litPtr };
    let mut litBufferEnd: *const u8 = unsafe { (*dctx).litBufferEnd };
    let prefixStart: *const u8 = unsafe { (*dctx).prefixStart as *const u8 };
    let vBase: *const u8 = unsafe { (*dctx).virtualStart as *const u8 };
    let dictEnd: *const u8 = unsafe { (*dctx).dictEnd as *const u8 };
    DEBUGLOG!();
    // Literals are split between internal buffer & output buffer
    if nbSeq != 0 {
        let mut seqState: __SlateRecord_zstd_decompress_block_c_790 = __SlateRecord_zstd_decompress_block_c_790::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(seqState) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 112usize)
            };
        }
        unsafe {
            (*dctx).fseEntropy = 1;
        }
        for i in 0..ZSTD_REP_NUM as u32 {
            seqState.prevOffset[i as usize] = unsafe {
                *(*dctx).entropy.rep.as_mut_ptr().wrapping_offset(i as isize) as u64
            };
        }
        RETURN_ERROR_IF!(
            ERR_isError(
                {
                    let __t0 = unsafe {
                        (iend.offset_from(ip as *const u8) as i64) as u64
                    };
                    BIT_initDStream(&mut seqState.DStream, ip as *const (), __t0)
                },
            ) != 0,
            c"".as_ptr() as *mut u8
        );
        {
            let __t1 = unsafe { (*dctx).LLTptr };
            ZSTD_initFseState(&mut seqState.stateLL, &mut seqState.DStream, __t1)
        };
        {
            let __t2 = unsafe { (*dctx).OFTptr };
            ZSTD_initFseState(&mut seqState.stateOffb, &mut seqState.DStream, __t2)
        };
        {
            let __t3 = unsafe { (*dctx).MLTptr };
            ZSTD_initFseState(&mut seqState.stateML, &mut seqState.DStream, __t3)
        };
        0i32;
        ZSTD_STATIC_ASSERT!();
        // decompress without overrunning litPtr begins
        let mut sequence: __SlateRecord_zstd_decompress_block_c_779 = __SlateRecord_zstd_decompress_block_c_779 {
            litLength: 0,
            matchLength: 0,
            offset: 0,
        }; // some static analyzer believe that @sequence is not initialized (it necessarily is, since for(;;) loop as at least one iteration)
        // Align the decompression loop to 32 + 16 bytes.
        //
        // zstd compiled with gcc-9 on an Intel i9-9900k shows 10% decompression
        // speed swings based on the alignment of the decompression loop. This
        // performance swing is caused by parts of the decompression loop falling
        // out of the DSB. The entire decompression loop should fit in the DSB,
        // when it can't we get much worse performance. You can measure if you've
        // hit the good case or the bad case with this perf command for some
        // compressed file test.zst:
        //
        //   perf stat -e cycles -e instructions -e idq.all_dsb_cycles_any_uops                 *             -e idq.all_mite_cycles_any_uops -- ./zstd -tq test.zst
        //
        // If you see most cycles served out of the MITE you've hit the bad case.
        // If you see most cycles served out of the DSB you've hit the good case.
        // If it is pretty even then you may be in an okay case.
        //
        // This issue has been reproduced on the following CPUs:
        //   - Kabylake: Macbook Pro (15-inch, 2019) 2.4 GHz Intel Core i9
        //               Use Instruments->Counters to get DSB/MITE cycles.
        //               I never got performance swings, but I was able to
        //               go from the good case of mostly DSB to half of the
        //               cycles served from MITE.
        //   - Coffeelake: Intel i9-9900k
        //   - Coffeelake: Intel i7-9700k
        //
        // I haven't been able to reproduce the instability or DSB misses on any
        // of the following CPUS:
        //   - Haswell
        //   - Broadwell: Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GH
        //   - Skylake
        //
        // Alignment is done for each of the three major decompression loops:
        //   - ZSTD_decompressSequences_bodySplitLitBuffer - presplit section of the literal buffer
        //   - ZSTD_decompressSequences_bodySplitLitBuffer - postsplit section of the literal buffer
        //   - ZSTD_decompressSequences_body
        // Alignment choices are made to minimize large swings on bad cases and influence on performance
        // from changes external to this code, rather than to overoptimize on the current commit.
        //
        // If you are seeing performance stability this script can help test.
        // It tests on 4 commits in zstd where I saw performance change.
        //
        //   https://gist.github.com/terrelln/9889fc06a423fd5ca6e99351564473f4
        unsafe {
            core::arch::asm!(".p2align 6", options(att_syntax));
        }
        // Handle the initial state where litBuffer is currently split between dst and litExtraBuffer
        while nbSeq != 0 {
            sequence = {
                let __t4 = (nbSeq == 1) as i32;
                ZSTD_decodeSequence(&mut seqState, isLongOffset, __t4)
            };
            if litPtr.wrapping_offset(sequence.litLength as isize)
                > unsafe { (*dctx).litBufferEnd } {
                break;
            }
            let oneSeqSize: u64 = ZSTD_execSequenceSplitLitBuffer(
                op,
                oend,
                litPtr
                    .wrapping_offset(sequence.litLength as isize)
                    .wrapping_offset(-(WILDCOPY_OVERLENGTH as isize)),
                sequence,
                &mut litPtr,
                litBufferEnd,
                prefixStart,
                vBase,
                dictEnd,
            );
            if UNLIKELY!(ERR_isError(oneSeqSize)) != 0 {
                return oneSeqSize;
            }
            DEBUGLOG!();
            op = op.wrapping_offset(oneSeqSize as isize);
            nbSeq = nbSeq.wrapping_sub(1);
        }
        DEBUGLOG!();
        // If there are more sequences, they will need to read literals from litExtraBuffer; copy over the remainder from dst and update litPtr and litEnd
        if nbSeq > 0 {
            let leftoverLit: u64 = unsafe {
                ((*dctx).litBufferEnd.offset_from(litPtr as *const u8) as i64) as u64
            };
            DEBUGLOG!();
            if leftoverLit != 0 {
                RETURN_ERROR_IF__2!(
                    leftoverLit
                        > unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
                    c"remaining lit must fit within dstBuffer".as_ptr() as *mut u8
                );
                ZSTD_safecopyDstBeforeSrc(op, litPtr, leftoverLit as i64);
                sequence.litLength = sequence.litLength.wrapping_sub(leftoverLit);
                op = op.wrapping_offset(leftoverLit as isize);
            }
            litPtr = unsafe { (*dctx).litExtraBuffer.as_mut_ptr() as *const u8 };
            litBufferEnd = unsafe {
                (*dctx).litExtraBuffer
                    .as_mut_ptr()
                    .wrapping_offset(
                        BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize,
                    ) as *const u8
            };
            unsafe {
                (*dctx).litBufferLocation = ZSTD_not_in_dst;
            }
            let oneSeqSize: u64 = ZSTD_execSequence(
                op,
                oend,
                sequence,
                &mut litPtr,
                litBufferEnd,
                prefixStart,
                vBase,
                dictEnd,
            );
            if UNLIKELY!(ERR_isError(oneSeqSize)) != 0 {
                return oneSeqSize;
            }
            DEBUGLOG!();
            op = op.wrapping_offset(oneSeqSize as isize);
            nbSeq = nbSeq.wrapping_sub(1);
        }
        if nbSeq > 0 {
            // there is remaining lit from extra buffer
            unsafe {
                core::arch::asm!(".p2align 6", options(att_syntax));
                core::arch::asm!("nop", options(att_syntax));
            }
            // worse for gcc-7 better for gcc-8, gcc-9, and gcc-10 and clang
            unsafe {
                core::arch::asm!(".p2align 4", options(att_syntax));
                core::arch::asm!("nop", options(att_syntax));
                core::arch::asm!(".p2align 3", options(att_syntax));
            }
            while nbSeq != 0 {
                let sequence: __SlateRecord_zstd_decompress_block_c_779 = {
                    let __t5 = (nbSeq == 1) as i32;
                    ZSTD_decodeSequence(&mut seqState, isLongOffset, __t5)
                };
                let oneSeqSize: u64 = ZSTD_execSequence(
                    op,
                    oend,
                    sequence,
                    &mut litPtr,
                    litBufferEnd,
                    prefixStart,
                    vBase,
                    dictEnd,
                );
                if UNLIKELY!(ERR_isError(oneSeqSize)) != 0 {
                    return oneSeqSize;
                }
                DEBUGLOG!();
                op = op.wrapping_offset(oneSeqSize as isize);
                nbSeq = nbSeq.wrapping_sub(1);
            }
        }
        // check if reached exact end
        DEBUGLOG!();
        RETURN_ERROR_IF!(nbSeq != 0, c"".as_ptr() as *mut u8);
        DEBUGLOG!();
        RETURN_ERROR_IF!(
            !(BIT_endOfDStream(&seqState.DStream) != 0),
            c"".as_ptr() as *mut u8
        );
        // save reps for next block
        for i in 0..ZSTD_REP_NUM as u32 {
            unsafe {
                *(*dctx).entropy.rep.as_mut_ptr().wrapping_offset(i as isize) = seqState.prevOffset[i
                    as usize] as u32;
            }
        }
    }
    // last literal segment
    if (unsafe { (*dctx).litBufferLocation }) == ZSTD_split {
        // split hasn't been reached yet, first get dst then copy litExtraBuffer
        let lastLLSize: u64 = unsafe {
            (litBufferEnd.offset_from(litPtr as *const u8) as i64) as u64
        };
        DEBUGLOG!();
        RETURN_ERROR_IF__2!(
            lastLLSize > unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
            c"".as_ptr() as *mut u8
        );
        if !::slate_support::opaque_is_null(op) {
            ZSTD_memmove!(op, litPtr, lastLLSize);
            op = op.wrapping_offset(lastLLSize as isize);
        }
        litPtr = unsafe { (*dctx).litExtraBuffer.as_mut_ptr() as *const u8 };
        litBufferEnd = unsafe {
            (*dctx).litExtraBuffer
                .as_mut_ptr()
                .wrapping_offset(
                    BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize,
                ) as *const u8
        };
        unsafe {
            (*dctx).litBufferLocation = ZSTD_not_in_dst;
        }
    }
    // copy last literals from internal buffer
    let lastLLSize: u64 = unsafe {
        (litBufferEnd.offset_from(litPtr as *const u8) as i64) as u64
    };
    DEBUGLOG!();
    RETURN_ERROR_IF__2!(
        lastLLSize > unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
        c"".as_ptr() as *mut u8
    );
    if !::slate_support::opaque_is_null(op) {
        ZSTD_memcpy!(op, litPtr, lastLLSize);
        op = op.wrapping_offset(lastLLSize as isize);
    }
    DEBUGLOG!();
    unsafe { (op.offset_from(ostart as *mut u8) as i64) as u64 }
}

#[inline(always)]
fn ZSTD_decompressSequences_body(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    mut nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    let ip: *const u8 = seqStart as *const u8;
    let iend: *const u8 = ip.wrapping_offset(seqSize as isize);
    let ostart: *mut u8 = dst as *mut u8;
    let oend: *mut u8 = if (unsafe { (*dctx).litBufferLocation }) == ZSTD_not_in_dst {
        ZSTD_maybeNullPtrAdd(ostart, maxDstSize as i64)
    } else {
        unsafe { (*dctx).litBuffer }
    };
    let mut op: *mut u8 = ostart;
    let mut litPtr: *const u8 = unsafe { (*dctx).litPtr };
    let litEnd: *const u8 = litPtr.wrapping_offset(unsafe { (*dctx).litSize as isize });
    let prefixStart: *const u8 = unsafe { (*dctx).prefixStart as *const u8 };
    let vBase: *const u8 = unsafe { (*dctx).virtualStart as *const u8 };
    let dictEnd: *const u8 = unsafe { (*dctx).dictEnd as *const u8 };
    DEBUGLOG!();
    // Regen sequences
    if nbSeq != 0 {
        let mut seqState: __SlateRecord_zstd_decompress_block_c_790 = __SlateRecord_zstd_decompress_block_c_790::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(seqState) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 112usize)
            };
        }
        unsafe {
            (*dctx).fseEntropy = 1;
        }
        for i in 0..ZSTD_REP_NUM as u32 {
            seqState.prevOffset[i as usize] = unsafe {
                *(*dctx).entropy.rep.as_mut_ptr().wrapping_offset(i as isize) as u64
            };
        }
        RETURN_ERROR_IF!(
            ERR_isError(
                {
                    let __t0 = unsafe {
                        (iend.offset_from(ip as *const u8) as i64) as u64
                    };
                    BIT_initDStream(&mut seqState.DStream, ip as *const (), __t0)
                },
            ) != 0,
            c"".as_ptr() as *mut u8
        );
        {
            let __t1 = unsafe { (*dctx).LLTptr };
            ZSTD_initFseState(&mut seqState.stateLL, &mut seqState.DStream, __t1)
        };
        {
            let __t2 = unsafe { (*dctx).OFTptr };
            ZSTD_initFseState(&mut seqState.stateOffb, &mut seqState.DStream, __t2)
        };
        {
            let __t3 = unsafe { (*dctx).MLTptr };
            ZSTD_initFseState(&mut seqState.stateML, &mut seqState.DStream, __t3)
        };
        0i32;
        unsafe {
            core::arch::asm!(".p2align 6", options(att_syntax));
            core::arch::asm!("nop", options(att_syntax));
            core::arch::asm!(".p2align 4", options(att_syntax));
            core::arch::asm!("nop", options(att_syntax));
            core::arch::asm!(".p2align 3", options(att_syntax));
        }
        while nbSeq != 0 {
            let sequence: __SlateRecord_zstd_decompress_block_c_779 = {
                let __t4 = (nbSeq == 1) as i32;
                ZSTD_decodeSequence(&mut seqState, isLongOffset, __t4)
            };
            let oneSeqSize: u64 = ZSTD_execSequence(
                op,
                oend,
                sequence,
                &mut litPtr,
                litEnd,
                prefixStart,
                vBase,
                dictEnd,
            );
            if UNLIKELY!(ERR_isError(oneSeqSize)) != 0 {
                return oneSeqSize;
            }
            DEBUGLOG!();
            op = op.wrapping_offset(oneSeqSize as isize);
            nbSeq = nbSeq.wrapping_sub(1);
        }
        // check if reached exact end
        0i32;
        RETURN_ERROR_IF!(
            !(BIT_endOfDStream(&seqState.DStream) != 0),
            c"".as_ptr() as *mut u8
        );
        // save reps for next block
        for i in 0..ZSTD_REP_NUM as u32 {
            unsafe {
                *(*dctx).entropy.rep.as_mut_ptr().wrapping_offset(i as isize) = seqState.prevOffset[i
                    as usize] as u32;
            }
        }
    }
    // last literal segment
    let lastLLSize: u64 = unsafe {
        (litEnd.offset_from(litPtr as *const u8) as i64) as u64
    };
    DEBUGLOG!();
    RETURN_ERROR_IF__2!(
        lastLLSize > unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
        c"".as_ptr() as *mut u8
    );
    if !::slate_support::opaque_is_null(op) {
        ZSTD_memcpy!(op, litPtr, lastLLSize);
        op = op.wrapping_offset(lastLLSize as isize);
    }
    DEBUGLOG!();
    unsafe { (op.offset_from(ostart as *mut u8) as i64) as u64 }
}

fn ZSTD_decompressSequences_default(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    ZSTD_decompressSequences_body(
        dctx,
        dst,
        maxDstSize,
        seqStart,
        seqSize,
        nbSeq,
        isLongOffset,
    )
}

fn ZSTD_decompressSequencesSplitLitBuffer_default(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    ZSTD_decompressSequences_bodySplitLitBuffer(
        dctx,
        dst,
        maxDstSize,
        seqStart,
        seqSize,
        nbSeq,
        isLongOffset,
    )
}

#[inline(always)]
fn ZSTD_prefetchMatch(
    mut prefetchPos: u64,
    sequence: __SlateRecord_zstd_decompress_block_c_779,
    prefixStart: *const u8,
    dictEnd: *const u8,
) -> u64 {
    prefetchPos = prefetchPos.wrapping_add(sequence.litLength);
    let matchBase: *const u8 = if sequence.offset > prefetchPos {
        dictEnd
    } else {
        prefixStart
    };
    // note : this operation can overflow when seq.offset is really too large, which can only happen when input is corrupted.
    // No consequence though : memory address is only used for prefetching, not for dereferencing
    let r#match: *const u8 = ZSTD_wrappedPtrSub(
        ZSTD_wrappedPtrAdd(matchBase, prefetchPos as i64),
        sequence.offset as i64,
    );
    PREFETCH_L1!();
    PREFETCH_L1!(); // note : it's safe to invoke PREFETCH() on any memory address, including invalid ones
    prefetchPos.wrapping_add(sequence.matchLength)
}

/// This decoding function employs prefetching
/// to reduce latency impact of cache misses.
/// It's generally employed when block contains a significant portion of long-distance matches
/// or when coupled with a "cold" dictionary
#[inline(always)]
fn ZSTD_decompressSequencesLong_body(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    let ip: *const u8 = seqStart as *const u8;
    let iend: *const u8 = ip.wrapping_offset(seqSize as isize);
    let ostart: *mut u8 = dst as *mut u8;
    let oend: *mut u8 = if (unsafe { (*dctx).litBufferLocation }) == ZSTD_in_dst {
        unsafe { (*dctx).litBuffer }
    } else {
        ZSTD_maybeNullPtrAdd(ostart, maxDstSize as i64)
    };
    let mut op: *mut u8 = ostart;
    let mut litPtr: *const u8 = unsafe { (*dctx).litPtr };
    let mut litBufferEnd: *const u8 = unsafe { (*dctx).litBufferEnd };
    let prefixStart: *const u8 = unsafe { (*dctx).prefixStart as *const u8 };
    let dictStart: *const u8 = unsafe { (*dctx).virtualStart as *const u8 };
    let dictEnd: *const u8 = unsafe { (*dctx).dictEnd as *const u8 };
    // Regen sequences
    if nbSeq != 0 {
        let mut sequences: __SlateAlign16<[__SlateRecord_zstd_decompress_block_c_779; 8]> = __SlateAlign16(
            [__SlateRecord_zstd_decompress_block_c_779::ZERO; 8],
        );
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(sequences.0) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 192usize)
            };
        }
        let seqAdvance: i32 = MIN!(nbSeq, 8i32);
        let mut seqState: __SlateRecord_zstd_decompress_block_c_790 = __SlateRecord_zstd_decompress_block_c_790::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(seqState) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 112usize)
            };
        }
        let mut seqNb: i32 = 0;
        let mut prefetchPos: u64 = unsafe {
            (op.offset_from(prefixStart as *mut u8) as i64) as u64
        }; // track position relative to prefixStart
        unsafe {
            (*dctx).fseEntropy = 1;
        }
        for i in 0..ZSTD_REP_NUM {
            seqState.prevOffset[i as usize] = unsafe {
                *(*dctx).entropy.rep.as_mut_ptr().wrapping_offset(i as isize) as u64
            };
        }
        0i32;
        0i32;
        RETURN_ERROR_IF!(
            ERR_isError(
                {
                    let __t0 = unsafe {
                        (iend.offset_from(ip as *const u8) as i64) as u64
                    };
                    BIT_initDStream(&mut seqState.DStream, ip as *const (), __t0)
                },
            ) != 0,
            c"".as_ptr() as *mut u8
        );
        {
            let __t1 = unsafe { (*dctx).LLTptr };
            ZSTD_initFseState(&mut seqState.stateLL, &mut seqState.DStream, __t1)
        };
        {
            let __t2 = unsafe { (*dctx).OFTptr };
            ZSTD_initFseState(&mut seqState.stateOffb, &mut seqState.DStream, __t2)
        };
        {
            let __t3 = unsafe { (*dctx).MLTptr };
            ZSTD_initFseState(&mut seqState.stateML, &mut seqState.DStream, __t3)
        };
        // prepare in advance
        seqNb = 0;
        while seqNb < seqAdvance {
            let sequence: __SlateRecord_zstd_decompress_block_c_779 = {
                let __t4 = (seqNb == nbSeq.wrapping_sub(1)) as i32;
                ZSTD_decodeSequence(&mut seqState, isLongOffset, __t4)
            };
            prefetchPos = ZSTD_prefetchMatch(
                prefetchPos,
                sequence,
                prefixStart,
                dictEnd,
            );
            sequences.0[seqNb as usize] = sequence;
            seqNb = seqNb.wrapping_add(1);
        }
        // decompress without stomping litBuffer
        while seqNb < nbSeq {
            let sequence: __SlateRecord_zstd_decompress_block_c_779 = {
                let __t5 = (seqNb == nbSeq.wrapping_sub(1)) as i32;
                ZSTD_decodeSequence(&mut seqState, isLongOffset, __t5)
            };
            if (unsafe { (*dctx).litBufferLocation }) == ZSTD_split
                && litPtr
                    .wrapping_offset(
                        sequences.0[(seqNb.wrapping_sub(ADVANCED_SEQS)
                            & STORED_SEQS_MASK!()) as usize].litLength as isize,
                    ) > unsafe { (*dctx).litBufferEnd } {
                // lit buffer is reaching split point, empty out the first buffer and transition to litExtraBuffer
                let leftoverLit: u64 = unsafe {
                    ((*dctx).litBufferEnd.offset_from(litPtr as *const u8) as i64) as u64
                };
                if leftoverLit != 0 {
                    RETURN_ERROR_IF__2!(
                        leftoverLit
                            > unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
                        c"remaining lit must fit within dstBuffer".as_ptr() as *mut u8
                    );
                    ZSTD_safecopyDstBeforeSrc(op, litPtr, leftoverLit as i64);
                    sequences.0[(seqNb.wrapping_sub(ADVANCED_SEQS) & STORED_SEQS_MASK!())
                        as usize].litLength = sequences.0[(seqNb
                            .wrapping_sub(ADVANCED_SEQS) & STORED_SEQS_MASK!())
                            as usize].litLength
                        .wrapping_sub(leftoverLit);
                    op = op.wrapping_offset(leftoverLit as isize);
                }
                litPtr = unsafe { (*dctx).litExtraBuffer.as_mut_ptr() as *const u8 };
                litBufferEnd = unsafe {
                    (*dctx).litExtraBuffer
                        .as_mut_ptr()
                        .wrapping_offset(
                            BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize,
                        ) as *const u8
                };
                unsafe {
                    (*dctx).litBufferLocation = ZSTD_not_in_dst;
                }
                let oneSeqSize: u64 = ZSTD_execSequence(
                    op,
                    oend,
                    sequences.0[(seqNb.wrapping_sub(ADVANCED_SEQS) & STORED_SEQS_MASK!())
                        as usize],
                    &mut litPtr,
                    litBufferEnd,
                    prefixStart,
                    dictStart,
                    dictEnd,
                );
                if ERR_isError(oneSeqSize) != 0 {
                    return oneSeqSize;
                }
                prefetchPos = ZSTD_prefetchMatch(
                    prefetchPos,
                    sequence,
                    prefixStart,
                    dictEnd,
                );
                sequences.0[(seqNb & STORED_SEQS_MASK!()) as usize] = sequence;
                op = op.wrapping_offset(oneSeqSize as isize);
            } else {
                // lit buffer is either wholly contained in first or second split, or not split at all
                let __v2: u64 = if (unsafe { (*dctx).litBufferLocation }) == ZSTD_split {
                    ZSTD_execSequenceSplitLitBuffer(
                        op,
                        oend,
                        litPtr
                            .wrapping_offset(
                                sequences.0[(seqNb.wrapping_sub(ADVANCED_SEQS)
                                    & STORED_SEQS_MASK!()) as usize].litLength as isize,
                            )
                            .wrapping_offset(-(WILDCOPY_OVERLENGTH as isize)),
                        sequences.0[(seqNb.wrapping_sub(ADVANCED_SEQS)
                            & STORED_SEQS_MASK!()) as usize],
                        &mut litPtr,
                        litBufferEnd,
                        prefixStart,
                        dictStart,
                        dictEnd,
                    )
                } else {
                    ZSTD_execSequence(
                        op,
                        oend,
                        sequences.0[(seqNb.wrapping_sub(ADVANCED_SEQS)
                            & STORED_SEQS_MASK!()) as usize],
                        &mut litPtr,
                        litBufferEnd,
                        prefixStart,
                        dictStart,
                        dictEnd,
                    )
                };
                let oneSeqSize: u64 = __v2;
                if ERR_isError(oneSeqSize) != 0 {
                    return oneSeqSize;
                }
                prefetchPos = ZSTD_prefetchMatch(
                    prefetchPos,
                    sequence,
                    prefixStart,
                    dictEnd,
                );
                sequences.0[(seqNb & STORED_SEQS_MASK!()) as usize] = sequence;
                op = op.wrapping_offset(oneSeqSize as isize);
            }
            seqNb = seqNb.wrapping_add(1);
        }
        RETURN_ERROR_IF!(
            !(BIT_endOfDStream(&seqState.DStream) != 0),
            c"".as_ptr() as *mut u8
        );
        // finish queue
        seqNb = seqNb.wrapping_sub(seqAdvance);
        while seqNb < nbSeq {
            let sequence: *mut __SlateRecord_zstd_decompress_block_c_779 = sequences.0
                .as_mut_ptr()
                .wrapping_offset((seqNb & STORED_SEQS_MASK!()) as isize);
            if (unsafe { (*dctx).litBufferLocation }) == ZSTD_split
                && litPtr.wrapping_offset(unsafe { (*sequence).litLength as isize })
                    > unsafe { (*dctx).litBufferEnd } {
                let leftoverLit: u64 = unsafe {
                    ((*dctx).litBufferEnd.offset_from(litPtr as *const u8) as i64) as u64
                };
                if leftoverLit != 0 {
                    RETURN_ERROR_IF__2!(
                        leftoverLit
                            > unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
                        c"remaining lit must fit within dstBuffer".as_ptr() as *mut u8
                    );
                    ZSTD_safecopyDstBeforeSrc(op, litPtr, leftoverLit as i64);
                    unsafe {
                        (*sequence).litLength = (*sequence).litLength
                            .wrapping_sub(leftoverLit);
                    }
                    op = op.wrapping_offset(leftoverLit as isize);
                }
                litPtr = unsafe { (*dctx).litExtraBuffer.as_mut_ptr() as *const u8 };
                litBufferEnd = unsafe {
                    (*dctx).litExtraBuffer
                        .as_mut_ptr()
                        .wrapping_offset(
                            BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize,
                        ) as *const u8
                };
                unsafe {
                    (*dctx).litBufferLocation = ZSTD_not_in_dst;
                }
                let oneSeqSize: u64 = ZSTD_execSequence(
                    op,
                    oend,
                    unsafe { *sequence },
                    &mut litPtr,
                    litBufferEnd,
                    prefixStart,
                    dictStart,
                    dictEnd,
                );
                if ERR_isError(oneSeqSize) != 0 {
                    return oneSeqSize;
                }
                op = op.wrapping_offset(oneSeqSize as isize);
            } else {
                let __v4: u64 = if (unsafe { (*dctx).litBufferLocation }) == ZSTD_split {
                    ZSTD_execSequenceSplitLitBuffer(
                        op,
                        oend,
                        litPtr
                            .wrapping_offset(unsafe { (*sequence).litLength as isize })
                            .wrapping_offset(-(WILDCOPY_OVERLENGTH as isize)),
                        unsafe { *sequence },
                        &mut litPtr,
                        litBufferEnd,
                        prefixStart,
                        dictStart,
                        dictEnd,
                    )
                } else {
                    ZSTD_execSequence(
                        op,
                        oend,
                        unsafe { *sequence },
                        &mut litPtr,
                        litBufferEnd,
                        prefixStart,
                        dictStart,
                        dictEnd,
                    )
                };
                let oneSeqSize: u64 = __v4;
                if ERR_isError(oneSeqSize) != 0 {
                    return oneSeqSize;
                }
                op = op.wrapping_offset(oneSeqSize as isize);
            }
            seqNb = seqNb.wrapping_add(1);
        }
        // save reps for next block
        for i in 0..ZSTD_REP_NUM as u32 {
            unsafe {
                *(*dctx).entropy.rep.as_mut_ptr().wrapping_offset(i as isize) = seqState.prevOffset[i
                    as usize] as u32;
            }
        }
    }
    // last literal segment
    if (unsafe { (*dctx).litBufferLocation }) == ZSTD_split {
        // first deplete literal buffer in dst, then copy litExtraBuffer
        let lastLLSize: u64 = unsafe {
            (litBufferEnd.offset_from(litPtr as *const u8) as i64) as u64
        };
        RETURN_ERROR_IF__2!(
            lastLLSize > unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
            c"".as_ptr() as *mut u8
        );
        if !::slate_support::opaque_is_null(op) {
            ZSTD_memmove!(op, litPtr, lastLLSize);
            op = op.wrapping_offset(lastLLSize as isize);
        }
        litPtr = unsafe { (*dctx).litExtraBuffer.as_mut_ptr() as *const u8 };
        litBufferEnd = unsafe {
            (*dctx).litExtraBuffer
                .as_mut_ptr()
                .wrapping_offset(
                    BOUNDED!(64i32, 1i32 << 16i32, 128i32 << 10i32) as isize,
                ) as *const u8
        };
    }
    let lastLLSize: u64 = unsafe {
        (litBufferEnd.offset_from(litPtr as *const u8) as i64) as u64
    };
    RETURN_ERROR_IF__2!(
        lastLLSize > unsafe { (oend.offset_from(op as *mut u8) as i64) as u64 },
        c"".as_ptr() as *mut u8
    );
    if !::slate_support::opaque_is_null(op) {
        ZSTD_memmove!(op, litPtr, lastLLSize);
        op = op.wrapping_offset(lastLLSize as isize);
    }
    unsafe { (op.offset_from(ostart as *mut u8) as i64) as u64 }
}

fn ZSTD_decompressSequencesLong_default(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    ZSTD_decompressSequencesLong_body(
        dctx,
        dst,
        maxDstSize,
        seqStart,
        seqSize,
        nbSeq,
        isLongOffset,
    )
}

#[target_feature(enable = "lzcnt,bmi1,bmi2")]
unsafe fn ZSTD_decompressSequences_bmi2(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    ZSTD_decompressSequences_body(
        dctx,
        dst,
        maxDstSize,
        seqStart,
        seqSize,
        nbSeq,
        isLongOffset,
    )
}

#[target_feature(enable = "lzcnt,bmi1,bmi2")]
unsafe fn ZSTD_decompressSequencesSplitLitBuffer_bmi2(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    ZSTD_decompressSequences_bodySplitLitBuffer(
        dctx,
        dst,
        maxDstSize,
        seqStart,
        seqSize,
        nbSeq,
        isLongOffset,
    )
}

#[target_feature(enable = "lzcnt,bmi1,bmi2")]
unsafe fn ZSTD_decompressSequencesLong_bmi2(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    ZSTD_decompressSequencesLong_body(
        dctx,
        dst,
        maxDstSize,
        seqStart,
        seqSize,
        nbSeq,
        isLongOffset,
    )
}

fn ZSTD_decompressSequences(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    DEBUGLOG!();
    if ZSTD_DCtx_get_bmi2(dctx as *const ZSTD_DCtx_s) != 0 {
        return unsafe {
            ZSTD_decompressSequences_bmi2(
                dctx,
                dst,
                maxDstSize,
                seqStart,
                seqSize,
                nbSeq,
                isLongOffset,
            )
        };
    }
    ZSTD_decompressSequences_default(
        dctx,
        dst,
        maxDstSize,
        seqStart,
        seqSize,
        nbSeq,
        isLongOffset,
    )
}

fn ZSTD_decompressSequencesSplitLitBuffer(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    DEBUGLOG!();
    if ZSTD_DCtx_get_bmi2(dctx as *const ZSTD_DCtx_s) != 0 {
        return unsafe {
            ZSTD_decompressSequencesSplitLitBuffer_bmi2(
                dctx,
                dst,
                maxDstSize,
                seqStart,
                seqSize,
                nbSeq,
                isLongOffset,
            )
        };
    }
    ZSTD_decompressSequencesSplitLitBuffer_default(
        dctx,
        dst,
        maxDstSize,
        seqStart,
        seqSize,
        nbSeq,
        isLongOffset,
    )
}

/// ZSTD_decompressSequencesLong() :
/// decompression function triggered when a minimum share of offsets is considered "long",
/// aka out of cache.
/// note : "long" definition seems overloaded here, sometimes meaning "wider than bitstream register", and sometimes meaning "farther than memory cache distance".
/// This function will try to mitigate main memory latency through the use of prefetching
fn ZSTD_decompressSequencesLong(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    maxDstSize: u64,
    seqStart: *const (),
    seqSize: u64,
    nbSeq: i32,
    isLongOffset: u32,
) -> u64 {
    DEBUGLOG!();
    if ZSTD_DCtx_get_bmi2(dctx as *const ZSTD_DCtx_s) != 0 {
        return unsafe {
            ZSTD_decompressSequencesLong_bmi2(
                dctx,
                dst,
                maxDstSize,
                seqStart,
                seqSize,
                nbSeq,
                isLongOffset,
            )
        };
    }
    ZSTD_decompressSequencesLong_default(
        dctx,
        dst,
        maxDstSize,
        seqStart,
        seqSize,
        nbSeq,
        isLongOffset,
    )
}

/// @returns The total size of the history referenceable by zstd, including
/// both the prefix and the extDict. At @p op any offset larger than this
/// is invalid.
fn ZSTD_totalHistorySize(op: *mut u8, virtualStart: *const u8) -> u64 {
    unsafe { (op.offset_from(virtualStart as *mut u8) as i64) as u64 }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_zstd_decompress_block_c_2002 {
    longOffsetShare: u32,
    maxNbAdditionalBits: u32,
}

/// ZSTD_getOffsetInfo() :
/// condition : offTable must be valid
/// @return : "share" of long offsets (arbitrarily defined as > (1<<23))
///           compared to maximum possible of (1<<OffFSELog),
///           as well as the maximum number additional bits required.
fn ZSTD_getOffsetInfo(
    offTable: *const __SlateRecord_zstd_decompress_internal_h_68,
    nbSeq: i32,
) -> __SlateRecord_zstd_decompress_block_c_2002 {
    let mut info: __SlateRecord_zstd_decompress_block_c_2002 = __SlateRecord_zstd_decompress_block_c_2002 {
        longOffsetShare: 0,
        maxNbAdditionalBits: 0,
    };
    // If nbSeq == 0, then the offTable is uninitialized, but we have
    // no sequences, so both values should be 0.
    if nbSeq != 0 {
        let ptr: *const () = offTable as *const ();
        let tableLog: u32 = unsafe {
            (*(ptr as *const __SlateRecord_zstd_decompress_internal_h_63)
                .wrapping_offset(0 as isize)).tableLog
        };
        let table: *const __SlateRecord_zstd_decompress_internal_h_68 = offTable
            .wrapping_offset(1 as isize);
        let max: u32 = (1i32 << tableLog) as u32;
        DEBUGLOG!();
        0i32; // max not too large
        for u in 0..max {
            info.maxNbAdditionalBits = unsafe {
                MAX__4!(
                    info.maxNbAdditionalBits,
                    (*table.wrapping_offset(u as isize)).nbAdditionalBits
                )
            };
            if (unsafe { (*table.wrapping_offset(u as isize)).nbAdditionalBits as i32 })
                > 22 {
                info.longOffsetShare = info.longOffsetShare.wrapping_add(1);
            }
        }
        0i32;
        info.longOffsetShare <<= (OffFSELog as u32)
            .wrapping_sub(tableLog); // scale to OffFSELog
    }
    return info;
}

/// @returns The maximum offset we can decode in one read of our bitstream, without
/// reloading more bits in the middle of the offset bits read. Any offsets larger
/// than this must use the long offset decoder.
fn ZSTD_maxShortOffset() -> u64 {
    if MEM_64bits() != 0 {
        // We can decode any offset without reloading bits.
        // This might change if the max window size grows.
        ZSTD_STATIC_ASSERT!();
        return -1i32 as u64;
    } else {
        // The maximum offBase is (1 << (STREAM_ACCUMULATOR_MIN + 1)) - 1.
        // This offBase would require STREAM_ACCUMULATOR_MIN extra bits.
        // Then we have to subtract ZSTD_REP_NUM to get the maximum possible offset.
        let maxOffbase: u64 = ((1i32 as u64)
                << ((if MEM_32bits() != 0 { 25i32 } else { 57i32 }) as u32)
                    .wrapping_add(1))
            .wrapping_sub(1);
        let maxOffset: u64 = maxOffbase.wrapping_sub(ZSTD_REP_NUM as u64);
        0i32;
        return maxOffset;
    }
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressBlock_internal(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    dstCapacity: u64,
    src: *const (),
    mut srcSize: u64,
    streaming: u32,
) -> u64 {
    // blockType == blockCompressed
    let mut ip: *const u8 = src as *const u8;
    DEBUGLOG!();
    // Note : the wording of the specification
    // allows compressed block to be sized exactly ZSTD_blockSizeMax(dctx).
    // This generally does not happen, as it makes little sense,
    // since an uncompressed block would feature same size and have no decompression cost.
    // Also, note that decoder from reference libzstd before < v1.5.4
    // would consider this edge case as an error.
    // As a consequence, avoid generating compressed blocks of size ZSTD_blockSizeMax(dctx)
    // for broader compatibility with the deployed ecosystem of zstd decoders
    RETURN_ERROR_IF__3!(
        srcSize > ZSTD_blockSizeMax(dctx as *const ZSTD_DCtx_s),
        c"".as_ptr() as *mut u8
    );
    // Decode literals section
    let litCSize: u64 = ZSTD_decodeLiteralsBlock(
        dctx,
        src,
        srcSize,
        dst,
        dstCapacity,
        streaming,
    );
    DEBUGLOG!();
    if ERR_isError(litCSize) != 0 {
        return litCSize;
    }
    ip = ip.wrapping_offset(litCSize as isize);
    srcSize = srcSize.wrapping_sub(litCSize);
    // Build Decoding Tables
    // Compute the maximum block size, which must also work when !frame and fParams are unset.
    // Additionally, take the min with dstCapacity to ensure that the totalHistorySize fits in a size_t.
    let blockSizeMax: u64 = MIN__3!(
        dstCapacity,
        ZSTD_blockSizeMax(dctx as *const ZSTD_DCtx_s)
    );
    let totalHistorySize: u64 = ZSTD_totalHistorySize(
        ZSTD_maybeNullPtrAdd(dst as *mut u8, blockSizeMax as i64),
        unsafe { (*dctx).virtualStart as *const u8 },
    );
    // isLongOffset must be true if there are long offsets.
    // Offsets are long if they are larger than ZSTD_maxShortOffset().
    // We don't expect that to be the case in 64-bit mode.
    //
    // We check here to see if our history is large enough to allow long offsets.
    // If it isn't, then we can't possible have (valid) long offsets. If the offset
    // is invalid, then it is okay to read it incorrectly.
    //
    // If isLongOffsets is true, then we will later check our decoding table to see
    // if it is even possible to generate long offsets.
    let mut isLongOffset: u32 = ((MEM_32bits() != 0
        && totalHistorySize > ZSTD_maxShortOffset()) as u32) as u32;
    // These macros control at build-time which decompressor implementation
    // we use. If neither is defined, we do some inspection and dispatch at
    // runtime.
    let mut usePrefetchDecoder: i32 = unsafe { (*dctx).ddictIsCold };
    let mut nbSeq: i32 = 0;
    let seqHSize: u64 = ZSTD_decodeSeqHeaders(
        dctx,
        core::ptr::addr_of_mut!(nbSeq),
        ip as *const (),
        srcSize,
    );
    if ERR_isError(seqHSize) != 0 {
        return seqHSize;
    }
    ip = ip.wrapping_offset(seqHSize as isize);
    srcSize = srcSize.wrapping_sub(seqHSize);
    RETURN_ERROR_IF__2!(
        (::slate_support::opaque_is_null(dst) || dstCapacity == 0) && nbSeq > 0,
        c"NULL not handled".as_ptr() as *mut u8
    );
    RETURN_ERROR_IF__2!(
        MEM_64bits() != 0
            && (core::mem::size_of::<u64>() as u64)
                == (core::mem::size_of::<*mut ()>() as u64)
            && (1i32.wrapping_neg() as u64).wrapping_sub(dst as u64)
                < ((1i32 << 20i32) as u64),
        c"invalid dst".as_ptr() as *mut u8
    );
    // If we could potentially have long offsets, or we might want to use the prefetch decoder,
    // compute information about the share of long offsets, and the maximum nbAdditionalBits.
    // NOTE: could probably use a larger nbSeq limit
    if isLongOffset != 0
        || usePrefetchDecoder == 0 && totalHistorySize > ((1u32 << 24i32) as u64)
            && nbSeq > 8 {
        let info: __SlateRecord_zstd_decompress_block_c_2002 = ZSTD_getOffsetInfo(
            unsafe { (*dctx).OFTptr },
            nbSeq,
        );
        if isLongOffset != 0
            && info.maxNbAdditionalBits
                <= ((if MEM_32bits() != 0 { 25i32 } else { 57i32 }) as u32) {
            // If isLongOffset, but the maximum number of additional bits that we see in our table is small
            // enough, then we know it is impossible to have too long an offset in this block, so we can
            // use the regular offset decoder.
            isLongOffset = ZSTD_lo_isRegularOffset;
        }
        if usePrefetchDecoder == 0 {
            let minShare: u32 = (if MEM_64bits() != 0 { 7i32 } else { 20i32 })
                as u32; // heuristic values, correspond to 2.73% and 7.81%
            usePrefetchDecoder = (info.longOffsetShare >= minShare) as i32;
        }
    }
    unsafe {
        (*dctx).ddictIsCold = 0;
    }
    if usePrefetchDecoder != 0 {
        return ZSTD_decompressSequencesLong(
            dctx,
            dst,
            dstCapacity,
            ip as *const (),
            srcSize,
            nbSeq,
            isLongOffset,
        );
    }
    // else
    if (unsafe { (*dctx).litBufferLocation }) == ZSTD_split {
        return ZSTD_decompressSequencesSplitLitBuffer(
            dctx,
            dst,
            dstCapacity,
            ip as *const (),
            srcSize,
            nbSeq,
            isLongOffset,
        );
    } else {
        return ZSTD_decompressSequences(
            dctx,
            dst,
            dstCapacity,
            ip as *const (),
            srcSize,
            nbSeq,
            isLongOffset,
        );
    }
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_checkContinuity(
    dctx: *mut ZSTD_DCtx_s,
    dst: *const (),
    dstSize: u64,
) {
    if dst != unsafe { (*dctx).previousDstEnd } && dstSize > 0 {
        // not contiguous
        unsafe {
            (*dctx).dictEnd = (*dctx).previousDstEnd;
            (*dctx).virtualStart = (dst as *const u8)
                .wrapping_offset(
                    -((((*dctx).previousDstEnd as *const u8)
                        .offset_from(((*dctx).prefixStart as *const u8) as *const u8)
                        as i64) as isize),
                ) as *const ();
            (*dctx).prefixStart = dst;
            (*dctx).previousDstEnd = dst;
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressBlock_deprecated(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    dstCapacity: u64,
    src: *const (),
    srcSize: u64,
) -> u64 {
    let mut dSize: u64 = 0;
    unsafe {
        (*dctx).isFrameDecompression = 0;
    }
    ZSTD_checkContinuity(dctx, dst as *const (), dstCapacity);
    dSize = ZSTD_decompressBlock_internal(
        dctx,
        dst,
        dstCapacity,
        src,
        srcSize,
        not_streaming,
    );
    FORWARD_IF_ERROR!(dSize, c"".as_ptr() as *mut u8);
    unsafe {
        (*dctx).previousDstEnd = (dst as *mut u8).wrapping_offset(dSize as isize)
            as *const ();
    }
    dSize
}

/// NOTE: Must just wrap ZSTD_decompressBlock_deprecated()
#[unsafe(no_mangle)]
extern "C" fn ZSTD_decompressBlock(
    dctx: *mut ZSTD_DCtx_s,
    dst: *mut (),
    dstCapacity: u64,
    src: *const (),
    srcSize: u64,
) -> u64 {
    ZSTD_decompressBlock_deprecated(dctx, dst, dstCapacity, src, srcSize)
}
