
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
// Zstd relies on pointer overflow in its decompressor.
// We add this attribute to functions that rely on pointer overflow.
//
// older versions of clang [3.7, 5.0) will warn that pointer-overflow is ignored.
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
const ZSTD_error_no_error: u32 = 0;

const ZSTD_error_GENERIC: u32 = 1;

const ZSTD_error_prefix_unknown: u32 = 10;

const ZSTD_error_version_unsupported: u32 = 12;

const ZSTD_error_frameParameter_unsupported: u32 = 14;

const ZSTD_error_frameParameter_windowTooLarge: u32 = 16;

const ZSTD_error_corruption_detected: u32 = 20;

const ZSTD_error_checksum_wrong: u32 = 22;

const ZSTD_error_literals_headerWrong: u32 = 24;

const ZSTD_error_dictionary_corrupted: u32 = 30;

const ZSTD_error_dictionary_wrong: u32 = 32;

const ZSTD_error_dictionaryCreation_failed: u32 = 34;

const ZSTD_error_parameter_unsupported: u32 = 40;

const ZSTD_error_parameter_combination_unsupported: u32 = 41;

const ZSTD_error_parameter_outOfBound: u32 = 42;

const ZSTD_error_tableLog_tooLarge: u32 = 44;

const ZSTD_error_maxSymbolValue_tooLarge: u32 = 46;

const ZSTD_error_maxSymbolValue_tooSmall: u32 = 48;

const ZSTD_error_cannotProduce_uncompressedBlock: u32 = 49;

const ZSTD_error_stabilityCondition_notRespected: u32 = 50;

const ZSTD_error_stage_wrong: u32 = 60;

const ZSTD_error_init_missing: u32 = 62;

const ZSTD_error_memory_allocation: u32 = 64;

const ZSTD_error_workSpace_tooSmall: u32 = 66;

const ZSTD_error_dstSize_tooSmall: u32 = 70;

const ZSTD_error_srcSize_wrong: u32 = 72;

const ZSTD_error_dstBuffer_null: u32 = 74;

const ZSTD_error_noForwardProgress_destFull: u32 = 80;

const ZSTD_error_noForwardProgress_inputEmpty: u32 = 82;

const ZSTD_error_frameIndex_tooLarge: u32 = 100;

const ZSTD_error_seekableIO: u32 = 102;

const ZSTD_error_dstBuffer_wrong: u32 = 104;

const ZSTD_error_srcBuffer_wrong: u32 = 105;

const ZSTD_error_sequenceProducer_failed: u32 = 106;

const ZSTD_error_externalSequences_invalid: u32 = 107;

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

// The purpose of this file is to have a single list of error strings embedded in binary
#[unsafe(no_mangle)]
extern "C" fn ERR_getErrorString(code: u32) -> *const u8 {
    match code {
        ZSTD_error_no_error => {
            return c"No error detected".as_ptr() as *const u8;
        }
        ZSTD_error_GENERIC => {
            return c"Error (generic)".as_ptr() as *const u8;
        }
        ZSTD_error_prefix_unknown => {
            return c"Unknown frame descriptor".as_ptr() as *const u8;
        }
        ZSTD_error_version_unsupported => {
            return c"Version not supported".as_ptr() as *const u8;
        }
        ZSTD_error_frameParameter_unsupported => {
            return c"Unsupported frame parameter".as_ptr() as *const u8;
        }
        ZSTD_error_frameParameter_windowTooLarge => {
            return c"Frame requires too much memory for decoding".as_ptr() as *const u8;
        }
        ZSTD_error_corruption_detected => {
            return c"Data corruption detected".as_ptr() as *const u8;
        }
        ZSTD_error_checksum_wrong => {
            return c"Restored data doesn't match checksum".as_ptr() as *const u8;
        }
        ZSTD_error_literals_headerWrong => {
            return c"Header of Literals' block doesn't respect format specification"
                .as_ptr() as *const u8;
        }
        ZSTD_error_parameter_unsupported => {
            return c"Unsupported parameter".as_ptr() as *const u8;
        }
        ZSTD_error_parameter_combination_unsupported => {
            return c"Unsupported combination of parameters".as_ptr() as *const u8;
        }
        ZSTD_error_parameter_outOfBound => {
            return c"Parameter is out of bound".as_ptr() as *const u8;
        }
        ZSTD_error_init_missing => {
            return c"Context should be init first".as_ptr() as *const u8;
        }
        ZSTD_error_memory_allocation => {
            return c"Allocation error : not enough memory".as_ptr() as *const u8;
        }
        ZSTD_error_workSpace_tooSmall => {
            return c"workSpace buffer is not large enough".as_ptr() as *const u8;
        }
        ZSTD_error_stage_wrong => {
            return c"Operation not authorized at current processing stage".as_ptr()
                as *const u8;
        }
        ZSTD_error_tableLog_tooLarge => {
            return c"tableLog requires too much memory : unsupported".as_ptr()
                as *const u8;
        }
        ZSTD_error_maxSymbolValue_tooLarge => {
            return c"Unsupported max Symbol Value : too large".as_ptr() as *const u8;
        }
        ZSTD_error_maxSymbolValue_tooSmall => {
            return c"Specified maxSymbolValue is too small".as_ptr() as *const u8;
        }
        ZSTD_error_cannotProduce_uncompressedBlock => {
            return c"This mode cannot generate an uncompressed block".as_ptr()
                as *const u8;
        }
        ZSTD_error_stabilityCondition_notRespected => {
            return c"pledged buffer stability condition is not respected".as_ptr()
                as *const u8;
        }
        ZSTD_error_dictionary_corrupted => {
            return c"Dictionary is corrupted".as_ptr() as *const u8;
        }
        ZSTD_error_dictionary_wrong => {
            return c"Dictionary mismatch".as_ptr() as *const u8;
        }
        ZSTD_error_dictionaryCreation_failed => {
            return c"Cannot create Dictionary from provided samples".as_ptr()
                as *const u8;
        }
        ZSTD_error_dstSize_tooSmall => {
            return c"Destination buffer is too small".as_ptr() as *const u8;
        }
        ZSTD_error_srcSize_wrong => {
            return c"Src size is incorrect".as_ptr() as *const u8;
        }
        ZSTD_error_dstBuffer_null => {
            return c"Operation on NULL destination buffer".as_ptr() as *const u8;
        }
        ZSTD_error_noForwardProgress_destFull => {
            return c"Operation made no progress over multiple calls, due to output buffer being full"
                .as_ptr() as *const u8;
        }
        ZSTD_error_noForwardProgress_inputEmpty => {
            return c"Operation made no progress over multiple calls, due to input being empty"
                .as_ptr() as *const u8;
            // following error codes are not stable and may be removed or changed in a future version
        }
        ZSTD_error_frameIndex_tooLarge => {
            return c"Frame index is too large".as_ptr() as *const u8;
        }
        ZSTD_error_seekableIO => {
            return c"An I/O error occurred when reading/seeking".as_ptr() as *const u8;
        }
        ZSTD_error_dstBuffer_wrong => {
            return c"Destination buffer is wrong".as_ptr() as *const u8;
        }
        ZSTD_error_srcBuffer_wrong => {
            return c"Source buffer is wrong".as_ptr() as *const u8;
        }
        ZSTD_error_sequenceProducer_failed => {
            return c"Block-level external sequence producer returned an error code"
                .as_ptr() as *const u8;
        }
        ZSTD_error_externalSequences_invalid => {
            return c"External sequences are not valid".as_ptr() as *const u8;
        }
        _ => {
            return notErrorCode.0;
        }
    }
    unsafe { core::mem::zeroed() }
}

static notErrorCode: __SlateConst<*const u8> = __SlateConst(
    c"Unspecified error code".as_ptr() as *const u8,
);
