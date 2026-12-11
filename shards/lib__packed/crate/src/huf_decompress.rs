
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
//! SPDX-License-Identifier: GPL-2.0+ OR BSD-3-Clause
//!
//! huff0 huffman decoder,
//! part of Finite State Entropy library
//! Copyright (c) Meta Platforms, Inc. and affiliates.
//!
//!  You can contact the author at :
//!  - FSE+HUF source repository : https://github.com/Cyan4973/FiniteStateEntropy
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
//! Compiler-specific
//! cpuid(1): Processor Info and Feature Bits.
//! number of repcodes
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
// absolute limit of HUF_MAX_TABLELOG. Beyond that value, code does not work
// HUF_readStats_wksp() :
// Same as HUF_readStats() but takes an external workspace which must be
// 4-byte aligned and its size must be >= HUF_READ_STATS_WORKSPACE_SIZE.
// If the CPU has BMI2 support, pass bmi2=1, otherwise pass bmi2=0.
// The minimum workspace size for the `workSpace` used in
// HUF_readDTableX1_wksp() and HUF_readDTableX2_wksp().
//
// The space used depends on HUF_TABLELOG_MAX, ranging from ~1500 bytes when
// HUF_TABLE_LOG_MAX=12 to ~1850 bytes when HUF_TABLE_LOG_MAX=15.
// Buffer overflow errors may potentially occur if code modifications result in
// a required workspace size greater than that specified in the following
// macro.
// cpuid(7): Extended Features.
// C standard doesn't allow `static const` variable to be init using another `static const` variable
// for static allocation
// for static allocation
// for static allocation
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
macro_rules! CHECK_F {
    ($f:expr) => {
        {
            let _var_err__: u64 = $f;
            if ERR_isError(_var_err__) != 0 {
                return _var_err__;
            }
        }
    };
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

macro_rules! ERROR__5 {
    () => {
        ZSTD_ERROR__7!()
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

macro_rules! HUF_4X2_DECODE_SYMBOL {
    ($_stream:expr, $_decode3:expr, $bits:expr, $dtable:expr, $op:expr) => {
        if ($_decode3) || ($_stream) != 3 {
            let index: i32 = ($bits[($_stream) as usize] >> 53i32) as i32;
            let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                *$dtable.wrapping_offset(index as isize)
            };
            MEM_write16($op[($_stream) as usize] as *mut (), entry.sequence);
            $bits[($_stream) as usize] <<= (entry.nbBits as i32) & 0x3f;
            $op[($_stream) as usize] = $op[($_stream) as usize]
                .wrapping_offset(entry.length as isize);
        }
    };
}

const HUF_DECODER_FAST_TABLELOG: i32 = 11i32;

macro_rules! HUF_DECODE_SYMBOLX1_0 {
    ($ptr:expr, $DStreamPtr:expr, $dt:expr, $dtLog:expr) => {
        let __v: *mut u8 = $ptr;
        $ptr = __v.wrapping_offset(1 as isize);
        unsafe {
            *__v = {
                let __t = $dt;
                let __t2 = $dtLog;
                HUF_decodeSymbolX1(&mut (*$DStreamPtr), __t, __t2)
            };
        }
    };
}

macro_rules! HUF_DECODE_SYMBOLX1_1 {
    ($ptr:expr, $DStreamPtr:expr, $dt:expr, $dtLog:expr) => {
        if MEM_64bits() != 0 || 12i32 <= 12i32 {
            HUF_DECODE_SYMBOLX1_0!($ptr, $DStreamPtr, $dt, $dtLog);
        }
    };
}

macro_rules! HUF_DECODE_SYMBOLX1_2 {
    ($ptr:expr, $DStreamPtr:expr, $dt:expr, $dtLog:expr) => {
        if MEM_64bits() != 0 {
            HUF_DECODE_SYMBOLX1_0!($ptr, $DStreamPtr, $dt, $dtLog);
        }
    };
}

macro_rules! HUF_DECODE_SYMBOLX2_0 {
    ($ptr:expr, $DStreamPtr:expr, $dt:expr, $dtLog:expr) => {
        $ptr = $ptr
            .wrapping_offset(
                ({
                    let __t = ($ptr) as *mut ();
                    let __t2 = $dt;
                    let __t3 = $dtLog;
                    HUF_decodeSymbolX2(__t, unsafe { &mut (*$DStreamPtr) }, __t2, __t3)
                }) as isize,
            );
    };
}

macro_rules! HUF_DECODE_SYMBOLX2_1 {
    ($ptr:expr, $DStreamPtr:expr, $dt:expr, $dtLog:expr) => {
        if MEM_64bits() != 0 || 12i32 <= 12i32 {
            $ptr = $ptr
                .wrapping_offset(
                    ({
                        let __t = ($ptr) as *mut ();
                        let __t2 = $dt;
                        let __t3 = $dtLog;
                        HUF_decodeSymbolX2(
                            __t,
                            unsafe { &mut (*$DStreamPtr) },
                            __t2,
                            __t3,
                        )
                    }) as isize,
                );
        }
    };
}

macro_rules! HUF_DECODE_SYMBOLX2_2 {
    ($ptr:expr, $DStreamPtr:expr, $dt:expr, $dtLog:expr) => {
        if MEM_64bits() != 0 {
            $ptr = $ptr
                .wrapping_offset(
                    ({
                        let __t = ($ptr) as *mut ();
                        let __t2 = $dt;
                        let __t3 = $dtLog;
                        HUF_decodeSymbolX2(
                            __t,
                            unsafe { &mut (*$DStreamPtr) },
                            __t2,
                            __t3,
                        )
                    }) as isize,
                );
        }
    };
}

const HUF_ENABLE_FAST_DECODE: i32 = 1i32;

const HUF_SYMBOLVALUE_MAX: i32 = 255i32;

const HUF_TABLELOG_MAX: i32 = 12i32;

const MEM_LITTLE_ENDIAN: i32 = 1i32;

macro_rules! MIN__4 {
    ($a:expr, $b:expr) => {
        if ($a) < (($b) as u32) { $a } else { ($b) as u32 }
    };
}

macro_rules! MIN {
    ($a:expr, $b:expr) => {
        if ($a) < $b { $a } else { $b }
    };
}

macro_rules! PREFIX {
    () => {
        ZSTD_error_maxCode as i32
    };
}

macro_rules! PREFIX__6 {
    () => {
        ZSTD_error_tableLog_tooLarge as i32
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

/// disabled
macro_rules! RAWLOG {
    () => {};
}

macro_rules! UNLIKELY {
    ($x:expr) => {
        ($x) as i64
    };
}

macro_rules! ZSTD_ERROR__4 {
    () => {
        PREFIX__5!().wrapping_neg() as u64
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

macro_rules! ZSTD_ERROR__7 {
    () => {
        PREFIX__6!().wrapping_neg() as u64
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

macro_rules! ZSTD_memcpy__7 {
    ($d:expr, $s:expr, $n:expr) => {
        unsafe {
            core::ptr::copy_nonoverlapping(
                (($s) as *const ()) as *const u8,
                ($d) as *mut u8,
                (($n) as u64) as usize,
            )
        };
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
macro_rules! __get_unaligned_t__2 {
    ($ptr:expr) => {
        {
            let mut __v: u64;
            let __get_unaligned_ctrl_type: Option<&u64> = None;
            let mut __get_unaligned_val: u64 = 0u64;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (($ptr) as *mut ()) as *const u8,
                    core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
                    (core::mem::size_of::<u64>() as u64) as usize,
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

/// __put_unaligned_t - write an unaligned value to memory.
/// @type:	the type of the value to store.
/// @val:	the value to store.
/// @ptr:	the pointer to store to.
///
/// Use memcpy to affect an unaligned type sized store avoiding undefined
/// behavior from approaches like type punning that require -fno-strict-aliasing
/// in order to be correct. The void* cast silences ubsan warnings.
macro_rules! __put_unaligned_t__4 {
    ($val:expr, $ptr:expr) => {
        let mut __put_unaligned_val: u16 = $val;
        unsafe {
            core::ptr::copy_nonoverlapping(
                core::ptr::addr_of_mut!(__put_unaligned_val) as *const u8,
                (($ptr) as *mut ()) as *mut u8,
                (core::mem::size_of::<u16>() as u64) as usize,
            )
        };
    };
}

macro_rules! get_unaligned {
    ($ptr:expr) => {
        __get_unaligned_t__2!($ptr)
    };
}

macro_rules! put_unaligned {
    ($val:expr, $ptr:expr) => {
        __put_unaligned_t__2!($val, $ptr);
    };
}

macro_rules! put_unaligned__3 {
    ($val:expr, $ptr:expr) => {
        __put_unaligned_t__4!($val, $ptr);
    };
}

unsafe extern "C" {
    #[link_name = "memcpy"]
    fn __builtin_memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    #[link_name = "memset"]
    fn __builtin_memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn HUF_readStats_wksp(
        arg0: *mut u8,
        arg1: u64,
        arg2: *mut u32,
        arg3: *mut u32,
        arg4: *mut u32,
        arg5: *const (),
        arg6: u64,
        arg7: *mut (),
        arg8: u64,
        arg9: i32,
    ) -> u64;
}

// FORCE_INLINE_TEMPLATE is used to define C "templates", which take constant
// parameters. They must be inlined for the compiler to eliminate the constant
// branches.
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
fn ZSTD_maybeNullPtrAdd(ptr: *mut u8, add: i64) -> *mut u8 {
    if add > 0 { ptr.wrapping_offset(add as isize) } else { ptr }
}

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

fn MEM_isLittleEndian() -> u32 {
    MEM_LITTLE_ENDIAN as u32
}

fn MEM_read64(memPtr: *const ()) -> u64 {
    get_unaligned!(memPtr as *const u64)
}

fn MEM_write16(memPtr: *mut (), value: u16) {
    put_unaligned__3!(value, memPtr as *mut u16);
}

const ZSTD_error_GENERIC: u32 = 1;

const ZSTD_error_corruption_detected: u32 = 20;

const ZSTD_error_tableLog_tooLarge: u32 = 44;

const ZSTD_error_dstSize_tooSmall: u32 = 70;

const ZSTD_error_srcSize_wrong: u32 = 72;

const ZSTD_error_maxCode: u32 = 120;

const BIT_DStream_unfinished: u32 = 0;

const BIT_DStream_endOfBuffer: u32 = 1;

const BIT_DStream_completed: u32 = 2;

const BIT_DStream_overflow: u32 = 3;

const HUF_flags_bmi2: u32 = 1;

const HUF_flags_disableFast: u32 = 32;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

fn MEM_write64(memPtr: *mut (), value: u64) {
    put_unaligned!(value, memPtr as *mut u64);
}

fn MEM_readLE16(memPtr: *const ()) -> u16 {
    get_unaligned_le16(memPtr)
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

// check and forward error code
unsafe extern "C" fn _force_has_format_string(format: *const u8, mut __va_args: ...) {
    format;
}

fn ZSTD_countLeadingZeros32(val: u32) -> u32 {
    0i32;
    (val.leading_zeros() as i32) as u32
}

fn ZSTD_countTrailingZeros64(val: u64) -> u32 {
    0i32;
    (val.trailing_zeros() as i32) as u32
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

fn BIT_reloadDStream_internal(bitD: &mut __SlateRecord_bitstream_h_84) -> u32 {
    0i32;
    (*bitD).ptr = (*bitD).ptr
        .wrapping_offset(-(((*bitD).bitsConsumed >> 3i32) as isize));
    0i32;
    (*bitD).bitsConsumed &= 7;
    (*bitD).bitContainer = MEM_readLEST((*bitD).ptr as *const ());
    BIT_DStream_unfinished
}

fn BIT_reloadDStreamFast(bitD: &mut __SlateRecord_bitstream_h_84) -> u32 {
    if UNLIKELY!((*bitD).ptr < (*bitD).limitPtr) != 0 {
        return BIT_DStream_overflow;
    }
    BIT_reloadDStream_internal(bitD)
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

static zeroFilled: u64 = 0;

fn BIT_endOfDStream(DStream: &__SlateRecord_bitstream_h_84) -> u32 {
    ((*DStream).ptr == (*DStream).start
        && ((*DStream).bitsConsumed as u64)
            == (core::mem::size_of::<u64>() as u64).wrapping_mul(8)) as u32
}

// Dependencies
// ZSTD_memcpy, ZSTD_memset
// BIT_*
// to compress headers
// ZSTD_highbit32, ZSTD_countTrailingZeros64
// Constants
// Macros
// When DYNAMIC_BMI2 is enabled, fast decoders are only called when bmi2 is
// supported at runtime, so we can add the BMI2 target attribute.
// When it is disabled, we will still get BMI2 if it is enabled statically.
// Error Management
// Byte alignment for workSpace management
/// These two optional macros force the use one way or another of the two
/// Huffman decompression implementations. You can't force in both directions
/// at the same time.
/// BMI2 Variant Wrappers
/// -
///
///  generic DTableDesc
///
/// -
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_huf_decompress_c_138 {
    maxTableLog: u8,
    tableType: u8,
    tableLog: u8,
    reserved: u8,
}

impl __SlateRecord_huf_decompress_c_138 {
    const ZERO: Self = Self {
        maxTableLog: 0u8,
        tableType: 0u8,
        tableLog: 0u8,
        reserved: 0u8,
    };
}

fn HUF_getDTableDesc(table: *const u32) -> __SlateRecord_huf_decompress_c_138 {
    let mut dtd: __SlateRecord_huf_decompress_c_138 = __SlateRecord_huf_decompress_c_138::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(dtd) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize) };
    }
    ZSTD_memcpy!(
        core::ptr::addr_of_mut!(dtd),
        table,
        core::mem::size_of::<__SlateRecord_huf_decompress_c_138>() as u64
    );
    return dtd;
}

fn HUF_initFastDStream(ip: *const u8) -> u64 {
    let lastByte: u8 = unsafe { *ip.wrapping_offset(7 as isize) };
    let bitsConsumed: u64 = (if lastByte != 0 {
        8u32.wrapping_sub(ZSTD_highbit32(lastByte as u32))
    } else {
        0u32
    }) as u64;
    let value: u64 = MEM_readLEST(ip as *const ()) | 1;
    0i32;
    0i32;
    value << bitsConsumed
}

/// The input/output arguments to the Huffman fast decoding loop:
///
/// ip [in/out] - The input pointers, must be updated to reflect what is consumed.
/// op [in/out] - The output pointers, must be updated to reflect what is written.
/// bits [in/out] - The bitstream containers, must be updated to reflect the current state.
/// dt [in] - The decoding table.
/// ilowest [in] - The beginning of the valid range of the input. Decoders may read
///                down to this pointer. It may be below iend[0].
/// oend [in] - The end of the output stream. op[3] must not cross oend.
/// iend [in] - The end of each input stream. ip[i] may cross iend[i],
///             as long as it is above ilowest, but that indicates corruption.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_huf_decompress_c_170 {
    ip: [*const u8; 4],
    op: [*mut u8; 4],
    bits: [u64; 4],
    dt: *const (),
    ilowest: *const u8,
    oend: *mut u8,
    iend: [*const u8; 4],
}

impl __SlateRecord_huf_decompress_c_170 {
    const ZERO: Self = Self {
        ip: [core::ptr::null(); 4],
        op: [core::ptr::null_mut(); 4],
        bits: [0u64; 4],
        dt: core::ptr::null(),
        ilowest: core::ptr::null(),
        oend: core::ptr::null_mut(),
        iend: [core::ptr::null(); 4],
    };
}

/// Initializes args for the fast decoding loop.
/// @returns 1 on success
///          0 if the fallback implementation should be used.
///          Or an error code on failure.
fn HUF_DecompressFastArgs_init(
    args: *mut __SlateRecord_huf_decompress_c_170,
    dst: *mut (),
    dstSize: u64,
    src: *const (),
    srcSize: u64,
    DTable: *const u32,
) -> u64 {
    let mut __slate_compound_0: __SlateRecord_huf_decompress_c_138 = unsafe {
        core::mem::zeroed()
    };
    let dt: *const () = DTable.wrapping_offset(1 as isize) as *const ();
    let dtLog: u32 = unsafe {
        (*{
            __slate_compound_0 = HUF_getDTableDesc(DTable);
            core::ptr::addr_of_mut!(__slate_compound_0)
        }).tableLog as u32
    };
    let istart: *const u8 = src as *const u8;
    let oend: *mut u8 = ZSTD_maybeNullPtrAdd(dst as *mut u8, dstSize as i64);
    // The fast decoding loop assumes 64-bit little-endian.
    // This condition is false on x32.
    if MEM_isLittleEndian() == 0 || MEM_32bits() != 0 {
        return 0;
    }
    // Avoid nullptr addition
    if dstSize == 0 {
        return 0;
    }
    0i32;
    // strict minimum : jump table + 1 byte per stream
    if srcSize < 10 {
        return ERROR!();
    }
    // Must have at least 8 bytes per stream because we don't handle initializing smaller bit containers.
    // If table log is not correct at this point, fallback to the old decoder.
    // On small inputs we don't have enough data to trigger the fast loop, so use the old decoder.
    if dtLog != (HUF_DECODER_FAST_TABLELOG as u32) {
        return 0;
    }
    // Read the jump table.
    let length1: u64 = MEM_readLE16(istart as *const ()) as u64;
    let length2: u64 = MEM_readLE16(istart.wrapping_offset(2 as isize) as *const ())
        as u64;
    let length3: u64 = MEM_readLE16(istart.wrapping_offset(4 as isize) as *const ())
        as u64;
    let length4: u64 = srcSize
        .wrapping_sub(
            length1.wrapping_add(length2).wrapping_add(length3).wrapping_add(6),
        );
    unsafe {
        *(*args).iend.as_mut_ptr().wrapping_offset(0 as isize) = istart
            .wrapping_offset(6 as isize);
    } // jumpTable
    unsafe {
        *(*args).iend.as_mut_ptr().wrapping_offset(1 as isize) = (*(*args).iend
                .as_mut_ptr()
                .wrapping_offset(0 as isize))
            .wrapping_offset(length1 as isize);
        *(*args).iend.as_mut_ptr().wrapping_offset(2 as isize) = (*(*args).iend
                .as_mut_ptr()
                .wrapping_offset(1 as isize))
            .wrapping_offset(length2 as isize);
        *(*args).iend.as_mut_ptr().wrapping_offset(3 as isize) = (*(*args).iend
                .as_mut_ptr()
                .wrapping_offset(2 as isize))
            .wrapping_offset(length3 as isize);
    }
    // HUF_initFastDStream() requires this, and this small of an input
    // won't benefit from the ASM loop anyways.
    if length1 < 8 || length2 < 8 || length3 < 8 || length4 < 8 {
        return 0;
    }
    if length4 > srcSize {
        return ERROR!();
    } // overflow
    // ip[] contains the position that is currently loaded into bits[].
    unsafe {
        *(*args).ip.as_mut_ptr().wrapping_offset(0 as isize) = (*(*args).iend
                .as_mut_ptr()
                .wrapping_offset(1 as isize))
            .wrapping_offset(-((core::mem::size_of::<u64>() as u64) as isize));
        *(*args).ip.as_mut_ptr().wrapping_offset(1 as isize) = (*(*args).iend
                .as_mut_ptr()
                .wrapping_offset(2 as isize))
            .wrapping_offset(-((core::mem::size_of::<u64>() as u64) as isize));
        *(*args).ip.as_mut_ptr().wrapping_offset(2 as isize) = (*(*args).iend
                .as_mut_ptr()
                .wrapping_offset(3 as isize))
            .wrapping_offset(-((core::mem::size_of::<u64>() as u64) as isize));
        *(*args).ip.as_mut_ptr().wrapping_offset(3 as isize) = (src as *const u8)
            .wrapping_offset(srcSize as isize)
            .wrapping_offset(-((core::mem::size_of::<u64>() as u64) as isize));
    }
    // op[] contains the output pointers.
    unsafe {
        *(*args).op.as_mut_ptr().wrapping_offset(0 as isize) = dst as *mut u8;
        *(*args).op.as_mut_ptr().wrapping_offset(1 as isize) = (*(*args).op
                .as_mut_ptr()
                .wrapping_offset(0 as isize))
            .wrapping_offset((dstSize.wrapping_add(3) / 4) as isize);
        *(*args).op.as_mut_ptr().wrapping_offset(2 as isize) = (*(*args).op
                .as_mut_ptr()
                .wrapping_offset(1 as isize))
            .wrapping_offset((dstSize.wrapping_add(3) / 4) as isize);
        *(*args).op.as_mut_ptr().wrapping_offset(3 as isize) = (*(*args).op
                .as_mut_ptr()
                .wrapping_offset(2 as isize))
            .wrapping_offset((dstSize.wrapping_add(3) / 4) as isize);
    }
    // No point to call the ASM loop for tiny outputs.
    if (unsafe { *(*args).op.as_mut_ptr().wrapping_offset(3 as isize) }) >= oend {
        return 0;
    }
    // bits[] is the bit container.
    // It is read from the MSB down to the LSB.
    // It is shifted left as it is read, and zeros are
    // shifted in. After the lowest valid bit a 1 is
    // set, so that CountTrailingZeros(bits[]) can be used
    // to count how many bits we've consumed.
    unsafe {
        *(*args).bits.as_mut_ptr().wrapping_offset(0 as isize) = HUF_initFastDStream(
            *(*args).ip.as_mut_ptr().wrapping_offset(0 as isize),
        );
        *(*args).bits.as_mut_ptr().wrapping_offset(1 as isize) = HUF_initFastDStream(
            *(*args).ip.as_mut_ptr().wrapping_offset(1 as isize),
        );
        *(*args).bits.as_mut_ptr().wrapping_offset(2 as isize) = HUF_initFastDStream(
            *(*args).ip.as_mut_ptr().wrapping_offset(2 as isize),
        );
        *(*args).bits.as_mut_ptr().wrapping_offset(3 as isize) = HUF_initFastDStream(
            *(*args).ip.as_mut_ptr().wrapping_offset(3 as isize),
        );
    }
    // The decoders must be sure to never read beyond ilowest.
    // This is lower than iend[0], but allowing decoders to read
    // down to ilowest can allow an extra iteration or two in the
    // fast loop.
    unsafe {
        (*args).ilowest = istart;
        (*args).oend = oend;
        (*args).dt = dt;
    }
    1
}

fn HUF_initRemainingDStream(
    bit: &mut __SlateRecord_bitstream_h_84,
    args: *const __SlateRecord_huf_decompress_c_170,
    stream: i32,
    segmentEnd: *mut u8,
) -> u64 {
    // Validate that we haven't overwritten.
    if (unsafe { *(*args).op.as_ptr().wrapping_offset(stream as isize) }) > segmentEnd {
        return ERROR!();
    }
    // Validate that we haven't read beyond iend[].
    // Note that ip[] may be < iend[] because the MSB is
    // the next bit to read, and we may have consumed 100%
    // of the stream, so down to iend[i] - 8 is valid.
    if unsafe {
        *(*args).ip.as_ptr().wrapping_offset(stream as isize)
            < (*(*args).iend.as_ptr().wrapping_offset(stream as isize))
                .wrapping_offset(-(8 as isize))
    } {
        return ERROR!();
    }
    // Construct the BIT_DStream_t.
    0i32;
    (*bit).bitContainer = MEM_readLEST(
        unsafe { *(*args).ip.as_ptr().wrapping_offset(stream as isize) as *const () },
    );
    (*bit).bitsConsumed = ZSTD_countTrailingZeros64(
        unsafe { *(*args).bits.as_ptr().wrapping_offset(stream as isize) },
    );
    (*bit).start = unsafe { (*args).ilowest as *const u8 };
    (*bit).limitPtr = (*bit).start
        .wrapping_offset((core::mem::size_of::<u64>() as u64) as isize);
    (*bit).ptr = unsafe {
        *(*args).ip.as_ptr().wrapping_offset(stream as isize) as *const u8
    };
    0
}

// Calls X(N) for each stream 0, 1, 2, 3.
// Calls X(N, var) for each stream 0, 1, 2, 3.
/// -
///
///  single-symbol decoding
///
/// -
/// single-symbol decoding
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_huf_decompress_c_326 {
    nbBits: u8,
    byte: u8,
}

impl __SlateRecord_huf_decompress_c_326 {
    const ZERO: Self = Self {
        nbBits: 0u8,
        byte: 0u8,
    };
}

/// Packs 4 HUF_DEltX1 structs into a U64. This is used to lay down 4 entries at
/// a time.
fn HUF_DEltX1_set4(symbol: u8, nbBits: u8) -> u64 {
    let mut D4: u64 = if MEM_isLittleEndian() != 0 {
        ((symbol as i32) << 8i32).wrapping_add(nbBits as i32) as u64
    } else {
        (symbol as i32).wrapping_add((nbBits as i32) << 8i32) as u64
    };
    0i32;
    D4 = D4.wrapping_mul(0x0001000100010001);
    D4
}

/// Increase the tableLog to targetTableLog and rescales the stats.
/// If tableLog > targetTableLog this is a no-op.
/// @returns New tableLog
fn HUF_rescaleStats(
    huffWeight: *mut u8,
    rankVal: *mut u32,
    nbSymbols: u32,
    tableLog: u32,
    targetTableLog: u32,
) -> u32 {
    if tableLog > targetTableLog {
        return tableLog;
    }
    if tableLog < targetTableLog {
        let scale: u32 = targetTableLog.wrapping_sub(tableLog);
        let mut s: u32 = 0;
        // Increase the weight for all non-zero probability symbols by scale.
        s = 0;
        while s < nbSymbols {
            unsafe {
                *huffWeight.wrapping_offset(s as isize) = (*huffWeight
                        .wrapping_offset(s as isize) as i32)
                    .wrapping_add(
                        ((if (*huffWeight.wrapping_offset(s as isize) as i32) == 0 {
                            0u32
                        } else {
                            scale
                        }) as u8) as i32,
                    ) as u8;
            }
            s = s.wrapping_add(1);
        }
        // Update rankVal to reflect the new weights.
        // All weights except 0 get moved to weight + scale.
        // Weights [1, scale] are empty.
        s = targetTableLog;
        while s > scale {
            unsafe {
                *rankVal.wrapping_offset(s as isize) = *rankVal
                    .wrapping_offset(s.wrapping_sub(scale) as isize);
            }
            s = s.wrapping_sub(1);
        }
        s = scale;
        while s > 0 {
            unsafe {
                *rankVal.wrapping_offset(s as isize) = 0;
            }
            s = s.wrapping_sub(1);
        }
    }
    targetTableLog
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_huf_decompress_c_374 {
    rankVal: [u32; 13],
    rankStart: [u32; 13],
    statsWksp: [u32; 219],
    symbols: [u8; 256],
    huffWeight: [u8; 256],
}

#[unsafe(no_mangle)]
extern "C" fn HUF_readDTableX1_wksp(
    DTable: *mut u32,
    src: *const (),
    srcSize: u64,
    workSpace: *mut (),
    wkspSize: u64,
    flags: i32,
) -> u64 {
    let mut tableLog: u32 = 0;
    let mut nbSymbols: u32 = 0;
    let mut iSize: u64 = 0;
    let dtPtr: *mut () = DTable.wrapping_offset(1 as isize) as *mut ();
    let dt: *mut __SlateRecord_huf_decompress_c_326 = dtPtr
        as *mut __SlateRecord_huf_decompress_c_326;
    let wksp: *mut __SlateRecord_huf_decompress_c_374 = workSpace
        as *mut __SlateRecord_huf_decompress_c_374;
    DEBUG_STATIC_ASSERT!();
    if (core::mem::size_of::<__SlateRecord_huf_decompress_c_374>() as u64) > wkspSize {
        return ERROR__5!();
    }
    DEBUG_STATIC_ASSERT!();
    // ZSTD_memset(huffWeight, 0, sizeof(huffWeight));
    //
    // is not necessary, even though some analyzer complain ...
    iSize = unsafe {
        HUF_readStats_wksp(
            (*wksp).huffWeight.as_mut_ptr(),
            HUF_SYMBOLVALUE_MAX.wrapping_add(1) as u64,
            (*wksp).rankVal.as_mut_ptr(),
            core::ptr::addr_of_mut!(nbSymbols),
            core::ptr::addr_of_mut!(tableLog),
            src,
            srcSize,
            (*wksp).statsWksp.as_mut_ptr() as *mut (),
            core::mem::size_of::<[u32; 219]>() as u64,
            flags,
        )
    };
    if ERR_isError(iSize) != 0 {
        return iSize;
    }
    // Table header
    let mut dtd: __SlateRecord_huf_decompress_c_138 = HUF_getDTableDesc(
        DTable as *const u32,
    );
    let maxTableLog: u32 = (dtd.maxTableLog as i32).wrapping_add(1) as u32;
    let targetTableLog: u32 = MIN__4!(maxTableLog, 11i32);
    tableLog = unsafe {
        HUF_rescaleStats(
            (*wksp).huffWeight.as_mut_ptr(),
            (*wksp).rankVal.as_mut_ptr(),
            nbSymbols,
            tableLog,
            targetTableLog,
        )
    };
    if tableLog > ((dtd.maxTableLog as i32).wrapping_add(1) as u32) {
        return ERROR__5!();
    } // DTable too small, Huffman tree cannot fit in
    dtd.tableType = 0;
    dtd.tableLog = tableLog as u8;
    ZSTD_memcpy!(
        DTable,
        core::ptr::addr_of_mut!(dtd),
        core::mem::size_of::<__SlateRecord_huf_decompress_c_138>() as u64
    );
    // Compute symbols and rankStart given rankVal:
    //
    // rankVal already contains the number of values of each weight.
    //
    // symbols contains the symbols ordered by weight. First are the rankVal[0]
    // weight 0 symbols, followed by the rankVal[1] weight 1 symbols, and so on.
    // symbols[0] is filled (but unused) to avoid a branch.
    //
    // rankStart contains the offset where each rank belongs in the DTable.
    // rankStart[0] is not filled because there are no entries in the table for
    // weight 0.
    let mut n: i32 = 0;
    let mut nextRankStart: u32 = 0;
    let unroll: i32 = 4;
    let nLimit: i32 = (nbSymbols as i32).wrapping_sub(unroll).wrapping_add(1);
    n = 0;
    while n < (tableLog as i32).wrapping_add(1) {
        let curr: u32 = nextRankStart;
        nextRankStart = nextRankStart
            .wrapping_add(
                unsafe { *(*wksp).rankVal.as_mut_ptr().wrapping_offset(n as isize) },
            );
        unsafe {
            *(*wksp).rankStart.as_mut_ptr().wrapping_offset(n as isize) = curr;
        }
        n = n.wrapping_add(1);
    }
    n = 0;
    while n < nLimit {
        for u in 0..unroll {
            let w: u64 = unsafe {
                *(*wksp).huffWeight
                    .as_mut_ptr()
                    .wrapping_offset(n.wrapping_add(u) as isize) as u64
            };
            let __v1: *mut u32 = unsafe {
                (*wksp).rankStart.as_mut_ptr().wrapping_offset(w as isize)
            };
            let __v2: u32 = unsafe { *__v1 };
            unsafe {
                *__v1 = __v2.wrapping_add(1);
                *(*wksp).symbols.as_mut_ptr().wrapping_offset(__v2 as isize) = n
                    .wrapping_add(u) as u8;
            }
        }
        n = n.wrapping_add(unroll);
    }
    while n < (nbSymbols as i32) {
        let w: u64 = unsafe {
            *(*wksp).huffWeight.as_mut_ptr().wrapping_offset(n as isize) as u64
        };
        let __v5: *mut u32 = unsafe {
            (*wksp).rankStart.as_mut_ptr().wrapping_offset(w as isize)
        };
        let __v6: u32 = unsafe { *__v5 };
        unsafe {
            *__v5 = __v6.wrapping_add(1);
            *(*wksp).symbols.as_mut_ptr().wrapping_offset(__v6 as isize) = n as u8;
        }
        n = n.wrapping_add(1);
    }
    // fill DTable
    // We fill all entries of each weight in order.
    // That way length is a constant for each iteration of the outer loop.
    // We can switch based on the length to a different inner loop which is
    // optimized for that particular case.
    let mut w: u32 = 0;
    let mut symbol: i32 = unsafe {
        *(*wksp).rankVal.as_mut_ptr().wrapping_offset(0 as isize) as i32
    };
    let mut rankStart: i32 = 0;
    w = 1;
    while w < tableLog.wrapping_add(1) {
        let symbolCount: i32 = unsafe {
            *(*wksp).rankVal.as_mut_ptr().wrapping_offset(w as isize) as i32
        };
        let length: i32 = 1i32 << w >> 1i32;
        let mut uStart: i32 = rankStart;
        let nbBits: u8 = tableLog.wrapping_add(1).wrapping_sub(w) as u8;
        let mut u: i32 = 0;
        match length {
            1 => {
                for s in 0..symbolCount {
                    let mut D: __SlateRecord_huf_decompress_c_326 = __SlateRecord_huf_decompress_c_326::ZERO;
                    {
                        let __slate_auto_bytes = (core::ptr::addr_of_mut!(D) as *mut _)
                            as *mut u8;
                        unsafe {
                            core::ptr::write_bytes(
                                __slate_auto_bytes.add(0usize),
                                0u8,
                                2usize,
                            )
                        };
                    }
                    D.byte = unsafe {
                        *(*wksp).symbols
                            .as_mut_ptr()
                            .wrapping_offset(symbol.wrapping_add(s) as isize)
                    };
                    D.nbBits = nbBits;
                    unsafe {
                        *dt.wrapping_offset(uStart as isize) = D;
                    }
                    uStart = uStart.wrapping_add(1);
                }
            }
            2 => {
                for s in 0..symbolCount {
                    let mut D: __SlateRecord_huf_decompress_c_326 = __SlateRecord_huf_decompress_c_326::ZERO;
                    {
                        let __slate_auto_bytes = (core::ptr::addr_of_mut!(D) as *mut _)
                            as *mut u8;
                        unsafe {
                            core::ptr::write_bytes(
                                __slate_auto_bytes.add(0usize),
                                0u8,
                                2usize,
                            )
                        };
                    }
                    D.byte = unsafe {
                        *(*wksp).symbols
                            .as_mut_ptr()
                            .wrapping_offset(symbol.wrapping_add(s) as isize)
                    };
                    D.nbBits = nbBits;
                    unsafe {
                        *dt.wrapping_offset(uStart.wrapping_add(0) as isize) = D;
                        *dt.wrapping_offset(uStart.wrapping_add(1) as isize) = D;
                    }
                    uStart = uStart.wrapping_add(2);
                }
            }
            4 => {
                for s in 0..symbolCount {
                    let D4: u64 = HUF_DEltX1_set4(
                        unsafe {
                            *(*wksp).symbols
                                .as_mut_ptr()
                                .wrapping_offset(symbol.wrapping_add(s) as isize)
                        },
                        nbBits,
                    );
                    MEM_write64(dt.wrapping_offset(uStart as isize) as *mut (), D4);
                    uStart = uStart.wrapping_add(4);
                }
            }
            8 => {
                for s in 0..symbolCount {
                    let D4: u64 = HUF_DEltX1_set4(
                        unsafe {
                            *(*wksp).symbols
                                .as_mut_ptr()
                                .wrapping_offset(symbol.wrapping_add(s) as isize)
                        },
                        nbBits,
                    );
                    MEM_write64(dt.wrapping_offset(uStart as isize) as *mut (), D4);
                    MEM_write64(
                        dt.wrapping_offset(uStart as isize).wrapping_offset(4 as isize)
                            as *mut (),
                        D4,
                    );
                    uStart = uStart.wrapping_add(8);
                }
            }
            _ => {
                for s in 0..symbolCount {
                    let D4: u64 = HUF_DEltX1_set4(
                        unsafe {
                            *(*wksp).symbols
                                .as_mut_ptr()
                                .wrapping_offset(symbol.wrapping_add(s) as isize)
                        },
                        nbBits,
                    );
                    u = 0;
                    while u < length {
                        MEM_write64(
                            dt
                                .wrapping_offset(uStart as isize)
                                .wrapping_offset(u as isize)
                                .wrapping_offset(0 as isize) as *mut (),
                            D4,
                        );
                        MEM_write64(
                            dt
                                .wrapping_offset(uStart as isize)
                                .wrapping_offset(u as isize)
                                .wrapping_offset(4 as isize) as *mut (),
                            D4,
                        );
                        MEM_write64(
                            dt
                                .wrapping_offset(uStart as isize)
                                .wrapping_offset(u as isize)
                                .wrapping_offset(8 as isize) as *mut (),
                            D4,
                        );
                        MEM_write64(
                            dt
                                .wrapping_offset(uStart as isize)
                                .wrapping_offset(u as isize)
                                .wrapping_offset(12 as isize) as *mut (),
                            D4,
                        );
                        u = u.wrapping_add(16);
                    }
                    0i32;
                    uStart = uStart.wrapping_add(length);
                }
            }
        }
        symbol = symbol.wrapping_add(symbolCount);
        rankStart = rankStart.wrapping_add(symbolCount.wrapping_mul(length));
        w = w.wrapping_add(1);
    }
    iSize
}

#[inline(always)]
fn HUF_decodeSymbolX1(
    Dstream: &mut __SlateRecord_bitstream_h_84,
    dt: *const __SlateRecord_huf_decompress_c_326,
    dtLog: u32,
) -> u8 {
    let val: u64 = BIT_lookBitsFast(Dstream, dtLog); // note : dtLog >= 1
    let c: u8 = unsafe { (*dt.wrapping_offset(val as isize)).byte };
    {
        let __t0 = unsafe { (*dt.wrapping_offset(val as isize)).nbBits as u32 };
        BIT_skipBits(Dstream, __t0)
    };
    c
}

#[inline(always)]
fn HUF_decodeStreamX1(
    mut p: *mut u8,
    bitDPtr: &mut __SlateRecord_bitstream_h_84,
    pEnd: *mut u8,
    mut dt: *const __SlateRecord_huf_decompress_c_326,
    mut dtLog: u32,
) -> u64 {
    let pStart: *mut u8 = p;
    // up to 4 symbols at a time
    if (unsafe { pEnd.offset_from(p as *mut u8) as i64 }) > 3 {
        while ((BIT_reloadDStream(bitDPtr) == BIT_DStream_unfinished) as i32)
            & ((p < pEnd.wrapping_offset(-(3 as isize))) as i32) != 0 {
            HUF_DECODE_SYMBOLX1_2!(
                p,
                bitDPtr as *mut __SlateRecord_bitstream_h_84,
                dt,
                dtLog
            );
            HUF_DECODE_SYMBOLX1_1!(
                p,
                bitDPtr as *mut __SlateRecord_bitstream_h_84,
                dt,
                dtLog
            );
            HUF_DECODE_SYMBOLX1_2!(
                p,
                bitDPtr as *mut __SlateRecord_bitstream_h_84,
                dt,
                dtLog
            );
            HUF_DECODE_SYMBOLX1_0!(
                p,
                bitDPtr as *mut __SlateRecord_bitstream_h_84,
                dt,
                dtLog
            );
        }
    } else {
        BIT_reloadDStream(bitDPtr);
    }
    // [0-3] symbols remaining
    if MEM_32bits() != 0 {
        while ((BIT_reloadDStream(bitDPtr) == BIT_DStream_unfinished) as i32)
            & ((p < pEnd) as i32) != 0 {
            HUF_DECODE_SYMBOLX1_0!(
                p,
                bitDPtr as *mut __SlateRecord_bitstream_h_84,
                dt,
                dtLog
            );
        }
    }
    // no more data to retrieve from bitstream, no need to reload
    while p < pEnd {
        HUF_DECODE_SYMBOLX1_0!(
            p,
            bitDPtr as *mut __SlateRecord_bitstream_h_84,
            dt,
            dtLog
        );
    }
    unsafe { (pEnd.offset_from(pStart as *mut u8) as i64) as u64 }
}

#[inline(always)]
fn HUF_decompress1X1_usingDTable_internal_body(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    let op: *mut u8 = dst as *mut u8;
    let oend: *mut u8 = ZSTD_maybeNullPtrAdd(op, dstSize as i64);
    let dtPtr: *const () = DTable.wrapping_offset(1 as isize) as *const ();
    let dt: *const __SlateRecord_huf_decompress_c_326 = dtPtr
        as *const __SlateRecord_huf_decompress_c_326;
    let mut bitD: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bitD) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let dtd: __SlateRecord_huf_decompress_c_138 = HUF_getDTableDesc(DTable);
    let dtLog: u32 = dtd.tableLog as u32;
    CHECK_F!(BIT_initDStream(&mut bitD, cSrc, cSrcSize));
    HUF_decodeStreamX1(op, &mut bitD, oend, dt, dtLog);
    if BIT_endOfDStream(&bitD) == 0 {
        return ERROR!();
    }
    dstSize
}

/// HUF_decompress4X1_usingDTable_internal_body():
/// Conditions :
/// @dstSize >= 6
#[inline(always)]
fn HUF_decompress4X1_usingDTable_internal_body(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    // Check
    if cSrcSize < 10 {
        return ERROR!();
    } // strict minimum : jump table + 1 byte per stream
    if dstSize < 6 {
        return ERROR!();
    } // stream 4-split doesn't work
    let istart: *const u8 = cSrc as *const u8;
    let ostart: *mut u8 = dst as *mut u8;
    let oend: *mut u8 = ostart.wrapping_offset(dstSize as isize);
    let olimit: *mut u8 = oend.wrapping_offset(-(3 as isize));
    let dtPtr: *const () = DTable.wrapping_offset(1 as isize) as *const ();
    let mut dt: *const __SlateRecord_huf_decompress_c_326 = dtPtr
        as *const __SlateRecord_huf_decompress_c_326;
    // Init
    let mut bitD1: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bitD1) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let mut bitD2: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bitD2) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let mut bitD3: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bitD3) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let mut bitD4: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bitD4) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let length1: u64 = MEM_readLE16(istart as *const ()) as u64;
    let length2: u64 = MEM_readLE16(istart.wrapping_offset(2 as isize) as *const ())
        as u64;
    let length3: u64 = MEM_readLE16(istart.wrapping_offset(4 as isize) as *const ())
        as u64;
    let length4: u64 = cSrcSize
        .wrapping_sub(
            length1.wrapping_add(length2).wrapping_add(length3).wrapping_add(6),
        );
    let istart1: *const u8 = istart.wrapping_offset(6 as isize); // jumpTable
    let istart2: *const u8 = istart1.wrapping_offset(length1 as isize);
    let istart3: *const u8 = istart2.wrapping_offset(length2 as isize);
    let istart4: *const u8 = istart3.wrapping_offset(length3 as isize);
    let segmentSize: u64 = dstSize.wrapping_add(3) / 4;
    let opStart2: *mut u8 = ostart.wrapping_offset(segmentSize as isize);
    let opStart3: *mut u8 = opStart2.wrapping_offset(segmentSize as isize);
    let opStart4: *mut u8 = opStart3.wrapping_offset(segmentSize as isize);
    let mut op1: *mut u8 = ostart;
    let mut op2: *mut u8 = opStart2;
    let mut op3: *mut u8 = opStart3;
    let mut op4: *mut u8 = opStart4;
    let dtd: __SlateRecord_huf_decompress_c_138 = HUF_getDTableDesc(DTable);
    let mut dtLog: u32 = dtd.tableLog as u32;
    let mut endSignal: u32 = 1;
    if length4 > cSrcSize {
        return ERROR!();
    } // overflow
    if opStart4 > oend {
        return ERROR!();
    } // overflow
    0i32; // validated above
    CHECK_F!(BIT_initDStream(&mut bitD1, istart1 as *const (), length1));
    CHECK_F!(BIT_initDStream(&mut bitD2, istart2 as *const (), length2));
    CHECK_F!(BIT_initDStream(&mut bitD3, istart3 as *const (), length3));
    CHECK_F!(BIT_initDStream(&mut bitD4, istart4 as *const (), length4));
    // up to 16 symbols per loop (4 symbols per stream) in 64-bit mode
    if (unsafe { (oend.offset_from(op4 as *mut u8) as i64) as u64 })
        >= (core::mem::size_of::<u64>() as u64) {
        while endSignal & (((op4 < olimit) as i32) as u32) != 0 {
            HUF_DECODE_SYMBOLX1_2!(op1, core::ptr::addr_of_mut!(bitD1), dt, dtLog);
            HUF_DECODE_SYMBOLX1_2!(op2, core::ptr::addr_of_mut!(bitD2), dt, dtLog);
            HUF_DECODE_SYMBOLX1_2!(op3, core::ptr::addr_of_mut!(bitD3), dt, dtLog);
            HUF_DECODE_SYMBOLX1_2!(op4, core::ptr::addr_of_mut!(bitD4), dt, dtLog);
            HUF_DECODE_SYMBOLX1_1!(op1, core::ptr::addr_of_mut!(bitD1), dt, dtLog);
            HUF_DECODE_SYMBOLX1_1!(op2, core::ptr::addr_of_mut!(bitD2), dt, dtLog);
            HUF_DECODE_SYMBOLX1_1!(op3, core::ptr::addr_of_mut!(bitD3), dt, dtLog);
            HUF_DECODE_SYMBOLX1_1!(op4, core::ptr::addr_of_mut!(bitD4), dt, dtLog);
            HUF_DECODE_SYMBOLX1_2!(op1, core::ptr::addr_of_mut!(bitD1), dt, dtLog);
            HUF_DECODE_SYMBOLX1_2!(op2, core::ptr::addr_of_mut!(bitD2), dt, dtLog);
            HUF_DECODE_SYMBOLX1_2!(op3, core::ptr::addr_of_mut!(bitD3), dt, dtLog);
            HUF_DECODE_SYMBOLX1_2!(op4, core::ptr::addr_of_mut!(bitD4), dt, dtLog);
            HUF_DECODE_SYMBOLX1_0!(op1, core::ptr::addr_of_mut!(bitD1), dt, dtLog);
            HUF_DECODE_SYMBOLX1_0!(op2, core::ptr::addr_of_mut!(bitD2), dt, dtLog);
            HUF_DECODE_SYMBOLX1_0!(op3, core::ptr::addr_of_mut!(bitD3), dt, dtLog);
            HUF_DECODE_SYMBOLX1_0!(op4, core::ptr::addr_of_mut!(bitD4), dt, dtLog);
            endSignal &= ((BIT_reloadDStreamFast(&mut bitD1) == BIT_DStream_unfinished)
                as i32) as u32;
            endSignal &= ((BIT_reloadDStreamFast(&mut bitD2) == BIT_DStream_unfinished)
                as i32) as u32;
            endSignal &= ((BIT_reloadDStreamFast(&mut bitD3) == BIT_DStream_unfinished)
                as i32) as u32;
            endSignal &= ((BIT_reloadDStreamFast(&mut bitD4) == BIT_DStream_unfinished)
                as i32) as u32;
        }
    }
    // check corruption
    //
    // note : should not be necessary : op# advance in lock step, and we control op4.
    // but curiously, binary generated by gcc 7.2 & 7.3 with -mbmi2 runs faster when >=1 test is present
    if op1 > opStart2 {
        return ERROR!();
    }
    if op2 > opStart3 {
        return ERROR!();
    }
    if op3 > opStart4 {
        return ERROR!();
    }
    // note : op4 supposed already verified within main loop
    // finish bitStreams one by one
    HUF_decodeStreamX1(op1, &mut bitD1, opStart2, dt, dtLog);
    HUF_decodeStreamX1(op2, &mut bitD2, opStart3, dt, dtLog);
    HUF_decodeStreamX1(op3, &mut bitD3, opStart4, dt, dtLog);
    HUF_decodeStreamX1(op4, &mut bitD4, oend, dt, dtLog);
    // check
    let endCheck: u32 = BIT_endOfDStream(&bitD1) & BIT_endOfDStream(&bitD2)
        & BIT_endOfDStream(&bitD3) & BIT_endOfDStream(&bitD4);
    if endCheck == 0 {
        return ERROR!();
    }
    // decoded size
    dstSize
}

#[target_feature(enable = "lzcnt,bmi1,bmi2")]
#[unsafe(link_section = ".text.slate_distinct.huf_decompress.HUF_decompress4X1_usingDTable_internal_bmi2")]
unsafe extern "C" fn HUF_decompress4X1_usingDTable_internal_bmi2(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    HUF_decompress4X1_usingDTable_internal_body(dst, dstSize, cSrc, cSrcSize, DTable)
}

#[unsafe(link_section = ".text.slate_distinct.huf_decompress.HUF_decompress4X1_usingDTable_internal_default")]
extern "C" fn HUF_decompress4X1_usingDTable_internal_default(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    HUF_decompress4X1_usingDTable_internal_body(dst, dstSize, cSrc, cSrcSize, DTable)
}

#[target_feature(enable = "lzcnt,bmi1,bmi2")]
#[unsafe(link_section = ".text.slate_distinct.huf_decompress.HUF_decompress4X1_usingDTable_internal_fast_c_loop")]
unsafe extern "C" fn HUF_decompress4X1_usingDTable_internal_fast_c_loop(
    args: *mut __SlateRecord_huf_decompress_c_170,
) {
    let mut bits: __SlateAlign16<[u64; 4]> = __SlateAlign16([0u64; 4]);
    let mut ip: __SlateAlign16<[*const u8; 4]> = __SlateAlign16([0 as *const u8; 4]);
    let mut op: __SlateAlign16<[*mut u8; 4]> = __SlateAlign16([0 as *mut u8; 4]);
    let dtable: *const u16 = unsafe { (*args).dt as *const u16 };
    let oend: *mut u8 = unsafe { (*args).oend };
    let ilowest: *const u8 = unsafe { (*args).ilowest };
    // Copy the arguments to local variables
    unsafe {
        ZSTD_memcpy!(
            core::ptr::addr_of_mut!(bits.0),
            core::ptr::addr_of_mut!((*args).bits),
            core::mem::size_of::<[u64; 4]>() as u64
        );
        ZSTD_memcpy__3!(
            core::ptr::addr_of_mut!(ip.0) as *mut (),
            core::ptr::addr_of_mut!((*args).ip),
            core::mem::size_of::<[*const u8; 4]>() as u64
        );
        ZSTD_memcpy!(
            core::ptr::addr_of_mut!(op.0),
            core::ptr::addr_of_mut!((*args).op),
            core::mem::size_of::<[*mut u8; 4]>() as u64
        );
    }
    0i32;
    0i32;
    '__slate_break_1: loop {
        let mut olimit: *mut u8 = core::ptr::null_mut();
        // Assert loop preconditions
        for stream in 0i32..4i32 {
            0i32;
            0i32;
        }
        // Compute olimit
        // Each iteration produces 5 output symbols per stream
        let oiters: u64 = (unsafe {
            (oend.offset_from(op.0[3] as *mut u8) as i64) as u64
        }) / 5;
        // Each iteration consumes up to 11 bits * 5 = 55 bits < 7 bytes
        // per stream.
        let iiters: u64 = (unsafe {
            (ip.0[0].offset_from(ilowest as *const u8) as i64) as u64
        }) / 7;
        // We can safely run iters iterations before running bounds checks
        let iters: u64 = MIN!(oiters, iiters);
        let symbols: u64 = iters.wrapping_mul(5);
        // We can simply check that op[3] < olimit, instead of checking all
        // of our bounds, since we can't hit the other bounds until we've run
        // iters iterations, which only happens when op[3] == olimit.
        olimit = op.0[3].wrapping_offset(symbols as isize);
        // Exit fast decoding loop once we reach the end.
        if op.0[3] == olimit {
            break '__slate_break_1;
        }
        // Exit the decoding loop if any input pointer has crossed the
        // previous one. This indicates corruption, and a precondition
        // to our loop is that ip[i] >= ip[0].
        for stream in 1i32..4i32 {
            if ip.0[stream as usize] < ip.0[stream.wrapping_sub(1) as usize] {
                break '__slate_break_1;
            }
        }
        for stream in 1i32..4i32 {
            0i32;
        }
        // Manually unroll the loop because compilers don't consistently
        // unroll the inner loops, which destroys performance.
        loop {
            // Decode 5 symbols in each of the 4 streams
            let index: i32 = (bits.0[0] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[0] <<= entry & 0x3f;
            unsafe {
                *op.0[0].wrapping_offset(0 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[1] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[1] <<= entry & 0x3f;
            unsafe {
                *op.0[1].wrapping_offset(0 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[2] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[2] <<= entry & 0x3f;
            unsafe {
                *op.0[2].wrapping_offset(0 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[3] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[3] <<= entry & 0x3f;
            unsafe {
                *op.0[3].wrapping_offset(0 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[0] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[0] <<= entry & 0x3f;
            unsafe {
                *op.0[0].wrapping_offset(1 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[1] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[1] <<= entry & 0x3f;
            unsafe {
                *op.0[1].wrapping_offset(1 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[2] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[2] <<= entry & 0x3f;
            unsafe {
                *op.0[2].wrapping_offset(1 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[3] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[3] <<= entry & 0x3f;
            unsafe {
                *op.0[3].wrapping_offset(1 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[0] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[0] <<= entry & 0x3f;
            unsafe {
                *op.0[0].wrapping_offset(2 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[1] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[1] <<= entry & 0x3f;
            unsafe {
                *op.0[1].wrapping_offset(2 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[2] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[2] <<= entry & 0x3f;
            unsafe {
                *op.0[2].wrapping_offset(2 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[3] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[3] <<= entry & 0x3f;
            unsafe {
                *op.0[3].wrapping_offset(2 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[0] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[0] <<= entry & 0x3f;
            unsafe {
                *op.0[0].wrapping_offset(3 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[1] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[1] <<= entry & 0x3f;
            unsafe {
                *op.0[1].wrapping_offset(3 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[2] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[2] <<= entry & 0x3f;
            unsafe {
                *op.0[2].wrapping_offset(3 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[3] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[3] <<= entry & 0x3f;
            unsafe {
                *op.0[3].wrapping_offset(3 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[0] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[0] <<= entry & 0x3f;
            unsafe {
                *op.0[0].wrapping_offset(4 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[1] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[1] <<= entry & 0x3f;
            unsafe {
                *op.0[1].wrapping_offset(4 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[2] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[2] <<= entry & 0x3f;
            unsafe {
                *op.0[2].wrapping_offset(4 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            let index: i32 = (bits.0[3] >> 53i32) as i32;
            let entry: i32 = unsafe { *dtable.wrapping_offset(index as isize) as i32 };
            bits.0[3] <<= entry & 0x3f;
            unsafe {
                *op.0[3].wrapping_offset(4 as isize) = (entry >> 8i32 & 0xff) as u8;
            }
            // Reload each of the 4 the bitstreams
            let ctz: i32 = ZSTD_countTrailingZeros64(bits.0[0]) as i32;
            let nbBits: i32 = ctz & 7;
            let nbBytes: i32 = ctz >> 3i32;
            op.0[0] = op.0[0].wrapping_offset(5 as isize);
            ip.0[0] = ip.0[0].wrapping_offset(-(nbBytes as isize));
            bits.0[0] = MEM_read64(ip.0[0] as *const ()) | 1;
            bits.0[0] <<= nbBits;
            let ctz: i32 = ZSTD_countTrailingZeros64(bits.0[1]) as i32;
            let nbBits: i32 = ctz & 7;
            let nbBytes: i32 = ctz >> 3i32;
            op.0[1] = op.0[1].wrapping_offset(5 as isize);
            ip.0[1] = ip.0[1].wrapping_offset(-(nbBytes as isize));
            bits.0[1] = MEM_read64(ip.0[1] as *const ()) | 1;
            bits.0[1] <<= nbBits;
            let ctz: i32 = ZSTD_countTrailingZeros64(bits.0[2]) as i32;
            let nbBits: i32 = ctz & 7;
            let nbBytes: i32 = ctz >> 3i32;
            op.0[2] = op.0[2].wrapping_offset(5 as isize);
            ip.0[2] = ip.0[2].wrapping_offset(-(nbBytes as isize));
            bits.0[2] = MEM_read64(ip.0[2] as *const ()) | 1;
            bits.0[2] <<= nbBits;
            let ctz: i32 = ZSTD_countTrailingZeros64(bits.0[3]) as i32;
            let nbBits: i32 = ctz & 7;
            let nbBytes: i32 = ctz >> 3i32;
            op.0[3] = op.0[3].wrapping_offset(5 as isize);
            ip.0[3] = ip.0[3].wrapping_offset(-(nbBytes as isize));
            bits.0[3] = MEM_read64(ip.0[3] as *const ()) | 1;
            bits.0[3] <<= nbBits;
            if op.0[3] >= olimit {
                break;
            }
        }
    }
    unsafe {
        ZSTD_memcpy!(
            core::ptr::addr_of_mut!((*args).bits),
            core::ptr::addr_of_mut!(bits.0),
            core::mem::size_of::<[u64; 4]>() as u64
        );
    } // Save the final values of each of the state variables back to args.
    unsafe {
        ZSTD_memcpy__3!(
            core::ptr::addr_of_mut!((*args).ip) as *mut (),
            core::ptr::addr_of_mut!(ip.0),
            core::mem::size_of::<[*const u8; 4]>() as u64
        );
        ZSTD_memcpy!(
            core::ptr::addr_of_mut!((*args).op),
            core::ptr::addr_of_mut!(op.0),
            core::mem::size_of::<[*mut u8; 4]>() as u64
        );
    }
}

/// @returns @p dstSize on success (>= 6)
///          0 if the fallback implementation should be used
///          An error if an error occurred
#[target_feature(enable = "lzcnt,bmi1,bmi2")]
unsafe fn HUF_decompress4X1_usingDTable_internal_fast(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
    loopFn: Option<unsafe extern "C" fn(*mut __SlateRecord_huf_decompress_c_170)>,
) -> u64 {
    let dt: *const () = DTable.wrapping_offset(1 as isize) as *const ();
    let ilowest: *const u8 = cSrc as *const u8;
    let oend: *mut u8 = ZSTD_maybeNullPtrAdd(dst as *mut u8, dstSize as i64);
    let mut args: __SlateRecord_huf_decompress_c_170 = __SlateRecord_huf_decompress_c_170::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(args) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 152usize) };
    }
    let ret: u64 = HUF_DecompressFastArgs_init(
        core::ptr::addr_of_mut!(args),
        dst,
        dstSize,
        cSrc,
        cSrcSize,
        DTable,
    );
    FORWARD_IF_ERROR!(ret, c"Failed to init fast loop args".as_ptr() as *mut u8);
    if ret == 0 {
        return 0;
    }
    0i32;
    unsafe { loopFn.unwrap()(core::ptr::addr_of_mut!(args)) };
    // Our loop guarantees that ip[] >= ilowest and that we haven't
    // overwritten any op[].
    0i32;
    0i32;
    0i32;
    0i32;
    0i32;
    0i32;
    0i32;
    0i32;
    ilowest;
    // finish bit streams one by one.
    let segmentSize: u64 = dstSize.wrapping_add(3) / 4;
    let mut segmentEnd: *mut u8 = dst as *mut u8;
    for i in 0i32..4i32 {
        let mut bit: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(bit) as *mut _) as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize)
            };
        }
        if segmentSize
            <= unsafe { (oend.offset_from(segmentEnd as *mut u8) as i64) as u64 } {
            segmentEnd = segmentEnd.wrapping_offset(segmentSize as isize);
        } else {
            segmentEnd = oend;
        }
        FORWARD_IF_ERROR!(
            {
                let __t0 = core::ptr::addr_of_mut!(args)
                    as *const __SlateRecord_huf_decompress_c_170;
                HUF_initRemainingDStream(&mut bit, __t0, i, segmentEnd)
            },
            c"corruption".as_ptr() as *mut u8
        );
        // Decompress and validate that we've produced exactly the expected length.
        let __v0: u64 = {
            let __t1 = args.op[i as usize];
            let __t2 = HUF_DECODER_FAST_TABLELOG as u32;
            HUF_decodeStreamX1(
                __t1,
                &mut bit,
                segmentEnd,
                dt as *const __SlateRecord_huf_decompress_c_326,
                __t2,
            )
        };
        args.op[i as usize] = args.op[i as usize].wrapping_offset(__v0 as isize);
        if args.op[i as usize] != segmentEnd {
            return ERROR!();
        }
    }
    // decoded size
    0i32;
    dstSize
}

fn HUF_decompress1X1_usingDTable_internal_default(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    HUF_decompress1X1_usingDTable_internal_body(dst, dstSize, cSrc, cSrcSize, DTable)
}

#[target_feature(enable = "lzcnt,bmi1,bmi2")]
unsafe fn HUF_decompress1X1_usingDTable_internal_bmi2(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    HUF_decompress1X1_usingDTable_internal_body(dst, dstSize, cSrc, cSrcSize, DTable)
}

fn HUF_decompress1X1_usingDTable_internal(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
    flags: i32,
) -> u64 {
    if flags & (HUF_flags_bmi2 as i32) != 0 {
        return unsafe {
            HUF_decompress1X1_usingDTable_internal_bmi2(
                dst,
                dstSize,
                cSrc,
                cSrcSize,
                DTable,
            )
        };
    }
    HUF_decompress1X1_usingDTable_internal_default(dst, dstSize, cSrc, cSrcSize, DTable)
}

fn HUF_decompress4X1_usingDTable_internal(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
    flags: i32,
) -> u64 {
    let mut fallbackFn: Option<unsafe extern "C" fn(*mut (), u64, *const (), u64, *const u32) -> u64> = Some(
        HUF_decompress4X1_usingDTable_internal_default,
    );
    let loopFn: Option<unsafe extern "C" fn(*mut __SlateRecord_huf_decompress_c_170)> = Some(
        HUF_decompress4X1_usingDTable_internal_fast_c_loop,
    );
    if flags & (HUF_flags_bmi2 as i32) != 0 {
        fallbackFn = Some(HUF_decompress4X1_usingDTable_internal_bmi2);
    } else {
        return unsafe { fallbackFn.unwrap()(dst, dstSize, cSrc, cSrcSize, DTable) };
    }
    if HUF_ENABLE_FAST_DECODE != 0 && flags & (HUF_flags_disableFast as i32) == 0 {
        let ret: u64 = unsafe {
            HUF_decompress4X1_usingDTable_internal_fast(
                dst,
                dstSize,
                cSrc,
                cSrcSize,
                DTable,
                loopFn,
            )
        };
        if ret != 0 {
            return ret;
        }
    }
    unsafe { fallbackFn.unwrap()(dst, dstSize, cSrc, cSrcSize, DTable) }
}

fn HUF_decompress4X1_DCtx_wksp(
    dctx: *mut u32,
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    mut cSrcSize: u64,
    workSpace: *mut (),
    wkspSize: u64,
    flags: i32,
) -> u64 {
    let mut ip: *const u8 = cSrc as *const u8;
    let hSize: u64 = HUF_readDTableX1_wksp(
        dctx,
        cSrc,
        cSrcSize,
        workSpace,
        wkspSize,
        flags,
    );
    if ERR_isError(hSize) != 0 {
        return hSize;
    }
    if hSize >= cSrcSize {
        return ERROR__2!();
    }
    ip = ip.wrapping_offset(hSize as isize);
    cSrcSize = cSrcSize.wrapping_sub(hSize);
    HUF_decompress4X1_usingDTable_internal(
        dst,
        dstSize,
        ip as *const (),
        cSrcSize,
        dctx as *const u32,
        flags,
    )
}

// double-symbols decoding
/// double-symbols decoding
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_huf_decompress_c_950 {
    sequence: u16,
    nbBits: u8,
    length: u8,
}

impl __SlateRecord_huf_decompress_c_950 {
    const ZERO: Self = Self {
        sequence: 0u16,
        nbBits: 0u8,
        length: 0u8,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_huf_decompress_c_951 {
    symbol: u8,
}

/// Constructs a HUF_DEltX2 in a U32.
fn HUF_buildDEltX2U32(symbol: u32, nbBits: u32, baseSeq: u32, level: i32) -> u32 {
    let mut seq: u32 = 0;
    DEBUG_STATIC_ASSERT!();
    DEBUG_STATIC_ASSERT!();
    DEBUG_STATIC_ASSERT!();
    DEBUG_STATIC_ASSERT!();
    if MEM_isLittleEndian() != 0 {
        seq = if level == 1 { symbol } else { baseSeq.wrapping_add(symbol << 8i32) };
        return seq.wrapping_add(nbBits << 16i32).wrapping_add((level as u32) << 24i32);
    } else {
        seq = if level == 1 {
            symbol << 8i32
        } else {
            (baseSeq << 8i32).wrapping_add(symbol)
        };
        return (seq << 16i32).wrapping_add(nbBits << 8i32).wrapping_add(level as u32);
    }
}

/// Constructs a HUF_DEltX2.
fn HUF_buildDEltX2(
    symbol: u32,
    nbBits: u32,
    baseSeq: u32,
    level: i32,
) -> __SlateRecord_huf_decompress_c_950 {
    let mut DElt: __SlateRecord_huf_decompress_c_950 = __SlateRecord_huf_decompress_c_950::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(DElt) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize) };
    }
    let mut val: u32 = HUF_buildDEltX2U32(symbol, nbBits, baseSeq, level);
    DEBUG_STATIC_ASSERT!();
    ZSTD_memcpy!(
        core::ptr::addr_of_mut!(DElt),
        core::ptr::addr_of!(val),
        core::mem::size_of::<u32>() as u64
    );
    return DElt;
}

/// Constructs 2 HUF_DEltX2s and packs them into a U64.
fn HUF_buildDEltX2U64(symbol: u32, nbBits: u32, baseSeq: u16, level: i32) -> u64 {
    let DElt: u32 = HUF_buildDEltX2U32(symbol, nbBits, baseSeq as u32, level);
    (DElt as u64).wrapping_add((DElt as u64) << 32i32)
}

/// Fills the DTable rank with all the symbols from [begin, end) that are each
/// nbBits long.
///
/// @param DTableRank The start of the rank in the DTable.
/// @param begin The first symbol to fill (inclusive).
/// @param end The last symbol to fill (exclusive).
/// @param nbBits Each symbol is nbBits long.
/// @param tableLog The table log.
/// @param baseSeq If level == 1 { 0 } else { the first level symbol }
/// @param level The level in the table. Must be 1 or 2.
fn HUF_fillDTableX2ForWeight(
    mut DTableRank: *mut __SlateRecord_huf_decompress_c_950,
    begin: *const __SlateRecord_huf_decompress_c_951,
    end: *const __SlateRecord_huf_decompress_c_951,
    nbBits: u32,
    tableLog: u32,
    baseSeq: u16,
    level: i32,
) {
    let length: u32 = 1u32
        << (tableLog.wrapping_sub(nbBits) & 0x1f); // quiet static-analyzer
    let mut ptr: *const __SlateRecord_huf_decompress_c_951 = core::ptr::null();
    0i32;
    match length {
        1 => {
            ptr = begin;
            while ptr != end {
                let DElt: __SlateRecord_huf_decompress_c_950 = HUF_buildDEltX2(
                    unsafe { (*ptr).symbol as u32 },
                    nbBits,
                    baseSeq as u32,
                    level,
                );
                let __v0: *mut __SlateRecord_huf_decompress_c_950 = DTableRank;
                DTableRank = __v0.wrapping_offset(1 as isize);
                unsafe {
                    *__v0 = DElt;
                }
                ptr = ptr.wrapping_offset(1 as isize);
            }
        }
        2 => {
            ptr = begin;
            while ptr != end {
                let DElt: __SlateRecord_huf_decompress_c_950 = HUF_buildDEltX2(
                    unsafe { (*ptr).symbol as u32 },
                    nbBits,
                    baseSeq as u32,
                    level,
                );
                unsafe {
                    *DTableRank.wrapping_offset(0 as isize) = DElt;
                    *DTableRank.wrapping_offset(1 as isize) = DElt;
                }
                DTableRank = DTableRank.wrapping_offset(2 as isize);
                ptr = ptr.wrapping_offset(1 as isize);
            }
        }
        4 => {
            ptr = begin;
            while ptr != end {
                let mut DEltX2: u64 = HUF_buildDEltX2U64(
                    unsafe { (*ptr).symbol as u32 },
                    nbBits,
                    baseSeq,
                    level,
                );
                ZSTD_memcpy!(
                    DTableRank.wrapping_offset(0 as isize),
                    core::ptr::addr_of!(DEltX2),
                    core::mem::size_of::<u64>() as u64
                );
                ZSTD_memcpy!(
                    DTableRank.wrapping_offset(2 as isize),
                    core::ptr::addr_of!(DEltX2),
                    core::mem::size_of::<u64>() as u64
                );
                DTableRank = DTableRank.wrapping_offset(4 as isize);
                ptr = ptr.wrapping_offset(1 as isize);
            }
        }
        8 => {
            ptr = begin;
            while ptr != end {
                let mut DEltX2: u64 = HUF_buildDEltX2U64(
                    unsafe { (*ptr).symbol as u32 },
                    nbBits,
                    baseSeq,
                    level,
                );
                ZSTD_memcpy!(
                    DTableRank.wrapping_offset(0 as isize),
                    core::ptr::addr_of!(DEltX2),
                    core::mem::size_of::<u64>() as u64
                );
                ZSTD_memcpy!(
                    DTableRank.wrapping_offset(2 as isize),
                    core::ptr::addr_of!(DEltX2),
                    core::mem::size_of::<u64>() as u64
                );
                ZSTD_memcpy!(
                    DTableRank.wrapping_offset(4 as isize),
                    core::ptr::addr_of!(DEltX2),
                    core::mem::size_of::<u64>() as u64
                );
                ZSTD_memcpy!(
                    DTableRank.wrapping_offset(6 as isize),
                    core::ptr::addr_of!(DEltX2),
                    core::mem::size_of::<u64>() as u64
                );
                DTableRank = DTableRank.wrapping_offset(8 as isize);
                ptr = ptr.wrapping_offset(1 as isize);
            }
        }
        _ => {
            ptr = begin;
            while ptr != end {
                let mut DEltX2: u64 = HUF_buildDEltX2U64(
                    unsafe { (*ptr).symbol as u32 },
                    nbBits,
                    baseSeq,
                    level,
                );
                let DTableRankEnd: *mut __SlateRecord_huf_decompress_c_950 = DTableRank
                    .wrapping_offset(length as isize);
                while DTableRank != DTableRankEnd {
                    ZSTD_memcpy!(
                        DTableRank.wrapping_offset(0 as isize),
                        core::ptr::addr_of!(DEltX2),
                        core::mem::size_of::<u64>() as u64
                    );
                    ZSTD_memcpy!(
                        DTableRank.wrapping_offset(2 as isize),
                        core::ptr::addr_of!(DEltX2),
                        core::mem::size_of::<u64>() as u64
                    );
                    ZSTD_memcpy!(
                        DTableRank.wrapping_offset(4 as isize),
                        core::ptr::addr_of!(DEltX2),
                        core::mem::size_of::<u64>() as u64
                    );
                    ZSTD_memcpy!(
                        DTableRank.wrapping_offset(6 as isize),
                        core::ptr::addr_of!(DEltX2),
                        core::mem::size_of::<u64>() as u64
                    );
                    DTableRank = DTableRank.wrapping_offset(8 as isize);
                }
                ptr = ptr.wrapping_offset(1 as isize);
            }
        }
    }
}

/// HUF_fillDTableX2Level2() :
/// `rankValOrigin` must be a table of at least (HUF_TABLELOG_MAX + 1) U32
fn HUF_fillDTableX2Level2(
    DTable: *mut __SlateRecord_huf_decompress_c_950,
    targetLog: u32,
    consumedBits: u32,
    rankVal: *const u32,
    minWeight: i32,
    maxWeight1: i32,
    sortedSymbols: *const __SlateRecord_huf_decompress_c_951,
    rankStart: *const u32,
    nbBitsBaseline: u32,
    baseSeq: u16,
) {
    // Fill skipped values (all positions up to rankVal[minWeight]).
    // These are positions only get a single symbol because the combined weight
    // is too large.
    if minWeight > 1 {
        let length: u32 = 1u32
            << (targetLog.wrapping_sub(consumedBits) & 0x1f); // quiet static-analyzer
        let mut DEltX2: u64 = HUF_buildDEltX2U64(
            baseSeq as u32,
            consumedBits,
            0u16,
            1i32,
        ); // baseSeq
        // level
        let skipSize: i32 = unsafe {
            *rankVal.wrapping_offset(minWeight as isize) as i32
        };
        0i32;
        0i32;
        match length {
            2 => {
                0i32;
                ZSTD_memcpy!(
                    DTable,
                    core::ptr::addr_of!(DEltX2),
                    core::mem::size_of::<u64>() as u64
                );
            }
            4 => {
                0i32;
                ZSTD_memcpy!(
                    DTable.wrapping_offset(0 as isize),
                    core::ptr::addr_of!(DEltX2),
                    core::mem::size_of::<u64>() as u64
                );
                ZSTD_memcpy!(
                    DTable.wrapping_offset(2 as isize),
                    core::ptr::addr_of!(DEltX2),
                    core::mem::size_of::<u64>() as u64
                );
            }
            _ => {
                let mut i: i32 = 0;
                i = 0;
                while i < skipSize {
                    ZSTD_memcpy!(
                        DTable.wrapping_offset(i as isize).wrapping_offset(0 as isize),
                        core::ptr::addr_of!(DEltX2),
                        core::mem::size_of::<u64>() as u64
                    );
                    ZSTD_memcpy!(
                        DTable.wrapping_offset(i as isize).wrapping_offset(2 as isize),
                        core::ptr::addr_of!(DEltX2),
                        core::mem::size_of::<u64>() as u64
                    );
                    ZSTD_memcpy!(
                        DTable.wrapping_offset(i as isize).wrapping_offset(4 as isize),
                        core::ptr::addr_of!(DEltX2),
                        core::mem::size_of::<u64>() as u64
                    );
                    ZSTD_memcpy!(
                        DTable.wrapping_offset(i as isize).wrapping_offset(6 as isize),
                        core::ptr::addr_of!(DEltX2),
                        core::mem::size_of::<u64>() as u64
                    );
                    i = i.wrapping_add(8);
                }
            }
        }
    }
    // Fill each of the second level symbols by weight.
    for w in minWeight..maxWeight1 {
        let begin: i32 = unsafe { *rankStart.wrapping_offset(w as isize) as i32 };
        let end: i32 = unsafe {
            *rankStart.wrapping_offset(w.wrapping_add(1) as isize) as i32
        };
        let nbBits: u32 = nbBitsBaseline.wrapping_sub(w as u32);
        let totalBits: u32 = nbBits.wrapping_add(consumedBits);
        HUF_fillDTableX2ForWeight(
            DTable
                .wrapping_offset(
                    unsafe { *rankVal.wrapping_offset(w as isize) as isize },
                ),
            sortedSymbols.wrapping_offset(begin as isize),
            sortedSymbols.wrapping_offset(end as isize),
            totalBits,
            targetLog,
            baseSeq,
            2i32,
        ); // level
    }
}

fn HUF_fillDTableX2(
    DTable: *mut __SlateRecord_huf_decompress_c_950,
    targetLog: u32,
    sortedList: *const __SlateRecord_huf_decompress_c_951,
    rankStart: *const u32,
    rankValOrigin: *mut [u32; 13],
    maxWeight: u32,
    nbBitsBaseline: u32,
) {
    let rankVal: *mut u32 = unsafe {
        (*rankValOrigin.wrapping_offset(0 as isize)).as_mut_ptr()
    };
    let scaleLog: i32 = nbBitsBaseline.wrapping_sub(targetLog)
        as i32; // note : targetLog >= srcLog, hence scaleLog <= 1
    let minBits: u32 = nbBitsBaseline.wrapping_sub(maxWeight);
    let wEnd: i32 = (maxWeight as i32).wrapping_add(1);
    // Fill DTable in order of weight.
    for w in 1..wEnd {
        let begin: i32 = unsafe { *rankStart.wrapping_offset(w as isize) as i32 };
        let end: i32 = unsafe {
            *rankStart.wrapping_offset(w.wrapping_add(1) as isize) as i32
        };
        let nbBits: u32 = nbBitsBaseline.wrapping_sub(w as u32);
        if targetLog.wrapping_sub(nbBits) >= minBits {
            // Enough room for a second symbol.
            let mut start: i32 = unsafe { *rankVal.wrapping_offset(w as isize) as i32 };
            let length: u32 = 1u32
                << (targetLog.wrapping_sub(nbBits) & 0x1f); // quiet static-analyzer
            let mut minWeight: i32 = nbBits.wrapping_add(scaleLog as u32) as i32;
            let mut s: i32 = 0;
            if minWeight < 1 {
                minWeight = 1;
            }
            // Fill the DTable for every symbol of weight w.
            // These symbols get at least 1 second symbol.
            s = begin;
            while s != end {
                unsafe {
                    HUF_fillDTableX2Level2(
                        DTable.wrapping_offset(start as isize),
                        targetLog,
                        nbBits,
                        (*rankValOrigin.wrapping_offset(nbBits as isize)).as_mut_ptr()
                            as *const u32,
                        minWeight,
                        wEnd,
                        sortedList,
                        rankStart,
                        nbBitsBaseline,
                        (*sortedList.wrapping_offset(s as isize)).symbol as u16,
                    )
                };
                start = (start as u32).wrapping_add(length) as i32;
                s = s.wrapping_add(1);
            }
        } else {
            // Only a single symbol.
            HUF_fillDTableX2ForWeight(
                DTable
                    .wrapping_offset(
                        unsafe { *rankVal.wrapping_offset(w as isize) as isize },
                    ),
                sortedList.wrapping_offset(begin as isize),
                sortedList.wrapping_offset(end as isize),
                nbBits,
                targetLog,
                0u16,
                1i32,
            ); // baseSeq
            // level
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_huf_decompress_c_1167 {
    rankVal: [[u32; 13]; 12],
    rankStats: [u32; 13],
    rankStart0: [u32; 15],
    sortedSymbol: [__SlateRecord_huf_decompress_c_951; 256],
    weightList: [u8; 256],
    calleeWksp: [u32; 219],
}

#[unsafe(no_mangle)]
extern "C" fn HUF_readDTableX2_wksp(
    DTable: *mut u32,
    src: *const (),
    srcSize: u64,
    workSpace: *mut (),
    wkspSize: u64,
    flags: i32,
) -> u64 {
    let mut tableLog: u32 = 0;
    let mut maxW: u32 = 0;
    let mut nbSymbols: u32 = 0;
    let mut dtd: __SlateRecord_huf_decompress_c_138 = HUF_getDTableDesc(
        DTable as *const u32,
    );
    let mut maxTableLog: u32 = dtd.maxTableLog as u32;
    let mut iSize: u64 = 0;
    let dtPtr: *mut () = DTable.wrapping_offset(1 as isize)
        as *mut (); // force compiler to avoid strict-aliasing
    let dt: *mut __SlateRecord_huf_decompress_c_950 = dtPtr
        as *mut __SlateRecord_huf_decompress_c_950;
    let mut rankStart: *mut u32 = core::ptr::null_mut();
    let wksp: *mut __SlateRecord_huf_decompress_c_1167 = workSpace
        as *mut __SlateRecord_huf_decompress_c_1167;
    if (core::mem::size_of::<__SlateRecord_huf_decompress_c_1167>() as u64) > wkspSize {
        return ERROR__3!();
    }
    rankStart = unsafe { (*wksp).rankStart0.as_mut_ptr().wrapping_offset(1 as isize) };
    unsafe {
        ZSTD_memset!(
            (*wksp).rankStats.as_mut_ptr(),
            0i32,
            core::mem::size_of::<[u32; 13]>() as u64
        );
        ZSTD_memset!(
            (*wksp).rankStart0.as_mut_ptr(),
            0i32,
            core::mem::size_of::<[u32; 15]>() as u64
        );
    }
    DEBUG_STATIC_ASSERT!(); // if compiler fails here, assertion is wrong
    if maxTableLog > (HUF_TABLELOG_MAX as u32) {
        return ERROR__5!();
    }
    // ZSTD_memset(weightList, 0, sizeof(weightList));
    //
    // is not necessary, even though some analyzer complain ...
    iSize = unsafe {
        HUF_readStats_wksp(
            (*wksp).weightList.as_mut_ptr(),
            HUF_SYMBOLVALUE_MAX.wrapping_add(1) as u64,
            (*wksp).rankStats.as_mut_ptr(),
            core::ptr::addr_of_mut!(nbSymbols),
            core::ptr::addr_of_mut!(tableLog),
            src,
            srcSize,
            (*wksp).calleeWksp.as_mut_ptr() as *mut (),
            core::mem::size_of::<[u32; 219]>() as u64,
            flags,
        )
    };
    if ERR_isError(iSize) != 0 {
        return iSize;
    }
    // check result
    if tableLog > maxTableLog {
        return ERROR__5!();
    } // DTable can't fit code depth
    if tableLog <= (HUF_DECODER_FAST_TABLELOG as u32)
        && maxTableLog > (HUF_DECODER_FAST_TABLELOG as u32) {
        maxTableLog = HUF_DECODER_FAST_TABLELOG as u32;
    }
    // find maxWeight
    maxW = tableLog;
    while (unsafe { *(*wksp).rankStats.as_mut_ptr().wrapping_offset(maxW as isize) })
        == 0 {
        maxW = maxW.wrapping_sub(1);
    } // necessarily finds a solution before 0
    // Get start index of each weight
    let mut nextRankStart: u32 = 0;
    for w in 1..maxW.wrapping_add(1) {
        let curr: u32 = nextRankStart;
        nextRankStart = nextRankStart
            .wrapping_add(
                unsafe { *(*wksp).rankStats.as_mut_ptr().wrapping_offset(w as isize) },
            );
        unsafe {
            *rankStart.wrapping_offset(w as isize) = curr;
        }
    }
    unsafe {
        *rankStart.wrapping_offset(0 as isize) = nextRankStart;
    } // put all 0w symbols at the end of sorted list
    unsafe {
        *rankStart.wrapping_offset(maxW.wrapping_add(1) as isize) = nextRankStart;
    }
    // sort symbols by weight
    let mut s: u32 = 0;
    s = 0;
    while s < nbSymbols {
        let w: u32 = unsafe {
            *(*wksp).weightList.as_mut_ptr().wrapping_offset(s as isize) as u32
        };
        let __v2: *mut u32 = rankStart.wrapping_offset(w as isize);
        let __v3: u32 = unsafe { *__v2 };
        unsafe {
            *__v2 = __v3.wrapping_add(1);
        }
        let r: u32 = __v3;
        unsafe {
            (*(*wksp).sortedSymbol.as_mut_ptr().wrapping_offset(r as isize)).symbol = s
                as u8;
        }
        s = s.wrapping_add(1);
    }
    unsafe {
        *rankStart.wrapping_offset(0 as isize) = 0;
    } // forget 0w symbols; this is beginning of weight(1)
    // Build rankVal
    let rankVal0: *mut u32 = unsafe {
        (*(*wksp).rankVal.as_mut_ptr().wrapping_offset(0 as isize)).as_mut_ptr()
    };
    let rescale: i32 = maxTableLog.wrapping_sub(tableLog).wrapping_sub(1)
        as i32; // tableLog <= maxTableLog
    let mut nextRankVal: u32 = 0;
    for w in 1..maxW.wrapping_add(1) {
        let curr: u32 = nextRankVal;
        nextRankVal = nextRankVal
            .wrapping_add(
                (unsafe { *(*wksp).rankStats.as_mut_ptr().wrapping_offset(w as isize) })
                    << w.wrapping_add(rescale as u32),
            );
        unsafe {
            *rankVal0.wrapping_offset(w as isize) = curr;
        }
    }
    let minBits: u32 = tableLog.wrapping_add(1).wrapping_sub(maxW);
    for consumed in minBits..maxTableLog.wrapping_sub(minBits).wrapping_add(1) {
        let rankValPtr: *mut u32 = unsafe {
            (*(*wksp).rankVal.as_mut_ptr().wrapping_offset(consumed as isize))
                .as_mut_ptr()
        };
        for w in 1..maxW.wrapping_add(1) {
            unsafe {
                *rankValPtr.wrapping_offset(w as isize) = *rankVal0
                    .wrapping_offset(w as isize) >> consumed;
            }
        }
    }
    unsafe {
        HUF_fillDTableX2(
            dt,
            maxTableLog,
            (*wksp).sortedSymbol.as_mut_ptr()
                as *const __SlateRecord_huf_decompress_c_951,
            (*wksp).rankStart0.as_mut_ptr() as *const u32,
            (*wksp).rankVal.as_mut_ptr(),
            maxW,
            tableLog.wrapping_add(1),
        )
    };
    dtd.tableLog = maxTableLog as u8;
    dtd.tableType = 1;
    ZSTD_memcpy!(
        DTable,
        core::ptr::addr_of_mut!(dtd),
        core::mem::size_of::<__SlateRecord_huf_decompress_c_138>() as u64
    );
    iSize
}

#[inline(always)]
fn HUF_decodeSymbolX2(
    op: *mut (),
    DStream: &mut __SlateRecord_bitstream_h_84,
    dt: *const __SlateRecord_huf_decompress_c_950,
    dtLog: u32,
) -> u32 {
    let val: u64 = BIT_lookBitsFast(DStream, dtLog); // note : dtLog >= 1
    unsafe {
        ZSTD_memcpy__7!(
            op,
            core::ptr::addr_of!((*dt.wrapping_offset(val as isize)).sequence),
            2i32
        );
    }
    {
        let __t0 = unsafe { (*dt.wrapping_offset(val as isize)).nbBits as u32 };
        BIT_skipBits(DStream, __t0)
    };
    unsafe { (*dt.wrapping_offset(val as isize)).length as u32 }
}

#[inline(always)]
fn HUF_decodeLastSymbolX2(
    op: *mut (),
    DStream: &mut __SlateRecord_bitstream_h_84,
    dt: *const __SlateRecord_huf_decompress_c_950,
    dtLog: u32,
) -> u32 {
    let val: u64 = BIT_lookBitsFast(DStream, dtLog); // note : dtLog >= 1
    unsafe {
        ZSTD_memcpy__7!(
            op,
            core::ptr::addr_of!((*dt.wrapping_offset(val as isize)).sequence),
            1i32
        );
    }
    if (unsafe { (*dt.wrapping_offset(val as isize)).length as i32 }) == 1 {
        {
            let __t0 = unsafe { (*dt.wrapping_offset(val as isize)).nbBits as u32 };
            BIT_skipBits(DStream, __t0)
        };
    } else {
        if ((*DStream).bitsConsumed as u64)
            < (core::mem::size_of::<u64>() as u64).wrapping_mul(8) {
            {
                let __t1 = unsafe { (*dt.wrapping_offset(val as isize)).nbBits as u32 };
                BIT_skipBits(DStream, __t1)
            };
            if ((*DStream).bitsConsumed as u64)
                > (core::mem::size_of::<u64>() as u64).wrapping_mul(8) {
                (*DStream).bitsConsumed = (core::mem::size_of::<u64>() as u64)
                    .wrapping_mul(8) as u32;
            } // ugly hack; works only because it's the last symbol. Note : can't easily extract nbBits from just this symbol
        }
    }
    1
}

#[inline(always)]
fn HUF_decodeStreamX2(
    mut p: *mut u8,
    bitDPtr: &mut __SlateRecord_bitstream_h_84,
    pEnd: *mut u8,
    mut dt: *const __SlateRecord_huf_decompress_c_950,
    mut dtLog: u32,
) -> u64 {
    let pStart: *mut u8 = p;
    // up to 8 symbols at a time
    if (unsafe { (pEnd.offset_from(p as *mut u8) as i64) as u64 })
        >= (core::mem::size_of::<u64>() as u64) {
        if dtLog <= 11 && MEM_64bits() != 0 {
            // up to 10 symbols at a time
            while ((BIT_reloadDStream(bitDPtr) == BIT_DStream_unfinished) as i32)
                & ((p < pEnd.wrapping_offset(-(9 as isize))) as i32) != 0 {
                HUF_DECODE_SYMBOLX2_0!(
                    p,
                    bitDPtr as *mut __SlateRecord_bitstream_h_84,
                    dt,
                    dtLog
                );
                HUF_DECODE_SYMBOLX2_0!(
                    p,
                    bitDPtr as *mut __SlateRecord_bitstream_h_84,
                    dt,
                    dtLog
                );
                HUF_DECODE_SYMBOLX2_0!(
                    p,
                    bitDPtr as *mut __SlateRecord_bitstream_h_84,
                    dt,
                    dtLog
                );
                HUF_DECODE_SYMBOLX2_0!(
                    p,
                    bitDPtr as *mut __SlateRecord_bitstream_h_84,
                    dt,
                    dtLog
                );
                HUF_DECODE_SYMBOLX2_0!(
                    p,
                    bitDPtr as *mut __SlateRecord_bitstream_h_84,
                    dt,
                    dtLog
                );
            }
        } else {
            // up to 8 symbols at a time
            while ((BIT_reloadDStream(bitDPtr) == BIT_DStream_unfinished) as i32)
                & ((p
                    < pEnd
                        .wrapping_offset(
                            -((core::mem::size_of::<u64>() as u64).wrapping_sub(1)
                                as isize),
                        )) as i32) != 0 {
                HUF_DECODE_SYMBOLX2_2!(
                    p,
                    bitDPtr as *mut __SlateRecord_bitstream_h_84,
                    dt,
                    dtLog
                );
                HUF_DECODE_SYMBOLX2_1!(
                    p,
                    bitDPtr as *mut __SlateRecord_bitstream_h_84,
                    dt,
                    dtLog
                );
                HUF_DECODE_SYMBOLX2_2!(
                    p,
                    bitDPtr as *mut __SlateRecord_bitstream_h_84,
                    dt,
                    dtLog
                );
                HUF_DECODE_SYMBOLX2_0!(
                    p,
                    bitDPtr as *mut __SlateRecord_bitstream_h_84,
                    dt,
                    dtLog
                );
            }
        }
    } else {
        BIT_reloadDStream(bitDPtr);
    }
    // closer to end : up to 2 symbols at a time
    if (unsafe { (pEnd.offset_from(p as *mut u8) as i64) as u64 }) >= 2 {
        while ((BIT_reloadDStream(bitDPtr) == BIT_DStream_unfinished) as i32)
            & ((p <= pEnd.wrapping_offset(-(2 as isize))) as i32) != 0 {
            HUF_DECODE_SYMBOLX2_0!(
                p,
                bitDPtr as *mut __SlateRecord_bitstream_h_84,
                dt,
                dtLog
            );
        }
        while p <= pEnd.wrapping_offset(-(2 as isize)) {
            HUF_DECODE_SYMBOLX2_0!(
                p,
                bitDPtr as *mut __SlateRecord_bitstream_h_84,
                dt,
                dtLog
            );
        } // no need to reload : reached the end of DStream
    }
    if p < pEnd {
        p = p
            .wrapping_offset(
                HUF_decodeLastSymbolX2(p as *mut (), bitDPtr, dt, dtLog) as isize,
            );
    }
    unsafe { (p.offset_from(pStart as *mut u8) as i64) as u64 }
}

#[inline(always)]
fn HUF_decompress1X2_usingDTable_internal_body(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    let mut bitD: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bitD) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    // Init
    CHECK_F!(BIT_initDStream(&mut bitD, cSrc, cSrcSize));
    // decode
    let ostart: *mut u8 = dst as *mut u8;
    let oend: *mut u8 = ZSTD_maybeNullPtrAdd(ostart, dstSize as i64);
    let dtPtr: *const () = DTable.wrapping_offset(1 as isize)
        as *const (); // force compiler to not use strict-aliasing
    let dt: *const __SlateRecord_huf_decompress_c_950 = dtPtr
        as *const __SlateRecord_huf_decompress_c_950;
    let dtd: __SlateRecord_huf_decompress_c_138 = HUF_getDTableDesc(DTable);
    {
        let __t0 = dtd.tableLog as u32;
        HUF_decodeStreamX2(ostart, &mut bitD, oend, dt, __t0)
    };
    // check
    if BIT_endOfDStream(&bitD) == 0 {
        return ERROR!();
    }
    // decoded size
    dstSize
}

/// HUF_decompress4X2_usingDTable_internal_body():
/// Conditions:
/// @dstSize >= 6
#[inline(always)]
fn HUF_decompress4X2_usingDTable_internal_body(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    if cSrcSize < 10 {
        return ERROR!();
    } // strict minimum : jump table + 1 byte per stream
    if dstSize < 6 {
        return ERROR!();
    } // stream 4-split doesn't work
    let istart: *const u8 = cSrc as *const u8;
    let ostart: *mut u8 = dst as *mut u8;
    let oend: *mut u8 = ostart.wrapping_offset(dstSize as isize);
    let olimit: *mut u8 = oend
        .wrapping_offset(
            -((core::mem::size_of::<u64>() as u64).wrapping_sub(1) as isize),
        );
    let dtPtr: *const () = DTable.wrapping_offset(1 as isize) as *const ();
    let mut dt: *const __SlateRecord_huf_decompress_c_950 = dtPtr
        as *const __SlateRecord_huf_decompress_c_950;
    // Init
    let mut bitD1: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bitD1) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let mut bitD2: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bitD2) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let mut bitD3: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bitD3) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let mut bitD4: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bitD4) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let length1: u64 = MEM_readLE16(istart as *const ()) as u64;
    let length2: u64 = MEM_readLE16(istart.wrapping_offset(2 as isize) as *const ())
        as u64;
    let length3: u64 = MEM_readLE16(istart.wrapping_offset(4 as isize) as *const ())
        as u64;
    let length4: u64 = cSrcSize
        .wrapping_sub(
            length1.wrapping_add(length2).wrapping_add(length3).wrapping_add(6),
        );
    let istart1: *const u8 = istart.wrapping_offset(6 as isize); // jumpTable
    let istart2: *const u8 = istart1.wrapping_offset(length1 as isize);
    let istart3: *const u8 = istart2.wrapping_offset(length2 as isize);
    let istart4: *const u8 = istart3.wrapping_offset(length3 as isize);
    let segmentSize: u64 = dstSize.wrapping_add(3) / 4;
    let opStart2: *mut u8 = ostart.wrapping_offset(segmentSize as isize);
    let opStart3: *mut u8 = opStart2.wrapping_offset(segmentSize as isize);
    let opStart4: *mut u8 = opStart3.wrapping_offset(segmentSize as isize);
    let mut op1: *mut u8 = ostart;
    let mut op2: *mut u8 = opStart2;
    let mut op3: *mut u8 = opStart3;
    let mut op4: *mut u8 = opStart4;
    let mut endSignal: u32 = 1;
    let dtd: __SlateRecord_huf_decompress_c_138 = HUF_getDTableDesc(DTable);
    let mut dtLog: u32 = dtd.tableLog as u32;
    if length4 > cSrcSize {
        return ERROR!();
    } // overflow
    if opStart4 > oend {
        return ERROR!();
    } // overflow
    0i32; // validated above
    CHECK_F!(BIT_initDStream(&mut bitD1, istart1 as *const (), length1));
    CHECK_F!(BIT_initDStream(&mut bitD2, istart2 as *const (), length2));
    CHECK_F!(BIT_initDStream(&mut bitD3, istart3 as *const (), length3));
    CHECK_F!(BIT_initDStream(&mut bitD4, istart4 as *const (), length4));
    // 16-32 symbols per loop (4-8 symbols per stream)
    if (unsafe { (oend.offset_from(op4 as *mut u8) as i64) as u64 })
        >= (core::mem::size_of::<u64>() as u64) {
        while endSignal & (((op4 < olimit) as i32) as u32) != 0 {
            HUF_DECODE_SYMBOLX2_2!(op1, core::ptr::addr_of_mut!(bitD1), dt, dtLog);
            HUF_DECODE_SYMBOLX2_1!(op1, core::ptr::addr_of_mut!(bitD1), dt, dtLog);
            HUF_DECODE_SYMBOLX2_2!(op1, core::ptr::addr_of_mut!(bitD1), dt, dtLog);
            HUF_DECODE_SYMBOLX2_0!(op1, core::ptr::addr_of_mut!(bitD1), dt, dtLog);
            HUF_DECODE_SYMBOLX2_2!(op2, core::ptr::addr_of_mut!(bitD2), dt, dtLog);
            HUF_DECODE_SYMBOLX2_1!(op2, core::ptr::addr_of_mut!(bitD2), dt, dtLog);
            HUF_DECODE_SYMBOLX2_2!(op2, core::ptr::addr_of_mut!(bitD2), dt, dtLog);
            HUF_DECODE_SYMBOLX2_0!(op2, core::ptr::addr_of_mut!(bitD2), dt, dtLog);
            endSignal &= ((BIT_reloadDStreamFast(&mut bitD1) == BIT_DStream_unfinished)
                as i32) as u32;
            endSignal &= ((BIT_reloadDStreamFast(&mut bitD2) == BIT_DStream_unfinished)
                as i32) as u32;
            HUF_DECODE_SYMBOLX2_2!(op3, core::ptr::addr_of_mut!(bitD3), dt, dtLog);
            HUF_DECODE_SYMBOLX2_1!(op3, core::ptr::addr_of_mut!(bitD3), dt, dtLog);
            HUF_DECODE_SYMBOLX2_2!(op3, core::ptr::addr_of_mut!(bitD3), dt, dtLog);
            HUF_DECODE_SYMBOLX2_0!(op3, core::ptr::addr_of_mut!(bitD3), dt, dtLog);
            HUF_DECODE_SYMBOLX2_2!(op4, core::ptr::addr_of_mut!(bitD4), dt, dtLog);
            HUF_DECODE_SYMBOLX2_1!(op4, core::ptr::addr_of_mut!(bitD4), dt, dtLog);
            HUF_DECODE_SYMBOLX2_2!(op4, core::ptr::addr_of_mut!(bitD4), dt, dtLog);
            HUF_DECODE_SYMBOLX2_0!(op4, core::ptr::addr_of_mut!(bitD4), dt, dtLog);
            endSignal &= ((BIT_reloadDStreamFast(&mut bitD3) == BIT_DStream_unfinished)
                as i32) as u32;
            endSignal &= ((BIT_reloadDStreamFast(&mut bitD4) == BIT_DStream_unfinished)
                as i32) as u32;
        }
    }
    // check corruption
    if op1 > opStart2 {
        return ERROR!();
    }
    if op2 > opStart3 {
        return ERROR!();
    }
    if op3 > opStart4 {
        return ERROR!();
    }
    // note : op4 already verified within main loop
    // finish bitStreams one by one
    HUF_decodeStreamX2(op1, &mut bitD1, opStart2, dt, dtLog);
    HUF_decodeStreamX2(op2, &mut bitD2, opStart3, dt, dtLog);
    HUF_decodeStreamX2(op3, &mut bitD3, opStart4, dt, dtLog);
    HUF_decodeStreamX2(op4, &mut bitD4, oend, dt, dtLog);
    // check
    let endCheck: u32 = BIT_endOfDStream(&bitD1) & BIT_endOfDStream(&bitD2)
        & BIT_endOfDStream(&bitD3) & BIT_endOfDStream(&bitD4);
    if endCheck == 0 {
        return ERROR!();
    }
    // decoded size
    dstSize
}

#[target_feature(enable = "lzcnt,bmi1,bmi2")]
#[unsafe(link_section = ".text.slate_distinct.huf_decompress.HUF_decompress4X2_usingDTable_internal_bmi2")]
unsafe extern "C" fn HUF_decompress4X2_usingDTable_internal_bmi2(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    HUF_decompress4X2_usingDTable_internal_body(dst, dstSize, cSrc, cSrcSize, DTable)
}

#[unsafe(link_section = ".text.slate_distinct.huf_decompress.HUF_decompress4X2_usingDTable_internal_default")]
extern "C" fn HUF_decompress4X2_usingDTable_internal_default(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    HUF_decompress4X2_usingDTable_internal_body(dst, dstSize, cSrc, cSrcSize, DTable)
}

#[target_feature(enable = "lzcnt,bmi1,bmi2")]
#[unsafe(link_section = ".text.slate_distinct.huf_decompress.HUF_decompress4X2_usingDTable_internal_fast_c_loop")]
unsafe extern "C" fn HUF_decompress4X2_usingDTable_internal_fast_c_loop(
    args: *mut __SlateRecord_huf_decompress_c_170,
) {
    let mut bits: __SlateAlign16<[u64; 4]> = __SlateAlign16([0u64; 4]);
    let mut ip: __SlateAlign16<[*const u8; 4]> = __SlateAlign16([0 as *const u8; 4]);
    let mut op: __SlateAlign16<[*mut u8; 4]> = __SlateAlign16([0 as *mut u8; 4]);
    let mut oend: __SlateAlign16<[*mut u8; 4]> = __SlateAlign16([0 as *mut u8; 4]);
    let mut dtable: *const __SlateRecord_huf_decompress_c_950 = unsafe {
        (*args).dt as *const __SlateRecord_huf_decompress_c_950
    };
    let ilowest: *const u8 = unsafe { (*args).ilowest };
    // Copy the arguments to local registers.
    unsafe {
        ZSTD_memcpy!(
            core::ptr::addr_of_mut!(bits.0),
            core::ptr::addr_of_mut!((*args).bits),
            core::mem::size_of::<[u64; 4]>() as u64
        );
        ZSTD_memcpy__3!(
            core::ptr::addr_of_mut!(ip.0) as *mut (),
            core::ptr::addr_of_mut!((*args).ip),
            core::mem::size_of::<[*const u8; 4]>() as u64
        );
        ZSTD_memcpy!(
            core::ptr::addr_of_mut!(op.0),
            core::ptr::addr_of_mut!((*args).op),
            core::mem::size_of::<[*mut u8; 4]>() as u64
        );
    }
    oend.0[0] = op.0[1];
    oend.0[1] = op.0[2];
    oend.0[2] = op.0[3];
    oend.0[3] = unsafe { (*args).oend };
    0i32;
    0i32;
    '__slate_break_2: loop {
        let mut olimit: *mut u8 = core::ptr::null_mut();
        // Assert loop preconditions
        for stream in 0i32..4i32 {
            0i32;
            0i32;
        }
        // Compute olimit
        // Each loop does 5 table lookups for each of the 4 streams.
        // Each table lookup consumes up to 11 bits of input, and produces
        // up to 2 bytes of output.
        //
        // We can consume up to 7 bytes of input per iteration per stream.
        // We also know that each input pointer is >= ip[0]. So we can run
        // iters loops before running out of input.
        let mut iters: u64 = (unsafe {
            (ip.0[0].offset_from(ilowest as *const u8) as i64) as u64
        }) / 7;
        // Each iteration can produce up to 10 bytes of output per stream.
        // Each output stream my advance at different rates. So take the
        // minimum number of safe iterations among all the output streams.
        for stream in 0i32..4i32 {
            let oiters: u64 = (unsafe {
                (oend.0[stream as usize].offset_from(op.0[stream as usize] as *mut u8)
                    as i64) as u64
            }) / 10;
            iters = MIN!(iters, oiters);
        }
        // Each iteration produces at least 5 output symbols. So until
        // op[3] crosses olimit, we know we haven't executed iters
        // iterations yet. This saves us maintaining an iters counter,
        // at the expense of computing the remaining # of iterations
        // more frequently.
        olimit = op.0[3].wrapping_offset(iters.wrapping_mul(5) as isize);
        // Exit the fast decoding loop once we reach the end.
        if op.0[3] == olimit {
            break '__slate_break_2;
        }
        // Exit the decoding loop if any input pointer has crossed the
        // previous one. This indicates corruption, and a precondition
        // to our loop is that ip[i] >= ip[0].
        for stream in 1i32..4i32 {
            if ip.0[stream as usize] < ip.0[stream.wrapping_sub(1) as usize] {
                break '__slate_break_2;
            }
        }
        for stream in 1i32..4i32 {
            0i32;
        }
        // Manually unroll the loop because compilers don't consistently
        // unroll the inner loops, which destroys performance.
        loop {
            // Decode 5 symbols from each of the first 3 streams.
            // The final stream will be decoded during the reload phase
            // to reduce register pressure.
            if false || true {
                let index: i32 = (bits.0[0] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[0] as *mut (), entry.sequence);
                bits.0[0] <<= (entry.nbBits as i32) & 0x3f;
                op.0[0] = op.0[0].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[1] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[1] as *mut (), entry.sequence);
                bits.0[1] <<= (entry.nbBits as i32) & 0x3f;
                op.0[1] = op.0[1].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[2] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[2] as *mut (), entry.sequence);
                bits.0[2] <<= (entry.nbBits as i32) & 0x3f;
                op.0[2] = op.0[2].wrapping_offset(entry.length as isize);
            }
            if false || false {
                let index: i32 = (bits.0[3] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[3] as *mut (), entry.sequence);
                bits.0[3] <<= (entry.nbBits as i32) & 0x3f;
                op.0[3] = op.0[3].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[0] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[0] as *mut (), entry.sequence);
                bits.0[0] <<= (entry.nbBits as i32) & 0x3f;
                op.0[0] = op.0[0].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[1] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[1] as *mut (), entry.sequence);
                bits.0[1] <<= (entry.nbBits as i32) & 0x3f;
                op.0[1] = op.0[1].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[2] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[2] as *mut (), entry.sequence);
                bits.0[2] <<= (entry.nbBits as i32) & 0x3f;
                op.0[2] = op.0[2].wrapping_offset(entry.length as isize);
            }
            if false || false {
                let index: i32 = (bits.0[3] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[3] as *mut (), entry.sequence);
                bits.0[3] <<= (entry.nbBits as i32) & 0x3f;
                op.0[3] = op.0[3].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[0] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[0] as *mut (), entry.sequence);
                bits.0[0] <<= (entry.nbBits as i32) & 0x3f;
                op.0[0] = op.0[0].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[1] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[1] as *mut (), entry.sequence);
                bits.0[1] <<= (entry.nbBits as i32) & 0x3f;
                op.0[1] = op.0[1].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[2] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[2] as *mut (), entry.sequence);
                bits.0[2] <<= (entry.nbBits as i32) & 0x3f;
                op.0[2] = op.0[2].wrapping_offset(entry.length as isize);
            }
            if false || false {
                let index: i32 = (bits.0[3] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[3] as *mut (), entry.sequence);
                bits.0[3] <<= (entry.nbBits as i32) & 0x3f;
                op.0[3] = op.0[3].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[0] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[0] as *mut (), entry.sequence);
                bits.0[0] <<= (entry.nbBits as i32) & 0x3f;
                op.0[0] = op.0[0].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[1] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[1] as *mut (), entry.sequence);
                bits.0[1] <<= (entry.nbBits as i32) & 0x3f;
                op.0[1] = op.0[1].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[2] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[2] as *mut (), entry.sequence);
                bits.0[2] <<= (entry.nbBits as i32) & 0x3f;
                op.0[2] = op.0[2].wrapping_offset(entry.length as isize);
            }
            if false || false {
                let index: i32 = (bits.0[3] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[3] as *mut (), entry.sequence);
                bits.0[3] <<= (entry.nbBits as i32) & 0x3f;
                op.0[3] = op.0[3].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[0] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[0] as *mut (), entry.sequence);
                bits.0[0] <<= (entry.nbBits as i32) & 0x3f;
                op.0[0] = op.0[0].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[1] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[1] as *mut (), entry.sequence);
                bits.0[1] <<= (entry.nbBits as i32) & 0x3f;
                op.0[1] = op.0[1].wrapping_offset(entry.length as isize);
            }
            if false || true {
                let index: i32 = (bits.0[2] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[2] as *mut (), entry.sequence);
                bits.0[2] <<= (entry.nbBits as i32) & 0x3f;
                op.0[2] = op.0[2].wrapping_offset(entry.length as isize);
            }
            if false || false {
                let index: i32 = (bits.0[3] >> 53i32) as i32;
                let entry: __SlateRecord_huf_decompress_c_950 = unsafe {
                    *dtable.wrapping_offset(index as isize)
                };
                MEM_write16(op.0[3] as *mut (), entry.sequence);
                bits.0[3] <<= (entry.nbBits as i32) & 0x3f;
                op.0[3] = op.0[3].wrapping_offset(entry.length as isize);
            }
            // Decode one symbol from the final stream
            HUF_4X2_DECODE_SYMBOL!(3i32, 1i32 != 0i32, bits.0, dtable, op.0);
            // Decode 4 symbols from the final stream & reload bitstreams.
            // The final stream is reloaded last, meaning that all 5 symbols
            // are decoded from the final stream before it is reloaded.
            HUF_4X2_DECODE_SYMBOL!(3i32, 1i32 != 0i32, bits.0, dtable, op.0);
            let ctz: i32 = ZSTD_countTrailingZeros64(bits.0[0]) as i32;
            let nbBits: i32 = ctz & 7;
            let nbBytes: i32 = ctz >> 3i32;
            ip.0[0] = ip.0[0].wrapping_offset(-(nbBytes as isize));
            bits.0[0] = MEM_read64(ip.0[0] as *const ()) | 1;
            bits.0[0] <<= nbBits;
            HUF_4X2_DECODE_SYMBOL!(3i32, 1i32 != 0i32, bits.0, dtable, op.0);
            let ctz: i32 = ZSTD_countTrailingZeros64(bits.0[1]) as i32;
            let nbBits: i32 = ctz & 7;
            let nbBytes: i32 = ctz >> 3i32;
            ip.0[1] = ip.0[1].wrapping_offset(-(nbBytes as isize));
            bits.0[1] = MEM_read64(ip.0[1] as *const ()) | 1;
            bits.0[1] <<= nbBits;
            HUF_4X2_DECODE_SYMBOL!(3i32, 1i32 != 0i32, bits.0, dtable, op.0);
            let ctz: i32 = ZSTD_countTrailingZeros64(bits.0[2]) as i32;
            let nbBits: i32 = ctz & 7;
            let nbBytes: i32 = ctz >> 3i32;
            ip.0[2] = ip.0[2].wrapping_offset(-(nbBytes as isize));
            bits.0[2] = MEM_read64(ip.0[2] as *const ()) | 1;
            bits.0[2] <<= nbBits;
            HUF_4X2_DECODE_SYMBOL!(3i32, 1i32 != 0i32, bits.0, dtable, op.0);
            let ctz: i32 = ZSTD_countTrailingZeros64(bits.0[3]) as i32;
            let nbBits: i32 = ctz & 7;
            let nbBytes: i32 = ctz >> 3i32;
            ip.0[3] = ip.0[3].wrapping_offset(-(nbBytes as isize));
            bits.0[3] = MEM_read64(ip.0[3] as *const ()) | 1;
            bits.0[3] <<= nbBits;
            if op.0[3] >= olimit {
                break;
            }
        }
    }
    unsafe {
        ZSTD_memcpy!(
            core::ptr::addr_of_mut!((*args).bits),
            core::ptr::addr_of_mut!(bits.0),
            core::mem::size_of::<[u64; 4]>() as u64
        );
    } // Save the final values of each of the state variables back to args.
    unsafe {
        ZSTD_memcpy__3!(
            core::ptr::addr_of_mut!((*args).ip) as *mut (),
            core::ptr::addr_of_mut!(ip.0),
            core::mem::size_of::<[*const u8; 4]>() as u64
        );
        ZSTD_memcpy!(
            core::ptr::addr_of_mut!((*args).op),
            core::ptr::addr_of_mut!(op.0),
            core::mem::size_of::<[*mut u8; 4]>() as u64
        );
    }
}

#[target_feature(enable = "lzcnt,bmi1,bmi2")]
unsafe fn HUF_decompress4X2_usingDTable_internal_fast(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
    loopFn: Option<unsafe extern "C" fn(*mut __SlateRecord_huf_decompress_c_170)>,
) -> u64 {
    let dt: *const () = DTable.wrapping_offset(1 as isize) as *const ();
    let ilowest: *const u8 = cSrc as *const u8;
    let oend: *mut u8 = ZSTD_maybeNullPtrAdd(dst as *mut u8, dstSize as i64);
    let mut args: __SlateRecord_huf_decompress_c_170 = __SlateRecord_huf_decompress_c_170::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(args) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 152usize) };
    }
    let ret: u64 = HUF_DecompressFastArgs_init(
        core::ptr::addr_of_mut!(args),
        dst,
        dstSize,
        cSrc,
        cSrcSize,
        DTable,
    );
    FORWARD_IF_ERROR!(ret, c"Failed to init asm args".as_ptr() as *mut u8);
    if ret == 0 {
        return 0;
    }
    0i32;
    unsafe { loopFn.unwrap()(core::ptr::addr_of_mut!(args)) };
    // note : op4 already verified within main loop
    0i32;
    0i32;
    0i32;
    0i32;
    0i32;
    0i32;
    0i32;
    ilowest;
    // finish bitStreams one by one
    let segmentSize: u64 = dstSize.wrapping_add(3) / 4;
    let mut segmentEnd: *mut u8 = dst as *mut u8;
    for i in 0i32..4i32 {
        let mut bit: __SlateRecord_bitstream_h_84 = __SlateRecord_bitstream_h_84::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(bit) as *mut _) as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize)
            };
        }
        if segmentSize
            <= unsafe { (oend.offset_from(segmentEnd as *mut u8) as i64) as u64 } {
            segmentEnd = segmentEnd.wrapping_offset(segmentSize as isize);
        } else {
            segmentEnd = oend;
        }
        FORWARD_IF_ERROR!(
            {
                let __t0 = core::ptr::addr_of_mut!(args)
                    as *const __SlateRecord_huf_decompress_c_170;
                HUF_initRemainingDStream(&mut bit, __t0, i, segmentEnd)
            },
            c"corruption".as_ptr() as *mut u8
        );
        let __v0: u64 = {
            let __t1 = args.op[i as usize];
            let __t2 = HUF_DECODER_FAST_TABLELOG as u32;
            HUF_decodeStreamX2(
                __t1,
                &mut bit,
                segmentEnd,
                dt as *const __SlateRecord_huf_decompress_c_950,
                __t2,
            )
        };
        args.op[i as usize] = args.op[i as usize].wrapping_offset(__v0 as isize);
        if args.op[i as usize] != segmentEnd {
            return ERROR!();
        }
    }
    // decoded size
    dstSize
}

fn HUF_decompress4X2_usingDTable_internal(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
    flags: i32,
) -> u64 {
    let mut fallbackFn: Option<unsafe extern "C" fn(*mut (), u64, *const (), u64, *const u32) -> u64> = Some(
        HUF_decompress4X2_usingDTable_internal_default,
    );
    let loopFn: Option<unsafe extern "C" fn(*mut __SlateRecord_huf_decompress_c_170)> = Some(
        HUF_decompress4X2_usingDTable_internal_fast_c_loop,
    );
    if flags & (HUF_flags_bmi2 as i32) != 0 {
        fallbackFn = Some(HUF_decompress4X2_usingDTable_internal_bmi2);
    } else {
        return unsafe { fallbackFn.unwrap()(dst, dstSize, cSrc, cSrcSize, DTable) };
    }
    if HUF_ENABLE_FAST_DECODE != 0 && flags & (HUF_flags_disableFast as i32) == 0 {
        let ret: u64 = unsafe {
            HUF_decompress4X2_usingDTable_internal_fast(
                dst,
                dstSize,
                cSrc,
                cSrcSize,
                DTable,
                loopFn,
            )
        };
        if ret != 0 {
            return ret;
        }
    }
    unsafe { fallbackFn.unwrap()(dst, dstSize, cSrc, cSrcSize, DTable) }
}

fn HUF_decompress1X2_usingDTable_internal_default(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    HUF_decompress1X2_usingDTable_internal_body(dst, dstSize, cSrc, cSrcSize, DTable)
}

#[target_feature(enable = "lzcnt,bmi1,bmi2")]
unsafe fn HUF_decompress1X2_usingDTable_internal_bmi2(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
) -> u64 {
    HUF_decompress1X2_usingDTable_internal_body(dst, dstSize, cSrc, cSrcSize, DTable)
}

fn HUF_decompress1X2_usingDTable_internal(
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
    flags: i32,
) -> u64 {
    if flags & (HUF_flags_bmi2 as i32) != 0 {
        return unsafe {
            HUF_decompress1X2_usingDTable_internal_bmi2(
                dst,
                dstSize,
                cSrc,
                cSrcSize,
                DTable,
            )
        };
    }
    HUF_decompress1X2_usingDTable_internal_default(dst, dstSize, cSrc, cSrcSize, DTable)
}

#[unsafe(no_mangle)]
extern "C" fn HUF_decompress1X2_DCtx_wksp(
    DCtx: *mut u32,
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    mut cSrcSize: u64,
    workSpace: *mut (),
    wkspSize: u64,
    flags: i32,
) -> u64 {
    let mut ip: *const u8 = cSrc as *const u8;
    let hSize: u64 = HUF_readDTableX2_wksp(
        DCtx,
        cSrc,
        cSrcSize,
        workSpace,
        wkspSize,
        flags,
    );
    if ERR_isError(hSize) != 0 {
        return hSize;
    }
    if hSize >= cSrcSize {
        return ERROR__2!();
    }
    ip = ip.wrapping_offset(hSize as isize);
    cSrcSize = cSrcSize.wrapping_sub(hSize);
    HUF_decompress1X2_usingDTable_internal(
        dst,
        dstSize,
        ip as *const (),
        cSrcSize,
        DCtx as *const u32,
        flags,
    )
}

fn HUF_decompress4X2_DCtx_wksp(
    dctx: *mut u32,
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    mut cSrcSize: u64,
    workSpace: *mut (),
    wkspSize: u64,
    flags: i32,
) -> u64 {
    let mut ip: *const u8 = cSrc as *const u8;
    let hSize: u64 = HUF_readDTableX2_wksp(
        dctx,
        cSrc,
        cSrcSize,
        workSpace,
        wkspSize,
        flags,
    );
    if ERR_isError(hSize) != 0 {
        return hSize;
    }
    if hSize >= cSrcSize {
        return ERROR__2!();
    }
    ip = ip.wrapping_offset(hSize as isize);
    cSrcSize = cSrcSize.wrapping_sub(hSize);
    HUF_decompress4X2_usingDTable_internal(
        dst,
        dstSize,
        ip as *const (),
        cSrcSize,
        dctx as *const u32,
        flags,
    )
}

// Universal decompression selectors
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_huf_decompress_c_1790 {
    tableTime: u32,
    decode256Time: u32,
}

/// Quantization
/// single, double
/// single, double, quad
/// Q==0 : impossible
/// Q==1 : impossible
/// Q == 2 : 12-18%
/// Q == 3 : 18-25%
/// Q == 4 : 25-32%
/// Q == 5 : 32-38%
/// Q == 6 : 38-44%
/// Q == 7 : 44-50%
/// Q == 8 : 50-56%
/// Q == 9 : 56-62%
/// Q ==10 : 62-69%
/// Q ==11 : 69-75%
/// Q ==12 : 75-81%
/// Q ==13 : 81-87%
/// Q ==14 : 87-93%
/// Q ==15 : 93-99%
static algoTime: __SlateAlign16<[[__SlateRecord_huf_decompress_c_1790; 2]; 16]> = __SlateAlign16(
    [
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 0u32,
                decode256Time: 0u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 1u32,
                decode256Time: 1u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 0u32,
                decode256Time: 0u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 1u32,
                decode256Time: 1u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 150u32,
                decode256Time: 216u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 381u32,
                decode256Time: 119u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 170u32,
                decode256Time: 205u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 514u32,
                decode256Time: 112u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 177u32,
                decode256Time: 199u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 539u32,
                decode256Time: 110u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 197u32,
                decode256Time: 194u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 644u32,
                decode256Time: 107u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 221u32,
                decode256Time: 192u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 735u32,
                decode256Time: 107u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 256u32,
                decode256Time: 189u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 881u32,
                decode256Time: 106u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 359u32,
                decode256Time: 188u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 1167u32,
                decode256Time: 109u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 582u32,
                decode256Time: 187u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 1570u32,
                decode256Time: 114u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 688u32,
                decode256Time: 187u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 1712u32,
                decode256Time: 122u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 825u32,
                decode256Time: 186u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 1965u32,
                decode256Time: 136u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 976u32,
                decode256Time: 185u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 2131u32,
                decode256Time: 150u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 1180u32,
                decode256Time: 186u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 2070u32,
                decode256Time: 175u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 1377u32,
                decode256Time: 185u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 1731u32,
                decode256Time: 202u32,
            },
        ],
        [
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 1412u32,
                decode256Time: 185u32,
            },
            __SlateRecord_huf_decompress_c_1790 {
                tableTime: 1695u32,
                decode256Time: 202u32,
            },
        ],
    ],
);

/// HUF_selectDecoder() :
///  Tells which decoder is likely to decode faster,
///  based on a set of pre-computed metrics.
/// @return : 0==HUF_decompress4X1, 1==HUF_decompress4X2 .
///  Assumption : 0 < dstSize <= 128 KB
#[unsafe(no_mangle)]
extern "C" fn HUF_selectDecoder(dstSize: u64, cSrcSize: u64) -> u32 {
    0i32;
    0i32;
    // decoder timing evaluation
    let Q: u32 = if cSrcSize >= dstSize {
        15
    } else {
        (cSrcSize.wrapping_mul(16) / dstSize) as u32
    }; // Q < 16
    let D256: u32 = (dstSize >> 8i32) as u32;
    let DTime0: u32 = algoTime.0[Q as usize][0].tableTime
        .wrapping_add(algoTime.0[Q as usize][0].decode256Time.wrapping_mul(D256));
    let mut DTime1: u32 = algoTime.0[Q as usize][1].tableTime
        .wrapping_add(algoTime.0[Q as usize][1].decode256Time.wrapping_mul(D256));
    DTime1 = DTime1
        .wrapping_add(
            DTime1 >> 5i32,
        ); // small advantage to algorithm using less memory, to reduce cache eviction
    (DTime1 < DTime0) as u32
}

#[unsafe(no_mangle)]
extern "C" fn HUF_decompress1X_DCtx_wksp(
    dctx: *mut u32,
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    workSpace: *mut (),
    wkspSize: u64,
    flags: i32,
) -> u64 {
    // validation checks
    if dstSize == 0 {
        return ERROR__4!();
    }
    if cSrcSize > dstSize {
        return ERROR!();
    } // invalid
    if cSrcSize == dstSize {
        ZSTD_memcpy__5!(dst, cSrc, dstSize);
        return dstSize;
    } // not compressed
    if cSrcSize == 1 {
        unsafe {
            ZSTD_memset__2!(dst, *(cSrc as *const u8), dstSize);
        }
        return dstSize;
    } // RLE
    let algoNb: u32 = HUF_selectDecoder(dstSize, cSrcSize);
    if algoNb != 0 {
        HUF_decompress1X2_DCtx_wksp(
            dctx,
            dst,
            dstSize,
            cSrc,
            cSrcSize,
            workSpace,
            wkspSize,
            flags,
        )
    } else {
        HUF_decompress1X1_DCtx_wksp(
            dctx,
            dst,
            dstSize,
            cSrc,
            cSrcSize,
            workSpace,
            wkspSize,
            flags,
        )
    }
}

#[unsafe(no_mangle)]
extern "C" fn HUF_decompress1X_usingDTable(
    dst: *mut (),
    maxDstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
    flags: i32,
) -> u64 {
    let dtd: __SlateRecord_huf_decompress_c_138 = HUF_getDTableDesc(DTable);
    if dtd.tableType != 0 {
        HUF_decompress1X2_usingDTable_internal(
            dst,
            maxDstSize,
            cSrc,
            cSrcSize,
            DTable,
            flags,
        )
    } else {
        HUF_decompress1X1_usingDTable_internal(
            dst,
            maxDstSize,
            cSrc,
            cSrcSize,
            DTable,
            flags,
        )
    }
}

#[unsafe(no_mangle)]
extern "C" fn HUF_decompress1X1_DCtx_wksp(
    dctx: *mut u32,
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    mut cSrcSize: u64,
    workSpace: *mut (),
    wkspSize: u64,
    flags: i32,
) -> u64 {
    let mut ip: *const u8 = cSrc as *const u8;
    let hSize: u64 = HUF_readDTableX1_wksp(
        dctx,
        cSrc,
        cSrcSize,
        workSpace,
        wkspSize,
        flags,
    );
    if ERR_isError(hSize) != 0 {
        return hSize;
    }
    if hSize >= cSrcSize {
        return ERROR__2!();
    }
    ip = ip.wrapping_offset(hSize as isize);
    cSrcSize = cSrcSize.wrapping_sub(hSize);
    HUF_decompress1X1_usingDTable_internal(
        dst,
        dstSize,
        ip as *const (),
        cSrcSize,
        dctx as *const u32,
        flags,
    )
}

#[unsafe(no_mangle)]
extern "C" fn HUF_decompress4X_usingDTable(
    dst: *mut (),
    maxDstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    DTable: *const u32,
    flags: i32,
) -> u64 {
    let dtd: __SlateRecord_huf_decompress_c_138 = HUF_getDTableDesc(DTable);
    if dtd.tableType != 0 {
        HUF_decompress4X2_usingDTable_internal(
            dst,
            maxDstSize,
            cSrc,
            cSrcSize,
            DTable,
            flags,
        )
    } else {
        HUF_decompress4X1_usingDTable_internal(
            dst,
            maxDstSize,
            cSrc,
            cSrcSize,
            DTable,
            flags,
        )
    }
}

#[unsafe(no_mangle)]
extern "C" fn HUF_decompress4X_hufOnly_wksp(
    dctx: *mut u32,
    dst: *mut (),
    dstSize: u64,
    cSrc: *const (),
    cSrcSize: u64,
    workSpace: *mut (),
    wkspSize: u64,
    flags: i32,
) -> u64 {
    // validation checks
    if dstSize == 0 {
        return ERROR__4!();
    }
    if cSrcSize == 0 {
        return ERROR!();
    }
    let algoNb: u32 = HUF_selectDecoder(dstSize, cSrcSize);
    if algoNb != 0 {
        HUF_decompress4X2_DCtx_wksp(
            dctx,
            dst,
            dstSize,
            cSrc,
            cSrcSize,
            workSpace,
            wkspSize,
            flags,
        )
    } else {
        HUF_decompress4X1_DCtx_wksp(
            dctx,
            dst,
            dstSize,
            cSrc,
            cSrcSize,
            workSpace,
            wkspSize,
            flags,
        )
    }
}
