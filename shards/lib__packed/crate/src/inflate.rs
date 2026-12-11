
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
//! inflate.c -- zlib decompression
//! Copyright (C) 1995-2005 Mark Adler
//! For conditions of distribution and use, see copyright notice in zlib.h
//!
//! Based on zlib 1.2.3 but modified for the Linux Kernel by
//! Richard Purdie <richard@openedhand.com>
//!
//! Changes mainly for static instead of dynamic memory allocation
//! 32K LZ77 window
//! This counts to 15. Any more, it will return 16th argument.
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! kcsan_check_read - check regular read access for races
//!
//! @ptr: address of access
//! @size: size of access
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
//! Value too large for defined data type
//! IS_ERR_VALUE - Detect an error pointer.
//! @x: The pointer to check.
//!
//! Like IS_ERR(), but does not generate a compiler warning if result is unused.
//! check_add_overflow() - Calculate addition with overflow checking
//! @a: first addend
//! @b: second addend
//! @d: pointer to store sum
//!
//! Returns true on wrap-around, false otherwise.
//!
//! *@d holds the results of the attempted addition, regardless of whether
//! wrap-around occurred.
//! See linux/instrumentation.h
//! 64 bit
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
//! Begin/end of an instrumentation safe region
//! __ADDRESSABLE() is used to ensure the key symbol doesn't get stripped from
//! the symbol table so that objtool can reference it when it generates the
//! .static_call_sites section.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! strlen("ratelimit") + 1
//! label
//! const_*() definitions provide good compile-time optimizations when
//! the passed arguments can be resolved at compile time.
//! Many architecture-specific non-atomic bitops contain inline asm code and due
//! to that the compiler can't optimize them to compile-time expressions or
//! constants. In contrary, generic_*() helpers are defined in pure C and
//! compilers optimize them just well.
//! Therefore, to make `unsigned long foo = 0; __set_bit(BAR, &foo)` effectively
//! equal to `unsigned long foo = BIT(BAR)`, pick the generic C alternative when
//! the arguments can be resolved at compile time. That expression itself is a
//! constant and doesn't bring any functional changes to the rest of cases.
//! The casts to `uintptr_t` are needed to mitigate `-Waddress` warnings when
//! passing a bitmap from .bss or .data (-> `!!addr` is always true).
//! We do the locked ops that don't return the old value as
//! a mask operation on a byte.
//! "popcnt" POPCNT instruction
//! Compile time versions of __arch_hweightN()
//! ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
//! @n: parameter
//!
//! constant-capable log of base 2 calculation
//! - this can be used to initialise global variables from constant data, hence
//! the massive ternary operator construction
//!
//! selects the appropriately-sized optimised version depending on sizeof(n)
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
// Note: do not use this directly. Instead, use __alloc_size() since it is conditionally
// available and includes other attributes. For GCC < 9.1, __alloc_size__ gets undefined
// in compiler-gcc.h, due to misbehaviors.
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-alloc_005fsize-function-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#alloc-size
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
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-format-function-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#format
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-malloc-function-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#malloc
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-noreturn-function-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#noreturn
// clang: https://clang.llvm.org/docs/AttributeReference.html#id1
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-packed-type-attribute
// clang: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-packed-variable-attribute
// gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-pure-function-attribute
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-section-function-attribute
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-section-variable-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#section-declspec-allocate
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-warn_005funused_005fresult-function-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#nodiscard-warn-unused-result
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
// Concatenate two parameters, but allow them to be expanded beforehand.
// This version is i.e. to prevent dead stores elimination on @ptr
// where gcc and llvm may behave differently when otherwise using
// normal barrier(): while gcc behavior gets along with a normal
// barrier(), llvm needs an explicit input variable to be assumed
// clobbered. The issue is as follows: while the inline asm might
// access any memory it wants, the compiler could have fit all of
// @ptr into memory registers instead, and since @ptr never escaped
// from that, it proved that the inline asm wasn't touching any of
// it. This version works well with both compilers, i.e. we're telling
// the compiler that the inline asm absolutely may see the contents
// of @ptr. See also: https://llvm.org/bugs/show_bug.cgi?id=15495
// Format: __UNIQUE_ID_<name>_<__COUNTER__>
// Force the compiler to emit 'sym' as a symbol, so that we can reference
// it from inline assembler. Necessary in case 'sym' could be inlined
// otherwise, or eliminated entirely due to lack of references that are
// visible to the compiler.
// Useful shorthand for "is this condition known at compile-time?"
//
// Note that the condition may involve non-constant values,
// but the compiler may know enough about the details of the
// values to determine that the condition is statically true.
// kcsan_check_write - check regular write access for races
//
// @ptr: address of access
// @size: size of access
// kcsan_check_read_write - check regular read-write access for races
//
// @ptr: address of access
// @size: size of access
// check_sub_overflow() - Calculate subtraction with overflow checking
// @a: minuend; value to subtract from
// @b: subtrahend; value to subtract from @a
// @d: pointer to store difference
//
// Returns true on wrap-around, false otherwise.
//
// *@d holds the results of the attempted subtraction, regardless of whether
// wrap-around occurred.
// check_mul_overflow() - Calculate multiplication with overflow checking
// @a: first factor
// @b: second factor
// @d: pointer to store product
//
// Returns true on wrap-around, false otherwise.
//
// *@d holds the results of the attempted multiplication, regardless of whether
// wrap-around occurred.
// This should be used to refer to an instruction that is considered
// terminating, like a noreturn CALL or UD2 when we know they are not -- eg
// WARN using UD2.
// Because instrumentation_{begin,end}() can nest, objtool validation considers
// _begin() a +1 and _end() a -1 and computes a sum over the instructions.
// When the value is greater than 0, we consider instrumentation allowed.
//
// There is a problem with code like:
//
// noinstr void foo()
// {
// 	instrumentation_begin();
// 	...
// 	if (cond) {
// 		instrumentation_begin();
// 		...
// 		instrumentation_end();
// 	}
// 	bar();
// 	instrumentation_end();
// }
//
// If instrumentation_end() would be an empty label, like all the other
// annotations, the inner _end(), which is at the end of a conditional block,
// would land on the instruction after the block.
//
// If we then consider the sum of the !cond path, we'll see that the call to
// bar() is with a 0-value, even though, we meant it to happen with a positive
// value.
//
// To avoid this, have _end() be a NOP instruction, this ensures it will be
// part of the condition block and does not escape.
// __swahw32 - return a word-swapped 32-bit value
// @x: value to wordswap
//
// __swahw32(0x12340000) is 0x00001234
// __swahb32 - return a high and low byte-swapped 32-bit value
// @x: value to byteswap
//
// __swahb32(0x12345678) is 0x34127856
// new instruction
// feature + flags
// source len
// replacement len
// replacement
// alternative assembly primitive:
// The following macros are non-atomic versions of their non-underscored
// counterparts.
// __ffs - find first set bit in word
// @word: The word to search
//
// Undefined if no bit exists, so code should check against 0 first.
// Check that the bitops prototypes are sane
// order_base_2 - calculate the (rounded up) base 2 order of the argument
// @n: parameter
//
// The first few values calculated by this routine:
//  ob2(0) = 0
//  ob2(1) = 0
//  ob2(2) = 1
//  ob2(3) = 2
//  ob2(4) = 2
//  ob2(5) = 3
//  ... and so on.
// Optional: only supported since gcc >= 15, clang >= 19
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Other-Builtins.html#index-_005f_005fbuiltin_005fcounted_005fby_005fref
// clang: https://clang.llvm.org/docs/LanguageExtensions.html#builtin-counted-by-ref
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
const BASE: i64 = 65521i64;

/// Return the low n bits of the bit accumulator (n < 16)
macro_rules! BITS {
    ($n:expr, $hold:expr) => {
        (($hold) as u32) & (1u32 << $n).wrapping_sub(1)
    };
}

/// Remove zero to seven bits as needed to go to a byte boundary
macro_rules! BYTEBITS {
    ($hold:expr, $bits:expr) => {
        $hold >>= ($bits) & 7;
        $bits = $bits.wrapping_sub(($bits) & 7);
    };
}

macro_rules! DO16 {
    ($buf:expr, $s1:expr, $s2:expr) => {
        DO8!($buf, 0i32, $s1, $s2);
        DO8!($buf, 8i32, $s1, $s2);
    };
}

macro_rules! DO1 {
    ($buf:expr, $i:expr, $s1:expr, $s2:expr) => {
        $s1 = $s1.wrapping_add(unsafe { *$buf.wrapping_offset(($i) as isize) as u64 });
        $s2 = $s2.wrapping_add($s1);
    };
}

macro_rules! DO2 {
    ($buf:expr, $i:expr, $s1:expr, $s2:expr) => {
        DO1!($buf, $i, $s1, $s2);
        DO1!($buf, $i.wrapping_add(1), $s1, $s2);
    };
}

macro_rules! DO4 {
    ($buf:expr, $i:expr, $s1:expr, $s2:expr) => {
        DO2!($buf, $i, $s1, $s2);
        DO2!($buf, $i.wrapping_add(2), $s1, $s2);
    };
}

macro_rules! DO8 {
    ($buf:expr, $i:expr, $s1:expr, $s2:expr) => {
        DO4!($buf, $i, $s1, $s2);
        DO4!($buf, $i.wrapping_add(4), $s1, $s2);
    };
}

/// Remove n bits from the bit accumulator
macro_rules! DROPBITS__2 {
    ($n:expr, $hold:expr, $bits:expr) => {
        $hold >>= ($n) as i32;
        $bits = $bits.wrapping_sub(($n) as u32);
    };
}

/// Remove n bits from the bit accumulator
macro_rules! DROPBITS {
    ($n:expr, $hold:expr, $bits:expr) => {
        $hold >>= $n;
        $bits = $bits.wrapping_sub(($n) as u32);
    };
}

macro_rules! INFLATE_NEED_CHECKSUM {
    () => {
        1i32
    };
}

macro_rules! INFLATE_NEED_UPDATEWINDOW {
    () => {
        1i32
    };
}

macro_rules! INFLATE_RESET_HOOK {
    () => {};
}

macro_rules! INFLATE_TYPEDO_HOOK {
    () => {};
}

/// Clear the input bit accumulator
macro_rules! INITBITS {
    ($hold:expr, $bits:expr) => {
        $hold = 0;
        $bits = 0;
    };
}

/// Load registers with state in inflate() for speed
macro_rules! LOAD {
    ($put:expr, $strm:expr, $left:expr, $next:expr, $have:expr, $hold:expr, $state:expr, $bits:expr) => {
        $put = unsafe { (*$strm).next_out };
        $left = unsafe { (*$strm).avail_out as u32 };
        $next = unsafe { (*$strm).next_in };
        $have = unsafe { (*$strm).avail_in as u32 };
        $hold = unsafe { (*$state).hold };
        $bits = unsafe { (*$state).bits };
    };
}

const NMAX: i32 = 5552i32;

/// Restore state from registers in inflate()
macro_rules! RESTORE {
    ($strm:expr, $put:expr, $left:expr, $next:expr, $have:expr, $state:expr, $hold:expr, $bits:expr) => {
        unsafe {
            (*$strm).next_out = $put;
            (*$strm).avail_out = ($left) as u64;
            (*$strm).next_in = $next;
            (*$strm).avail_in = ($have) as u64;
            (*$state).hold = $hold;
            (*$state).bits = $bits;
        }
    };
}

/// Reverse the bytes in a 32-bit value
macro_rules! REVERSE {
    ($q:expr) => {
        (($q) >> 24i32 & 0xff)
            .wrapping_add(($q) >> 8i32 & 0xff00)
            .wrapping_add((($q) & 0xff00) << 8i32)
            .wrapping_add((($q) & 0xff) << 24i32)
    };
}

/// check function to use adler32() for zlib or crc32() for gzip
macro_rules! UPDATE__2 {
    ($check:expr, $buf:expr, $len:expr) => {
        zlib_adler32($check, $buf, ($len) as u32)
    };
}

/// check function to use adler32() for zlib or crc32() for gzip
macro_rules! UPDATE {
    ($check:expr, $buf:expr, $len:expr) => {
        zlib_adler32($check, ($buf) as *const u8, $len)
    };
}

macro_rules! WS {
    ($strm:expr) => {
        unsafe { (*$strm).workspace as *mut inflate_workspace }
    };
}

const Z_BLOCK: i32 = 6i32;

macro_rules! Z_BUF_ERROR {
    () => {
        5i32.wrapping_neg()
    };
}

macro_rules! Z_DATA_ERROR {
    () => {
        3i32.wrapping_neg()
    };
}

const Z_DEFLATED: i32 = 8i32;

const Z_FINISH: i32 = 5i32;

macro_rules! Z_MEM_ERROR {
    () => {
        4i32.wrapping_neg()
    };
}

const Z_NEED_DICT: i32 = 2i32;

const Z_OK: i32 = 0i32;

const Z_PACKET_FLUSH: i32 = 2i32;

const Z_STREAM_END: i32 = 1i32;

macro_rules! Z_STREAM_ERROR {
    () => {
        2i32.wrapping_neg()
    };
}

unsafe extern "C" {
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn zlib_inflate_table(
        arg0: u32,
        arg1: *mut u16,
        arg2: u32,
        arg3: *mut *mut __SlateRecord_inftrees_h_27,
        arg4: *mut u32,
        arg5: *mut u16,
    ) -> i32;
    fn inflate_fast(arg0: *mut z_stream_s, arg1: u32);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct internal_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct z_stream_s {
    next_in: *const u8,
    avail_in: u64,
    total_in: u64,
    next_out: *mut u8,
    avail_out: u64,
    total_out: u64,
    msg: *mut u8,
    state: *mut internal_state,
    workspace: *mut (),
    data_type: i32,
    adler: u64,
    reserved: u64,
}

fn zlib_adler32(adler: u64, mut buf: *const u8, mut len: u32) -> u64 {
    let mut s1: u64 = adler & 0xffff;
    let mut s2: u64 = adler >> 16i32 & 0xffff;
    let mut k: i32 = 0;
    if ::slate_support::opaque_is_null(buf) {
        return 1;
    }
    while len > 0 {
        k = (if len < (NMAX as u32) { len } else { NMAX as u32 }) as i32;
        len = len.wrapping_sub(k as u32);
        while k >= 16 {
            DO16!(buf, s1, s2);
            buf = buf.wrapping_offset(16 as isize);
            k = k.wrapping_sub(16);
        }
        if k != 0 {
            loop {
                let __v1: *const u8 = buf;
                buf = __v1.wrapping_offset(1 as isize);
                s1 = s1.wrapping_add(unsafe { *__v1 as u64 });
                s2 = s2.wrapping_add(s1);
                let __v3: i32 = k.wrapping_sub(1);
                k = __v3;
                if __v3 == 0 {
                    break;
                }
            }
        }
        s1 %= BASE as u64;
        s2 %= BASE as u64;
    }
    s2 << 16i32 | s1
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_inftrees_h_27 {
    op: u8,
    bits: u8,
    val: u16,
}

impl __SlateRecord_inftrees_h_27 {
    const ZERO: Self = Self {
        op: 0u8,
        bits: 0u8,
        val: 0u16,
    };
}

// Maximum size of dynamic tree.  The maximum found in a long but non-
// exhaustive search was 1444 code structures (852 for length/literals
// and 592 for distances, the latter actually the result of an
// exhaustive search).  The true maximum is not known, but the value
// below is more than safe.
#[repr(C)]
#[derive(Clone, Copy)]
struct inflate_state {
    mode: u32,
    last: i32,
    wrap: i32,
    havedict: i32,
    flags: i32,
    dmax: u32,
    check: u64,
    total: u64,
    wbits: u32,
    wsize: u32,
    whave: u32,
    write: u32,
    window: *mut u8,
    hold: u64,
    bits: u32,
    length: u32,
    offset: u32,
    extra: u32,
    lencode: *const __SlateRecord_inftrees_h_27,
    distcode: *const __SlateRecord_inftrees_h_27,
    lenbits: u32,
    distbits: u32,
    ncode: u32,
    nlen: u32,
    ndist: u32,
    have: u32,
    next: *mut __SlateRecord_inftrees_h_27,
    lens: [u16; 320],
    work: [u16; 288],
    codes: [__SlateRecord_inftrees_h_27; 2048],
}

const CODES: u32 = 0;

const LENS: u32 = 1;

const DISTS: u32 = 2;

const HEAD: u32 = 0;

const DICTID: u32 = 9;

const DICT: u32 = 10;

const TYPE: u32 = 11;

const TYPEDO: u32 = 12;

const STORED: u32 = 13;

const COPY: u32 = 14;

const TABLE: u32 = 15;

const LENLENS: u32 = 16;

const CODELENS: u32 = 17;

const LEN: u32 = 18;

const LENEXT: u32 = 19;

const DIST: u32 = 20;

const DISTEXT: u32 = 21;

const MATCH: u32 = 22;

const LIT: u32 = 23;

const CHECK: u32 = 24;

const DONE: u32 = 26;

const BAD: u32 = 27;

const MEM: u32 = 28;

const SYNC: u32 = 29;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(C)]
#[derive(Clone, Copy)]
struct inflate_workspace {
    inflate_state: inflate_state,
    working_window: [u8; 32768],
}

// architecture-specific bits
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.inflate.zlib_inflate_workspacesize")]
extern "C" fn zlib_inflate_workspacesize() -> i32 {
    core::mem::size_of::<inflate_workspace>() as i32
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.inflate.zlib_inflateReset")]
extern "C" fn zlib_inflateReset(strm: *mut z_stream_s) -> i32 {
    let mut state: *mut inflate_state = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(strm)
        || ::slate_support::opaque_is_null(unsafe { (*strm).state }) {
        return Z_STREAM_ERROR!();
    }
    state = unsafe { (*strm).state as *mut inflate_state };
    unsafe {
        (*state).total = 0;
        (*strm).total_out = 0;
        (*strm).total_in = 0;
        (*strm).msg = core::ptr::null_mut::<u8>();
        (*strm).adler = 1;
    } // to support ill-conceived Java test suite
    unsafe {
        (*state).mode = HEAD;
        (*state).last = 0;
        (*state).havedict = 0;
        (*state).dmax = 32768;
        (*state).hold = 0;
        (*state).bits = 0;
    }
    let __v0: *mut __SlateRecord_inftrees_h_27 = unsafe { (*state).codes.as_mut_ptr() };
    unsafe {
        (*state).next = __v0;
    }
    let __v1: *const __SlateRecord_inftrees_h_27 = __v0
        as *const __SlateRecord_inftrees_h_27;
    unsafe {
        (*state).distcode = __v1;
        (*state).lencode = __v1;
    }
    // Initialise Window
    unsafe {
        (*state).wsize = 1u32 << (*state).wbits;
        (*state).write = 0;
        (*state).whave = 0;
    }
    INFLATE_RESET_HOOK!();
    Z_OK
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.inflate.zlib_inflateInit2")]
extern "C" fn zlib_inflateInit2(strm: *mut z_stream_s, mut windowBits: i32) -> i32 {
    let mut state: *mut inflate_state = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(strm) {
        return Z_STREAM_ERROR!();
    }
    unsafe {
        (*strm).msg = core::ptr::null_mut::<u8>();
    } // in case we return an error
    state = unsafe { core::ptr::addr_of_mut!((*WS!(strm)).inflate_state) };
    unsafe {
        (*strm).state = state as *mut internal_state;
    }
    if windowBits < 0 {
        unsafe {
            (*state).wrap = 0;
        }
        windowBits = windowBits.wrapping_neg();
    } else {
        unsafe {
            (*state).wrap = (windowBits >> 4i32).wrapping_add(1);
        }
    }
    if windowBits < 8 || windowBits > 15 {
        return Z_STREAM_ERROR!();
    }
    unsafe {
        (*state).wbits = windowBits as u32;
        (*state).window = (*WS!(strm)).working_window
            .as_mut_ptr()
            .wrapping_offset(0 as isize);
    }
    zlib_inflateReset(strm)
}

/// Return state with length and distance decoding tables and index sizes set to
/// fixed code decoding.  This returns fixed tables from inffixed.h.
fn zlib_fixedtables(state: *mut inflate_state) {
    // inffixed.h -- table for decoding fixed codes
    // Generated automatically by makefixed().
    // WARNING: this file should *not* be used by applications. It
    // is part of the implementation of the compression library and
    // is subject to change. Applications should only use zlib.h.
    unsafe {
        (*state).lencode = core::ptr::addr_of!(lenfix.0)
            as *const __SlateRecord_inftrees_h_27;
        (*state).lenbits = 9;
        (*state).distcode = core::ptr::addr_of!(distfix.0)
            as *const __SlateRecord_inftrees_h_27;
        (*state).distbits = 5;
    }
}

static lenfix: __SlateAlign16<[__SlateRecord_inftrees_h_27; 512]> = __SlateAlign16(
    [
        __SlateRecord_inftrees_h_27 {
            op: 96u8,
            bits: 7u8,
            val: 0u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 80u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 16u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 8u8,
            val: 115u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 31u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 112u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 48u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 192u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 10u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 96u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 32u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 160u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 0u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 128u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 64u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 224u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 6u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 88u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 24u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 144u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 59u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 120u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 56u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 208u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 17u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 104u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 40u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 176u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 8u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 136u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 72u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 240u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 4u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 84u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 20u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 21u8,
            bits: 8u8,
            val: 227u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 43u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 116u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 52u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 200u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 13u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 100u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 36u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 168u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 4u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 132u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 68u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 232u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 8u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 92u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 28u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 152u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 83u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 124u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 60u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 216u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 23u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 108u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 44u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 184u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 12u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 140u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 76u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 248u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 3u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 82u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 18u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 21u8,
            bits: 8u8,
            val: 163u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 35u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 114u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 50u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 196u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 11u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 98u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 34u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 164u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 2u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 130u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 66u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 228u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 7u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 90u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 26u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 148u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 67u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 122u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 58u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 212u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 19u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 106u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 42u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 180u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 10u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 138u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 74u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 244u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 5u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 86u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 22u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 64u8,
            bits: 8u8,
            val: 0u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 51u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 118u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 54u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 204u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 15u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 102u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 38u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 172u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 6u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 134u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 70u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 236u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 9u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 94u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 30u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 156u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 99u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 126u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 62u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 220u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 27u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 110u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 46u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 188u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 14u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 142u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 78u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 252u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 96u8,
            bits: 7u8,
            val: 0u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 81u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 17u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 21u8,
            bits: 8u8,
            val: 131u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 31u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 113u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 49u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 194u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 10u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 97u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 33u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 162u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 1u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 129u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 65u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 226u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 6u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 89u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 25u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 146u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 59u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 121u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 57u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 210u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 17u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 105u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 41u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 178u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 9u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 137u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 73u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 242u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 4u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 85u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 21u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 8u8,
            val: 258u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 43u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 117u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 53u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 202u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 13u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 101u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 37u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 170u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 5u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 133u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 69u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 234u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 8u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 93u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 29u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 154u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 83u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 125u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 61u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 218u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 23u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 109u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 45u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 186u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 13u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 141u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 77u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 250u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 3u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 83u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 19u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 21u8,
            bits: 8u8,
            val: 195u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 35u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 115u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 51u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 198u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 11u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 99u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 35u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 166u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 3u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 131u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 67u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 230u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 7u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 91u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 27u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 150u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 67u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 123u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 59u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 214u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 19u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 107u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 43u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 182u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 11u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 139u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 75u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 246u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 5u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 87u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 23u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 64u8,
            bits: 8u8,
            val: 0u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 51u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 119u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 55u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 206u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 15u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 103u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 39u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 174u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 7u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 135u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 71u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 238u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 9u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 95u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 31u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 158u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 99u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 127u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 63u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 222u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 27u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 111u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 47u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 190u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 15u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 143u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 79u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 254u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 96u8,
            bits: 7u8,
            val: 0u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 80u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 16u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 8u8,
            val: 115u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 31u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 112u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 48u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 193u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 10u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 96u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 32u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 161u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 0u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 128u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 64u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 225u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 6u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 88u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 24u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 145u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 59u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 120u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 56u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 209u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 17u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 104u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 40u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 177u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 8u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 136u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 72u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 241u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 4u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 84u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 20u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 21u8,
            bits: 8u8,
            val: 227u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 43u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 116u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 52u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 201u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 13u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 100u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 36u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 169u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 4u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 132u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 68u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 233u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 8u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 92u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 28u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 153u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 83u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 124u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 60u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 217u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 23u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 108u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 44u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 185u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 12u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 140u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 76u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 249u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 3u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 82u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 18u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 21u8,
            bits: 8u8,
            val: 163u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 35u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 114u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 50u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 197u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 11u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 98u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 34u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 165u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 2u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 130u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 66u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 229u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 7u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 90u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 26u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 149u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 67u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 122u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 58u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 213u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 19u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 106u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 42u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 181u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 10u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 138u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 74u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 245u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 5u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 86u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 22u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 64u8,
            bits: 8u8,
            val: 0u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 51u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 118u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 54u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 205u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 15u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 102u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 38u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 173u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 6u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 134u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 70u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 237u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 9u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 94u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 30u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 157u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 99u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 126u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 62u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 221u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 27u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 110u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 46u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 189u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 14u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 142u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 78u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 253u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 96u8,
            bits: 7u8,
            val: 0u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 81u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 17u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 21u8,
            bits: 8u8,
            val: 131u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 31u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 113u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 49u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 195u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 10u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 97u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 33u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 163u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 1u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 129u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 65u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 227u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 6u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 89u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 25u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 147u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 59u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 121u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 57u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 211u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 17u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 105u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 41u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 179u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 9u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 137u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 73u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 243u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 4u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 85u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 21u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 8u8,
            val: 258u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 43u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 117u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 53u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 203u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 13u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 101u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 37u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 171u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 5u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 133u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 69u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 235u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 8u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 93u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 29u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 155u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 83u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 125u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 61u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 219u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 23u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 109u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 45u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 187u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 13u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 141u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 77u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 251u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 3u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 83u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 19u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 21u8,
            bits: 8u8,
            val: 195u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 35u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 115u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 51u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 199u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 11u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 99u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 35u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 167u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 3u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 131u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 67u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 231u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 7u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 91u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 27u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 151u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 67u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 123u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 59u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 215u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 19u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 107u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 43u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 183u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 11u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 139u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 75u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 247u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 5u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 87u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 23u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 64u8,
            bits: 8u8,
            val: 0u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 7u8,
            val: 51u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 119u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 55u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 207u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 7u8,
            val: 15u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 103u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 39u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 175u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 7u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 135u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 71u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 239u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 7u8,
            val: 9u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 95u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 31u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 159u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 7u8,
            val: 99u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 127u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 63u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 223u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 7u8,
            val: 27u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 111u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 47u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 191u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 15u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 143u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 8u8,
            val: 79u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 0u8,
            bits: 9u8,
            val: 255u16,
        },
    ],
);

static distfix: __SlateAlign16<[__SlateRecord_inftrees_h_27; 32]> = __SlateAlign16(
    [
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 5u8,
            val: 1u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 23u8,
            bits: 5u8,
            val: 257u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 5u8,
            val: 17u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 27u8,
            bits: 5u8,
            val: 4097u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 5u8,
            val: 5u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 25u8,
            bits: 5u8,
            val: 1025u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 21u8,
            bits: 5u8,
            val: 65u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 29u8,
            bits: 5u8,
            val: 16385u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 5u8,
            val: 3u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 24u8,
            bits: 5u8,
            val: 513u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 5u8,
            val: 33u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 28u8,
            bits: 5u8,
            val: 8193u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 5u8,
            val: 9u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 26u8,
            bits: 5u8,
            val: 2049u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 22u8,
            bits: 5u8,
            val: 129u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 64u8,
            bits: 5u8,
            val: 0u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 5u8,
            val: 2u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 23u8,
            bits: 5u8,
            val: 385u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 19u8,
            bits: 5u8,
            val: 25u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 27u8,
            bits: 5u8,
            val: 6145u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 17u8,
            bits: 5u8,
            val: 7u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 25u8,
            bits: 5u8,
            val: 1537u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 21u8,
            bits: 5u8,
            val: 97u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 29u8,
            bits: 5u8,
            val: 24577u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 16u8,
            bits: 5u8,
            val: 4u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 24u8,
            bits: 5u8,
            val: 769u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 20u8,
            bits: 5u8,
            val: 49u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 28u8,
            bits: 5u8,
            val: 12289u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 18u8,
            bits: 5u8,
            val: 13u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 26u8,
            bits: 5u8,
            val: 3073u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 22u8,
            bits: 5u8,
            val: 193u16,
        },
        __SlateRecord_inftrees_h_27 {
            op: 64u8,
            bits: 5u8,
            val: 0u16,
        },
    ],
);

/// Update the window with the last wsize (normally 32K) bytes written before
/// returning. This is only called when a window is already in use, or when
/// output has been written during this inflate call, but the end of the deflate
/// stream has not been reached yet. It is also called to window dictionary data
/// when a dictionary is loaded.
///
/// Providing output buffers larger than 32K to inflate() should provide a speed
/// advantage, since only the last 32K of output is copied to the sliding window
/// upon return from inflate(), and since all distances after the first 32K of
/// output will fall in the output data, making match copies simpler and faster.
/// The advantage may be dependent on the size of the processor's data caches.
fn zlib_updatewindow(strm: *mut z_stream_s, out: u32) {
    let mut state: *mut inflate_state = core::ptr::null_mut();
    let mut copy: u32 = 0;
    let mut dist: u32 = 0;
    state = unsafe { (*strm).state as *mut inflate_state };
    // copy state->wsize or less output bytes into the circular window
    copy = (out as u64).wrapping_sub(unsafe { (*strm).avail_out }) as u32;
    if copy >= unsafe { (*state).wsize } {
        unsafe {
            memcpy(
                (*state).window as *mut (),
                (*strm).next_out.wrapping_offset(-((*state).wsize as isize))
                    as *const (),
                (*state).wsize as u64,
            )
        };
        unsafe {
            (*state).write = 0;
            (*state).whave = (*state).wsize;
        }
    } else {
        dist = unsafe { (*state).wsize.wrapping_sub((*state).write) };
        if dist > copy {
            dist = copy;
        }
        unsafe {
            memcpy(
                (*state).window.wrapping_offset((*state).write as isize) as *mut (),
                (*strm).next_out.wrapping_offset(-(copy as isize)) as *const (),
                dist as u64,
            )
        };
        copy = copy.wrapping_sub(dist);
        if copy != 0 {
            unsafe {
                memcpy(
                    (*state).window as *mut (),
                    (*strm).next_out.wrapping_offset(-(copy as isize)) as *const (),
                    copy as u64,
                )
            };
            unsafe {
                (*state).write = copy;
                (*state).whave = (*state).wsize;
            }
        } else {
            unsafe {
                (*state).write = (*state).write.wrapping_add(dist);
            }
            if unsafe { (*state).write == (*state).wsize } {
                unsafe {
                    (*state).write = 0;
                }
            }
            if unsafe { (*state).whave < (*state).wsize } {
                unsafe {
                    (*state).whave = (*state).whave.wrapping_add(dist);
                }
            }
        }
    }
}

/// At the end of a Deflate-compressed PPP packet, we expect to have seen
/// a `stored' block type value but not the (zero) length bytes.
///
/// Returns true if inflate is currently at the end of a block generated by
/// Z_SYNC_FLUSH or Z_FULL_FLUSH. This function is used by one PPP
/// implementation to provide an additional safety check. PPP uses
/// Z_SYNC_FLUSH but removes the length bytes of the resulting empty stored
/// block. When decompressing, PPP checks that at the end of input packet,
/// inflate is waiting for these length bytes.
fn zlib_inflateSyncPacket(strm: *mut z_stream_s) -> i32 {
    let mut state: *mut inflate_state = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(strm)
        || ::slate_support::opaque_is_null(unsafe { (*strm).state }) {
        return Z_STREAM_ERROR!();
    }
    state = unsafe { (*strm).state as *mut inflate_state };
    if (unsafe { (*state).mode }) == STORED && (unsafe { (*state).bits }) == 0 {
        unsafe {
            (*state).mode = TYPE;
        }
        return Z_OK;
    }
    Z_DATA_ERROR!()
}

// Macros for inflate():
// Get a byte of input into the bit accumulator, or return from inflate()
// if there is no input available.
// Assure that there are at least n bits in the bit accumulator.  If there is
// not enough available input to do that, then return from inflate().
// inflate() uses a state machine to process as much input data and generate as
// much output data as possible before returning.  The state machine is
// structured roughly as follows:
//
//  for (;;) switch (state) {
//  ...
//  case STATEn:
//      if (not enough input data or output space to make progress)
//          return;
//      ... make progress ...
//      state = STATEm;
//      break;
//  ...
//  }
//
// so when inflate() is called again, the same case is attempted again, and
// if the appropriate resources are provided, the machine proceeds to the
// next state.  The NEEDBITS() macro is usually the way the state evaluates
// whether it can proceed or should return.  NEEDBITS() does the return if
// the requested bits are not available.  The typical use of the BITS macros
// is:
//
//      NEEDBITS(n);
//      ... do something with BITS(n) ...
//      DROPBITS(n);
//
// where NEEDBITS(n) either returns from inflate() if there isn't enough
// input left to load n bits into the accumulator, or it continues.  BITS(n)
// gives the low n bits in the accumulator.  When done, DROPBITS(n) drops
// the low n bits off the accumulator.  INITBITS() clears the accumulator
// and sets the number of available bits to zero.  BYTEBITS() discards just
// enough bits to put the accumulator on a byte boundary.  After BYTEBITS()
// and a NEEDBITS(8), then BITS(8) would return the next byte in the stream.
//
// NEEDBITS(n) uses PULLBYTE() to get an available byte of input, or to return
// if there is no input available.  The decoding of variable length codes uses
// PULLBYTE() directly in order to pull just enough bytes to decode the next
// code, and no more.
//
// Some states loop until they get enough input, making sure that enough
// state information is maintained to continue the loop where it left off
// if NEEDBITS() returns in the loop.  For example, want, need, and keep
// would all have to actually be part of the saved state in case NEEDBITS()
// returns:
//
//  case STATEw:
//      while (want < need) {
//          NEEDBITS(n);
//          keep[want++] = BITS(n);
//          DROPBITS(n);
//      }
//      state = STATEx;
//  case STATEx:
//
// As shown above, if the next state is also the next case, then the break
// is omitted.
//
// A state may also return if there is not enough output space available to
// complete that state.  Those states are copying stored data, writing a
// literal byte, and copying a matching string.
//
// When returning, a "goto inf_leave" is used to update the total counters,
// update the check value, and determine whether any progress has been made
// during that inflate() call in order to return the proper return code.
// Progress is defined as a change in either strm->avail_in or strm->avail_out.
// When there is a window, goto inf_leave will update the window with the last
// output written.  If a goto inf_leave occurs in the middle of decompression
// and there is no window currently, goto inf_leave will create one and copy
// output to the window for the next call of inflate().
//
// In this implementation, the flush parameter of inflate() only affects the
// return code (per zlib.h).  inflate() always writes as much as possible to
// strm->next_out, given the space available and the provided input--the effect
// documented in zlib.h of Z_SYNC_FLUSH.  Furthermore, inflate() always defers
// the allocation of and copying into a sliding window until necessary, which
// provides the effect documented in zlib.h for Z_FINISH when the entire input
// stream available.  So the only thing the flush parameter actually does is:
// when flush is set to Z_FINISH, inflate() cannot return Z_OK.  Instead it
// will return Z_BUF_ERROR if it has not reached the end of the stream.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.inflate.zlib_inflate")]
extern "C" fn zlib_inflate(mut strm: *mut z_stream_s, flush: i32) -> i32 {
    let mut state: *mut inflate_state = core::ptr::null_mut();
    let mut next: *const u8 = core::ptr::null(); // next input
    let mut put: *mut u8 = core::ptr::null_mut(); // next output
    let mut have: u32 = 0;
    let mut left: u32 = 0; // available input and output
    let mut hold: u64 = 0; // bit buffer
    let mut bits: u32 = 0; // bits in bit buffer
    let mut r#in: u32 = 0;
    let mut out: u32 = 0; // save starting available input and output
    let mut copy: u32 = 0; // number of stored or match bytes to copy
    let mut from: *mut u8 = core::ptr::null_mut(); // where to copy match bytes from
    let mut this: __SlateRecord_inftrees_h_27 = __SlateRecord_inftrees_h_27::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(this) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize) };
    } // current decoding table entry
    let mut last: __SlateRecord_inftrees_h_27 = __SlateRecord_inftrees_h_27::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(last) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize) };
    } // parent table entry
    let mut len: u32 = 0; // length to copy for repeats, bits to drop
    let mut ret: i32 = 0; // return code
    // permutation of code lengths
    // Do not check for strm->next_out == NULL here as ppc zImage
    // inflates to strm->next_out = 0
    if ::slate_support::opaque_is_null(strm)
        || ::slate_support::opaque_is_null(unsafe { (*strm).state })
        || ::slate_support::opaque_is_null(unsafe { (*strm).next_in })
            && (unsafe { (*strm).avail_in }) != 0 {
        return Z_STREAM_ERROR!();
    }
    state = unsafe { (*strm).state as *mut inflate_state };
    if (unsafe { (*state).mode }) == TYPE {
        unsafe {
            (*state).mode = TYPEDO;
        }
    } // skip check
    LOAD!(put, strm, left, next, have, hold, state, bits);
    r#in = have;
    out = left;
    ret = Z_OK;
    '__slate_break_0: {
        loop {
            let mut __t0: i64 = unsafe {
                match (*state).mode {
                    HEAD => 0,
                    DICTID => 1,
                    DICT => 2,
                    TYPE => 3,
                    TYPEDO => 4,
                    STORED => 5,
                    COPY => 6,
                    TABLE => 7,
                    LENLENS => 8,
                    CODELENS => 9,
                    LEN => 10,
                    LENEXT => 11,
                    DIST => 12,
                    DISTEXT => 13,
                    MATCH => 14,
                    LIT => 15,
                    CHECK => 16,
                    DONE => 17,
                    BAD => 18,
                    MEM => 19,
                    _ => 20,
                }
            };
            loop {
                match __t0 {
                    0 => {
                        if (unsafe { (*state).wrap }) == 0 {
                            unsafe {
                                (*state).mode = TYPEDO;
                            }
                        } else {
                            while bits < (16i32 as u32) {
                                if have == 0 {
                                    break '__slate_break_0;
                                }
                                have = have.wrapping_sub(1);
                                let __v1: *const u8 = next;
                                next = __v1.wrapping_offset(1 as isize);
                                hold = hold.wrapping_add((unsafe { *__v1 as u64 }) << bits);
                                bits = bits.wrapping_add(8);
                            }
                            if ((BITS!(8i32, hold) << 8i32) as u64)
                                .wrapping_add(hold >> 8i32) % 31 != 0 {
                                unsafe {
                                    (*strm).msg = c"incorrect header check".as_ptr() as *mut u8;
                                    (*state).mode = BAD;
                                }
                                break;
                            }
                            if BITS!(4i32, hold) != (Z_DEFLATED as u32) {
                                unsafe {
                                    (*strm).msg = c"unknown compression method".as_ptr()
                                        as *mut u8;
                                    (*state).mode = BAD;
                                }
                                break;
                            }
                            DROPBITS!(4i32, hold, bits);
                            len = BITS!(4i32, hold).wrapping_add(8);
                            if len > unsafe { (*state).wbits } {
                                unsafe {
                                    (*strm).msg = c"invalid window size".as_ptr() as *mut u8;
                                    (*state).mode = BAD;
                                }
                                break;
                            }
                            unsafe {
                                (*state).dmax = 1u32 << len;
                            }
                            let __v4: u64 = zlib_adler32(
                                0u64,
                                core::ptr::null::<u8>(),
                                0u32,
                            );
                            unsafe {
                                (*state).check = __v4;
                                (*strm).adler = __v4;
                                (*state).mode = (if hold & 0x200 != 0 {
                                    DICTID as i32
                                } else {
                                    TYPE as i32
                                }) as u32;
                            }
                            INITBITS!(hold, bits);
                        }
                        break;
                    }
                    1 => {
                        while bits < (32i32 as u32) {
                            if have == 0 {
                                break '__slate_break_0;
                            }
                            have = have.wrapping_sub(1);
                            let __v5: *const u8 = next;
                            next = __v5.wrapping_offset(1 as isize);
                            hold = hold.wrapping_add((unsafe { *__v5 as u64 }) << bits);
                            bits = bits.wrapping_add(8);
                        }
                        let __v7: u64 = REVERSE!(hold);
                        unsafe {
                            (*state).check = __v7;
                            (*strm).adler = __v7;
                        }
                        INITBITS!(hold, bits);
                        unsafe {
                            (*state).mode = DICT;
                        }
                        __t0 = 2;
                        continue;
                    }
                    2 => {
                        if (unsafe { (*state).havedict }) == 0 {
                            RESTORE!(strm, put, left, next, have, state, hold, bits);
                            return Z_NEED_DICT;
                        }
                        let __v8: u64 = zlib_adler32(
                            0u64,
                            core::ptr::null::<u8>(),
                            0u32,
                        );
                        unsafe {
                            (*state).check = __v8;
                            (*strm).adler = __v8;
                            (*state).mode = TYPE;
                        }
                        __t0 = 3;
                        continue;
                    }
                    3 => {
                        if flush == Z_BLOCK {
                            break '__slate_break_0;
                        }
                        __t0 = 4;
                        continue;
                    }
                    4 => {
                        INFLATE_TYPEDO_HOOK!();
                        if (unsafe { (*state).last }) != 0 {
                            BYTEBITS!(hold, bits);
                            unsafe {
                                (*state).mode = CHECK;
                            }
                            break;
                        }
                        while bits < (3i32 as u32) {
                            if have == 0 {
                                break '__slate_break_0;
                            }
                            have = have.wrapping_sub(1);
                            let __v9: *const u8 = next;
                            next = __v9.wrapping_offset(1 as isize);
                            hold = hold.wrapping_add((unsafe { *__v9 as u64 }) << bits);
                            bits = bits.wrapping_add(8);
                        }
                        unsafe {
                            (*state).last = BITS!(1i32, hold) as i32;
                        }
                        DROPBITS!(1i32, hold, bits);
                        match BITS!(2i32, hold) {
                            0 => {
                                unsafe {
                                    (*state).mode = STORED;
                                } // stored block
                            }
                            1 => {
                                zlib_fixedtables(state); // fixed block
                                unsafe {
                                    (*state).mode = LEN;
                                } // decode codes
                            }
                            2 => {
                                unsafe {
                                    (*state).mode = TABLE;
                                } // dynamic block
                            }
                            3 => {
                                unsafe {
                                    (*strm).msg = c"invalid block type".as_ptr() as *mut u8;
                                    (*state).mode = BAD;
                                }
                            }
                            _ => {}
                        }
                        DROPBITS!(2i32, hold, bits);
                        break;
                    }
                    5 => {
                        BYTEBITS!(hold, bits); // go to byte boundary
                        while bits < (32i32 as u32) {
                            if have == 0 {
                                break '__slate_break_0;
                            }
                            have = have.wrapping_sub(1);
                            let __v12: *const u8 = next;
                            next = __v12.wrapping_offset(1 as isize);
                            hold = hold.wrapping_add((unsafe { *__v12 as u64 }) << bits);
                            bits = bits.wrapping_add(8);
                        }
                        if hold & 0xffff != hold >> 16i32 ^ 0xffff {
                            unsafe {
                                (*strm).msg = c"invalid stored block lengths".as_ptr()
                                    as *mut u8;
                                (*state).mode = BAD;
                            }
                            break;
                        }
                        unsafe {
                            (*state).length = (hold as u32) & 0xffff;
                        }
                        INITBITS!(hold, bits);
                        unsafe {
                            (*state).mode = COPY;
                        }
                        __t0 = 6;
                        continue;
                    }
                    6 => {
                        copy = unsafe { (*state).length };
                        if copy != 0 {
                            if copy > have {
                                copy = have;
                            }
                            if copy > left {
                                copy = left;
                            }
                            if copy == 0 {
                                break '__slate_break_0;
                            }
                            unsafe {
                                memcpy(put as *mut (), next as *const (), copy as u64)
                            };
                            have = have.wrapping_sub(copy);
                            next = next.wrapping_offset(copy as isize);
                            left = left.wrapping_sub(copy);
                            put = put.wrapping_offset(copy as isize);
                            unsafe {
                                (*state).length = (*state).length.wrapping_sub(copy);
                            }
                        } else {
                            unsafe {
                                (*state).mode = TYPE;
                            }
                        }
                        break;
                    }
                    7 => {
                        while bits < (14i32 as u32) {
                            if have == 0 {
                                break '__slate_break_0;
                            }
                            have = have.wrapping_sub(1);
                            let __v14: *const u8 = next;
                            next = __v14.wrapping_offset(1 as isize);
                            hold = hold.wrapping_add((unsafe { *__v14 as u64 }) << bits);
                            bits = bits.wrapping_add(8);
                        }
                        unsafe {
                            (*state).nlen = BITS!(5i32, hold).wrapping_add(257);
                        }
                        DROPBITS!(5i32, hold, bits);
                        unsafe {
                            (*state).ndist = BITS!(5i32, hold).wrapping_add(1);
                        }
                        DROPBITS!(5i32, hold, bits);
                        unsafe {
                            (*state).ncode = BITS!(4i32, hold).wrapping_add(4);
                        }
                        DROPBITS!(4i32, hold, bits);
                        if (unsafe { (*state).nlen }) > 286
                            || (unsafe { (*state).ndist }) > 30 {
                            unsafe {
                                (*strm).msg = c"too many length or distance symbols"
                                    .as_ptr() as *mut u8;
                                (*state).mode = BAD;
                            }
                            break;
                        }
                        unsafe {
                            (*state).have = 0;
                            (*state).mode = LENLENS;
                        }
                        __t0 = 8;
                        continue;
                    }
                    8 => {
                        while unsafe { (*state).have < (*state).ncode } {
                            while bits < (3i32 as u32) {
                                if have == 0 {
                                    break '__slate_break_0;
                                }
                                have = have.wrapping_sub(1);
                                let __v16: *const u8 = next;
                                next = __v16.wrapping_offset(1 as isize);
                                hold = hold
                                    .wrapping_add((unsafe { *__v16 as u64 }) << bits);
                                bits = bits.wrapping_add(8);
                            }
                            let __v18: *mut inflate_state = state;
                            let __v19: u32 = unsafe { (*__v18).have };
                            unsafe {
                                (*__v18).have = __v19.wrapping_add(1);
                                *(*state).lens
                                    .as_mut_ptr()
                                    .wrapping_offset(order.0[__v19 as usize] as isize) = BITS!(
                                    3i32,
                                    hold
                                ) as u16;
                            }
                            DROPBITS!(3i32, hold, bits);
                        }
                        while (unsafe { (*state).have }) < 19 {
                            let __v21: *mut inflate_state = state;
                            let __v22: u32 = unsafe { (*__v21).have };
                            unsafe {
                                (*__v21).have = __v22.wrapping_add(1);
                                *(*state).lens
                                    .as_mut_ptr()
                                    .wrapping_offset(order.0[__v22 as usize] as isize) = 0;
                            }
                        }
                        unsafe {
                            (*state).next = (*state).codes.as_mut_ptr();
                            (*state).lencode = (*state).next
                                as *const __SlateRecord_inftrees_h_27;
                            (*state).lenbits = 7;
                        }
                        ret = unsafe {
                            zlib_inflate_table(
                                CODES,
                                (*state).lens.as_mut_ptr(),
                                19u32,
                                core::ptr::addr_of_mut!((*state).next),
                                core::ptr::addr_of_mut!((*state).lenbits),
                                (*state).work.as_mut_ptr(),
                            )
                        };
                        if ret != 0 {
                            unsafe {
                                (*strm).msg = c"invalid code lengths set".as_ptr()
                                    as *mut u8;
                                (*state).mode = BAD;
                            }
                            break;
                        }
                        unsafe {
                            (*state).have = 0;
                            (*state).mode = CODELENS;
                        }
                        __t0 = 9;
                        continue;
                    }
                    9 => {
                        while unsafe {
                            (*state).have < (*state).nlen.wrapping_add((*state).ndist)
                        } {
                            loop {
                                this = unsafe {
                                    *(*state).lencode
                                        .wrapping_offset(BITS!((*state).lenbits, hold) as isize)
                                };
                                if (this.bits as u32) <= bits {
                                    break;
                                }
                                if have == 0 {
                                    break '__slate_break_0;
                                }
                                have = have.wrapping_sub(1);
                                let __v25: *const u8 = next;
                                next = __v25.wrapping_offset(1 as isize);
                                hold = hold
                                    .wrapping_add((unsafe { *__v25 as u64 }) << bits);
                                bits = bits.wrapping_add(8);
                            }
                            if (this.val as i32) < 16 {
                                while bits < (this.bits as u32) {
                                    if have == 0 {
                                        break '__slate_break_0;
                                    }
                                    have = have.wrapping_sub(1);
                                    let __v26: *const u8 = next;
                                    next = __v26.wrapping_offset(1 as isize);
                                    hold = hold
                                        .wrapping_add((unsafe { *__v26 as u64 }) << bits);
                                    bits = bits.wrapping_add(8);
                                }
                                DROPBITS__2!(this.bits, hold, bits);
                                let __v28: *mut inflate_state = state;
                                let __v29: u32 = unsafe { (*__v28).have };
                                unsafe {
                                    (*__v28).have = __v29.wrapping_add(1);
                                    *(*state).lens
                                        .as_mut_ptr()
                                        .wrapping_offset(__v29 as isize) = this.val;
                                }
                            } else {
                                if (this.val as i32) == 16 {
                                    while bits < ((this.bits as i32).wrapping_add(2) as u32) {
                                        if have == 0 {
                                            break '__slate_break_0;
                                        }
                                        have = have.wrapping_sub(1);
                                        let __v30: *const u8 = next;
                                        next = __v30.wrapping_offset(1 as isize);
                                        hold = hold
                                            .wrapping_add((unsafe { *__v30 as u64 }) << bits);
                                        bits = bits.wrapping_add(8);
                                    }
                                    DROPBITS__2!(this.bits, hold, bits);
                                    if (unsafe { (*state).have }) == 0 {
                                        unsafe {
                                            (*strm).msg = c"invalid bit length repeat".as_ptr()
                                                as *mut u8;
                                            (*state).mode = BAD;
                                        }
                                        break;
                                    }
                                    len = unsafe {
                                        *(*state).lens
                                            .as_mut_ptr()
                                            .wrapping_offset((*state).have.wrapping_sub(1) as isize)
                                            as u32
                                    };
                                    copy = 3u32.wrapping_add(BITS!(2i32, hold));
                                    DROPBITS!(2i32, hold, bits);
                                } else {
                                    if (this.val as i32) == 17 {
                                        while bits < ((this.bits as i32).wrapping_add(3) as u32) {
                                            if have == 0 {
                                                break '__slate_break_0;
                                            }
                                            have = have.wrapping_sub(1);
                                            let __v33: *const u8 = next;
                                            next = __v33.wrapping_offset(1 as isize);
                                            hold = hold
                                                .wrapping_add((unsafe { *__v33 as u64 }) << bits);
                                            bits = bits.wrapping_add(8);
                                        }
                                        DROPBITS__2!(this.bits, hold, bits);
                                        len = 0;
                                        copy = 3u32.wrapping_add(BITS!(3i32, hold));
                                        DROPBITS!(3i32, hold, bits);
                                    } else {
                                        while bits < ((this.bits as i32).wrapping_add(7) as u32) {
                                            if have == 0 {
                                                break '__slate_break_0;
                                            }
                                            have = have.wrapping_sub(1);
                                            let __v35: *const u8 = next;
                                            next = __v35.wrapping_offset(1 as isize);
                                            hold = hold
                                                .wrapping_add((unsafe { *__v35 as u64 }) << bits);
                                            bits = bits.wrapping_add(8);
                                        }
                                        DROPBITS__2!(this.bits, hold, bits);
                                        len = 0;
                                        copy = 11u32.wrapping_add(BITS!(7i32, hold));
                                        DROPBITS!(7i32, hold, bits);
                                    }
                                }
                                if unsafe {
                                    (*state).have.wrapping_add(copy)
                                        > (*state).nlen.wrapping_add((*state).ndist)
                                } {
                                    unsafe {
                                        (*strm).msg = c"invalid bit length repeat".as_ptr()
                                            as *mut u8;
                                        (*state).mode = BAD;
                                    }
                                    break;
                                }
                                loop {
                                    let __v39: u32 = copy;
                                    copy = __v39.wrapping_sub(1);
                                    if __v39 == 0 {
                                        break;
                                    }
                                    let __v37: *mut inflate_state = state;
                                    let __v38: u32 = unsafe { (*__v37).have };
                                    unsafe {
                                        (*__v37).have = __v38.wrapping_add(1);
                                        *(*state).lens
                                            .as_mut_ptr()
                                            .wrapping_offset(__v38 as isize) = len as u16;
                                    }
                                }
                            }
                        }
                        // handle error breaks in while
                        if (unsafe { (*state).mode }) == BAD {
                            break;
                        }
                        // build code tables
                        unsafe {
                            (*state).next = (*state).codes.as_mut_ptr();
                            (*state).lencode = (*state).next
                                as *const __SlateRecord_inftrees_h_27;
                            (*state).lenbits = 9;
                        }
                        ret = unsafe {
                            zlib_inflate_table(
                                LENS,
                                (*state).lens.as_mut_ptr(),
                                (*state).nlen,
                                core::ptr::addr_of_mut!((*state).next),
                                core::ptr::addr_of_mut!((*state).lenbits),
                                (*state).work.as_mut_ptr(),
                            )
                        };
                        if ret != 0 {
                            unsafe {
                                (*strm).msg = c"invalid literal/lengths set".as_ptr()
                                    as *mut u8;
                                (*state).mode = BAD;
                            }
                            break;
                        }
                        unsafe {
                            (*state).distcode = (*state).next
                                as *const __SlateRecord_inftrees_h_27;
                            (*state).distbits = 6;
                        }
                        ret = unsafe {
                            zlib_inflate_table(
                                DISTS,
                                (*state).lens
                                    .as_mut_ptr()
                                    .wrapping_offset((*state).nlen as isize),
                                (*state).ndist,
                                core::ptr::addr_of_mut!((*state).next),
                                core::ptr::addr_of_mut!((*state).distbits),
                                (*state).work.as_mut_ptr(),
                            )
                        };
                        if ret != 0 {
                            unsafe {
                                (*strm).msg = c"invalid distances set".as_ptr() as *mut u8;
                                (*state).mode = BAD;
                            }
                            break;
                        }
                        unsafe {
                            (*state).mode = LEN;
                        }
                        __t0 = 10;
                        continue;
                    }
                    10 => {
                        if have >= 6 && left >= 258 {
                            RESTORE!(strm, put, left, next, have, state, hold, bits);
                            unsafe { inflate_fast(strm, out) };
                            LOAD!(put, strm, left, next, have, hold, state, bits);
                            break;
                        }
                        loop {
                            this = unsafe {
                                *(*state).lencode
                                    .wrapping_offset(BITS!((*state).lenbits, hold) as isize)
                            };
                            if (this.bits as u32) <= bits {
                                break;
                            }
                            if have == 0 {
                                break '__slate_break_0;
                            }
                            have = have.wrapping_sub(1);
                            let __v42: *const u8 = next;
                            next = __v42.wrapping_offset(1 as isize);
                            hold = hold.wrapping_add((unsafe { *__v42 as u64 }) << bits);
                            bits = bits.wrapping_add(8);
                        }
                        if this.op != 0 && (this.op as i32) & 0xf0 == 0 {
                            last = this;
                            loop {
                                this = unsafe {
                                    *(*state).lencode
                                        .wrapping_offset(
                                            (last.val as u32)
                                                .wrapping_add(
                                                    BITS!((last.bits as i32).wrapping_add(last.op as i32), hold)
                                                        >> (last.bits as i32),
                                                ) as isize,
                                        )
                                };
                                if ((last.bits as i32).wrapping_add(this.bits as i32)
                                    as u32) <= bits {
                                    break;
                                }
                                if have == 0 {
                                    break '__slate_break_0;
                                }
                                have = have.wrapping_sub(1);
                                let __v44: *const u8 = next;
                                next = __v44.wrapping_offset(1 as isize);
                                hold = hold
                                    .wrapping_add((unsafe { *__v44 as u64 }) << bits);
                                bits = bits.wrapping_add(8);
                            }
                            DROPBITS__2!(last.bits, hold, bits);
                        }
                        DROPBITS__2!(this.bits, hold, bits);
                        unsafe {
                            (*state).length = this.val as u32;
                        }
                        if (this.op as i32) == 0 {
                            unsafe {
                                (*state).mode = LIT;
                            }
                            break;
                        }
                        if (this.op as i32) & 32 != 0 {
                            unsafe {
                                (*state).mode = TYPE;
                            }
                            break;
                        }
                        if (this.op as i32) & 64 != 0 {
                            unsafe {
                                (*strm).msg = c"invalid literal/length code".as_ptr()
                                    as *mut u8;
                                (*state).mode = BAD;
                            }
                            break;
                        }
                        unsafe {
                            (*state).extra = (this.op as u32) & 15;
                            (*state).mode = LENEXT;
                        }
                        __t0 = 11;
                        continue;
                    }
                    11 => {
                        if (unsafe { (*state).extra }) != 0 {
                            while bits < unsafe { (*state).extra } {
                                if have == 0 {
                                    break '__slate_break_0;
                                }
                                have = have.wrapping_sub(1);
                                let __v45: *const u8 = next;
                                next = __v45.wrapping_offset(1 as isize);
                                hold = hold
                                    .wrapping_add((unsafe { *__v45 as u64 }) << bits);
                                bits = bits.wrapping_add(8);
                            }
                            unsafe {
                                (*state).length = (*state).length
                                    .wrapping_add(BITS!((*state).extra, hold));
                                DROPBITS!((*state).extra, hold, bits);
                            }
                        }
                        unsafe {
                            (*state).mode = DIST;
                        }
                        __t0 = 12;
                        continue;
                    }
                    12 => {
                        loop {
                            this = unsafe {
                                *(*state).distcode
                                    .wrapping_offset(BITS!((*state).distbits, hold) as isize)
                            };
                            if (this.bits as u32) <= bits {
                                break;
                            }
                            if have == 0 {
                                break '__slate_break_0;
                            }
                            have = have.wrapping_sub(1);
                            let __v48: *const u8 = next;
                            next = __v48.wrapping_offset(1 as isize);
                            hold = hold.wrapping_add((unsafe { *__v48 as u64 }) << bits);
                            bits = bits.wrapping_add(8);
                        }
                        if (this.op as i32) & 0xf0 == 0 {
                            last = this;
                            loop {
                                this = unsafe {
                                    *(*state).distcode
                                        .wrapping_offset(
                                            (last.val as u32)
                                                .wrapping_add(
                                                    BITS!((last.bits as i32).wrapping_add(last.op as i32), hold)
                                                        >> (last.bits as i32),
                                                ) as isize,
                                        )
                                };
                                if ((last.bits as i32).wrapping_add(this.bits as i32)
                                    as u32) <= bits {
                                    break;
                                }
                                if have == 0 {
                                    break '__slate_break_0;
                                }
                                have = have.wrapping_sub(1);
                                let __v50: *const u8 = next;
                                next = __v50.wrapping_offset(1 as isize);
                                hold = hold
                                    .wrapping_add((unsafe { *__v50 as u64 }) << bits);
                                bits = bits.wrapping_add(8);
                            }
                            DROPBITS__2!(last.bits, hold, bits);
                        }
                        DROPBITS__2!(this.bits, hold, bits);
                        if (this.op as i32) & 64 != 0 {
                            unsafe {
                                (*strm).msg = c"invalid distance code".as_ptr() as *mut u8;
                                (*state).mode = BAD;
                            }
                            break;
                        }
                        unsafe {
                            (*state).offset = this.val as u32;
                            (*state).extra = (this.op as u32) & 15;
                            (*state).mode = DISTEXT;
                        }
                        __t0 = 13;
                        continue;
                    }
                    13 => {
                        if (unsafe { (*state).extra }) != 0 {
                            while bits < unsafe { (*state).extra } {
                                if have == 0 {
                                    break '__slate_break_0;
                                }
                                have = have.wrapping_sub(1);
                                let __v51: *const u8 = next;
                                next = __v51.wrapping_offset(1 as isize);
                                hold = hold
                                    .wrapping_add((unsafe { *__v51 as u64 }) << bits);
                                bits = bits.wrapping_add(8);
                            }
                            unsafe {
                                (*state).offset = (*state).offset
                                    .wrapping_add(BITS!((*state).extra, hold));
                                DROPBITS!((*state).extra, hold, bits);
                            }
                        }
                        if unsafe {
                            (*state).offset
                                > (*state).whave.wrapping_add(out).wrapping_sub(left)
                        } {
                            unsafe {
                                (*strm).msg = c"invalid distance too far back".as_ptr()
                                    as *mut u8;
                                (*state).mode = BAD;
                            }
                            break;
                        }
                        unsafe {
                            (*state).mode = MATCH;
                        }
                        __t0 = 14;
                        continue;
                    }
                    14 => {
                        if left == 0 {
                            break '__slate_break_0;
                        }
                        copy = out.wrapping_sub(left);
                        if (unsafe { (*state).offset }) > copy {
                            // copy from window
                            copy = unsafe { (*state).offset.wrapping_sub(copy) };
                            if copy > unsafe { (*state).write } {
                                copy = copy.wrapping_sub(unsafe { (*state).write });
                                from = unsafe {
                                    (*state).window
                                        .wrapping_offset((*state).wsize.wrapping_sub(copy) as isize)
                                };
                            } else {
                                from = unsafe {
                                    (*state).window
                                        .wrapping_offset((*state).write.wrapping_sub(copy) as isize)
                                };
                            }
                            if copy > unsafe { (*state).length } {
                                copy = unsafe { (*state).length };
                            }
                        } else {
                            // copy from output
                            from = put
                                .wrapping_offset(-unsafe { (*state).offset as isize });
                            copy = unsafe { (*state).length };
                        }
                        if copy > left {
                            copy = left;
                        }
                        left = left.wrapping_sub(copy);
                        unsafe {
                            (*state).length = (*state).length.wrapping_sub(copy);
                        }
                        loop {
                            let __v53: *mut u8 = from;
                            from = __v53.wrapping_offset(1 as isize);
                            let __v54: *mut u8 = put;
                            put = __v54.wrapping_offset(1 as isize);
                            unsafe {
                                *__v54 = *__v53;
                            }
                            let __v56: u32 = copy.wrapping_sub(1);
                            copy = __v56;
                            if __v56 == 0 {
                                break;
                            }
                        }
                        if (unsafe { (*state).length }) == 0 {
                            unsafe {
                                (*state).mode = LEN;
                            }
                        }
                        break;
                    }
                    15 => {
                        if left == 0 {
                            break '__slate_break_0;
                        }
                        let __v57: *mut u8 = put;
                        put = __v57.wrapping_offset(1 as isize);
                        unsafe {
                            *__v57 = (*state).length as u8;
                        }
                        left = left.wrapping_sub(1);
                        unsafe {
                            (*state).mode = LEN;
                        }
                        break;
                    }
                    16 => {
                        if (unsafe { (*state).wrap }) != 0 {
                            while bits < (32i32 as u32) {
                                if have == 0 {
                                    break '__slate_break_0;
                                }
                                have = have.wrapping_sub(1);
                                let __v58: *const u8 = next;
                                next = __v58.wrapping_offset(1 as isize);
                                hold = hold
                                    .wrapping_add((unsafe { *__v58 as u64 }) << bits);
                                bits = bits.wrapping_add(8);
                            }
                            out = out.wrapping_sub(left);
                            unsafe {
                                (*strm).total_out = (*strm).total_out
                                    .wrapping_add(out as u64);
                                (*state).total = (*state).total.wrapping_add(out as u64);
                            }
                            if INFLATE_NEED_CHECKSUM!() != 0 && out != 0 {
                                let __v60: u64 = unsafe {
                                    UPDATE!(
                                        (*state).check,
                                        put.wrapping_offset(-(out as isize)),
                                        out
                                    )
                                };
                                unsafe {
                                    (*state).check = __v60;
                                    (*strm).adler = __v60;
                                }
                            }
                            out = left;
                            if REVERSE!(hold) != unsafe { (*state).check } {
                                unsafe {
                                    (*strm).msg = c"incorrect data check".as_ptr() as *mut u8;
                                    (*state).mode = BAD;
                                }
                                break;
                            }
                            INITBITS!(hold, bits);
                        }
                        unsafe {
                            (*state).mode = DONE;
                        }
                        __t0 = 17;
                        continue;
                    }
                    17 => {
                        ret = Z_STREAM_END;
                        break '__slate_break_0;
                    }
                    18 => {
                        ret = Z_DATA_ERROR!();
                        break '__slate_break_0;
                    }
                    19 => {
                        return Z_MEM_ERROR!();
                    }
                    20 => {
                        return Z_STREAM_ERROR!();
                    }
                    _ => {
                        break;
                    }
                }
            }
        }
        // Return from inflate(), updating the total counts and the check value.
        // If there was no progress during the inflate() call, return a buffer
        // error.  Call zlib_updatewindow() to create and/or update the window state.
    }
    RESTORE!(strm, put, left, next, have, state, hold, bits);
    if INFLATE_NEED_UPDATEWINDOW!() != 0
        && ((unsafe { (*state).wsize }) != 0
            || (unsafe { (*state).mode }) < CHECK
                && (out as u64) != unsafe { (*strm).avail_out }) {
        zlib_updatewindow(strm, out);
    }
    r#in = (r#in as u64).wrapping_sub(unsafe { (*strm).avail_in }) as u32;
    out = (out as u64).wrapping_sub(unsafe { (*strm).avail_out }) as u32;
    unsafe {
        (*strm).total_in = (*strm).total_in.wrapping_add(r#in as u64);
        (*strm).total_out = (*strm).total_out.wrapping_add(out as u64);
        (*state).total = (*state).total.wrapping_add(out as u64);
    }
    if INFLATE_NEED_CHECKSUM!() != 0 && (unsafe { (*state).wrap }) != 0 && out != 0 {
        let __v62: u64 = unsafe {
            UPDATE!(
                (*state).check,
                (*strm).next_out.wrapping_offset(-(out as isize)),
                out
            )
        };
        unsafe {
            (*state).check = __v62;
            (*strm).adler = __v62;
        }
    }
    unsafe {
        (*strm).data_type = (*state).bits
            .wrapping_add((if (*state).last != 0 { 64i32 } else { 0i32 }) as u32)
            .wrapping_add((if (*state).mode == TYPE { 128i32 } else { 0i32 }) as u32)
            as i32;
    }
    if flush == Z_PACKET_FLUSH && ret == Z_OK && (unsafe { (*strm).avail_out }) != 0
        && (unsafe { (*strm).avail_in }) == 0 {
        return zlib_inflateSyncPacket(strm);
    }
    if (r#in == 0 && out == 0 || flush == Z_FINISH) && ret == Z_OK {
        ret = Z_BUF_ERROR!();
    }
    ret
}

static order: __SlateAlign16<[u16; 19]> = __SlateAlign16(
    [
        16u16, 17u16, 18u16, 0u16, 8u16, 7u16, 9u16, 6u16, 10u16, 5u16, 11u16, 4u16,
        12u16, 3u16, 13u16, 2u16, 14u16, 1u16, 15u16,
    ],
);

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.inflate.zlib_inflateEnd")]
extern "C" fn zlib_inflateEnd(strm: *mut z_stream_s) -> i32 {
    if ::slate_support::opaque_is_null(strm)
        || ::slate_support::opaque_is_null(unsafe { (*strm).state }) {
        return Z_STREAM_ERROR!();
    }
    Z_OK
}

/// This subroutine adds the data at next_in/avail_in to the output history
/// without performing any output.  The output buffer must be "caught up";
/// i.e. no pending output but this should always be the case. The state must
/// be waiting on the start of a block (i.e. mode == TYPE or HEAD).  On exit,
/// the output will also be caught up, and the checksum will have been updated
/// if need be.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.inflate.zlib_inflateIncomp")]
extern "C" fn zlib_inflateIncomp(z: *mut z_stream_s) -> i32 {
    let state: *mut inflate_state = unsafe { (*z).state as *mut inflate_state };
    let saved_no: *mut u8 = unsafe { (*z).next_out };
    let saved_ao: u32 = unsafe { (*z).avail_out as u32 };
    if (unsafe { (*state).mode }) != TYPE && (unsafe { (*state).mode }) != HEAD {
        return Z_DATA_ERROR!();
    }
    // Setup some variables to allow misuse of updateWindow
    unsafe {
        (*z).avail_out = 0;
        (*z).next_out = ((*z).next_in as *mut u8)
            .wrapping_offset((*z).avail_in as isize);
    }
    zlib_updatewindow(z, unsafe { (*z).avail_in as u32 });
    // Restore saved variables
    unsafe {
        (*z).avail_out = saved_ao as u64;
        (*z).next_out = saved_no;
    }
    let __v0: u64 = unsafe { UPDATE__2!((*state).check, (*z).next_in, (*z).avail_in) };
    unsafe {
        (*state).check = __v0;
        (*z).adler = __v0;
        (*z).total_out = (*z).total_out.wrapping_add((*z).avail_in);
        (*z).total_in = (*z).total_in.wrapping_add((*z).avail_in);
        (*z).next_in = (*z).next_in.wrapping_offset((*z).avail_in as isize);
        (*state).total = (*state).total.wrapping_add((*z).avail_in);
        (*z).avail_in = 0;
    }
    Z_OK
}
