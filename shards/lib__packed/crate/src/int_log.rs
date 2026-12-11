
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
//! SPDX-License-Identifier: LGPL-2.1-or-later
//!
//! Provides fixed-point logarithm operations.
//!
//! Copyright (C) 2006 Christoph Pfister (christophpfister@gmail.com)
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
//! Begin/end of an instrumentation safe region
//! __ADDRESSABLE() is used to ensure the key symbol doesn't get stripped from
//! the symbol table so that objtool can reference it when it generates the
//! .static_call_sites section.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! LLVM integrated assembler cam merge adjacent string literals (like
//! C and GNU-as) passed to '.ascii', but not to '.asciz' and chokes on:
//!
//!   .asciz "MODULE_" "kvm" ;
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
//! This counts to 15. Any more, it will return 16th argument.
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
// Format: __UNIQUE_ID_<name>_<__COUNTER__>
// &a[0] degrades to a pointer: a different type from an array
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
// Concatenate two parameters, but allow them to be expanded beforehand.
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
/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__4 {
    () => {
        ((core::mem::size_of::<[u16; 256]>() as u64)
                / (core::mem::size_of::<u16>() as u64))
            .wrapping_add(__must_be_array__2!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__5 {
    () => {
        ((core::mem::size_of::<[u16; 256]>() as u64)
                / (core::mem::size_of::<u16>() as u64))
            .wrapping_add(__must_be_array__3!() as u64)
    };
}

macro_rules! BUGFLAG_TAINT {
    ($taint:expr) => {
        ($taint) << 8i32
    };
}

macro_rules! __must_be_array__2 {
    () => {
        core::mem::size_of::<__SlateRecord_int_log_c_85>() as i32
    };
}

macro_rules! __must_be_array__3 {
    () => {
        core::mem::size_of::<__SlateRecord_int_log_c_103>() as i32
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
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_int_log_c_85 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_int_log_c_103 {}

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

// __ffs - find first set bit in word
// @word: The word to search
//
// Undefined if no bit exists, so code should check against 0 first.
#[inline(always)]
fn fls(x: u32) -> i32 {
    let mut r: i32 = 0;
    if unsafe { __slate_intrinsic_1c5364fcd9da51fe(x) } {
        return if x != 0 { 32i32.wrapping_sub(x.leading_zeros() as i32) } else { 0 };
    }
    // AMD64 says BSRL won't clobber the dest reg if x==0; Intel64 says the
    // dest reg is undefined if x==0, but their CPU architect says its
    // value is written to set it to the same as before, except that the
    // top 32 bits will be cleared.
    //
    // We cannot do this on 32 bits because at the very least some
    // 486 CPUs did not behave this way.
    unsafe {
        core::arch::asm!(
            "bsrl {1:e},{0:e}",
            inlateout(reg) -1i32 => r,
            in(reg) x,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    r.wrapping_add(1)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.int_log.intlog2")]
extern "C" fn intlog2(value: u32) -> u32 {
    // returns: log2(value) * 2^24
    // wrong result if value = 0 (log2(0) is undefined)
    let mut msb: u32 = 0;
    let mut logentry: u32 = 0;
    let mut significand: u32 = 0;
    let mut interpolation: u32 = 0;
    if unlikely!(value == 0) != 0 {
        let __ret_warn_on: i32 = true as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
            unsafe {
                core::arch::asm!(
                    "5: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 5b - ., 3; .popsection\n# {0}",
                    const 5i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_intlog2_0,
                    sym __slate_asm_string_intlog2_1,
                    const 63i32,
                    const 2305i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "6: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 6b - ., 4; .popsection\n# {0}",
                    const 6i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
        return 0;
    }
    // first detect the msb (count begins at 0)
    msb = fls(value).wrapping_sub(1) as u32;
    // now we use a logtable after the following method:
    //
    // log2(2^x * y) * 2^24 = x * 2^24 + log2(y) * 2^24
    // where x = msb and therefore 1 <= y < 2
    // first y is determined by shifting the value left
    // so that msb is bit 31
    // 	0x00231f56 -> 0x8C7D5800
    // the result is y * 2^31 -> "significand"
    // then the highest 9 bits are used for a table lookup
    // the highest bit is discarded because it's always set
    // the highest nine bits in our example are 100011000
    // so we would use the entry 0x18
    significand = value << 31u32.wrapping_sub(msb);
    logentry = (((significand >> 23i32) as u64) % ARRAY_SIZE__4!()) as u32;
    // last step we do is interpolation because of the
    // limitations of the log table the error is that part of
    // the significand which isn't used for lookup then we
    // compute the ratio between the error and the next table entry
    // and interpolate it between the log table entry used and the
    // next one the biggest error possible is 0x7fffff
    // (in our example it's 0x7D5800)
    // needed value for next table entry is 0x800000
    // so the interpolation is
    // (error / 0x800000) * (logtable_next - logtable_current)
    // in the implementation the division is moved to the end for
    // better accuracy there is also an overflow correction if
    // logtable_next is 256
    interpolation = (significand & 0x7fffff)
        .wrapping_mul(
            ((logtable.0[((logentry.wrapping_add(1) as u64) % ARRAY_SIZE__5!()) as usize]
                    as i32)
                .wrapping_sub(logtable.0[logentry as usize] as i32) & 0xffff) as u32,
        ) >> 15i32;
    // now we return the result
    (msb << 24i32)
        .wrapping_add(((logtable.0[logentry as usize] as i32) << 8i32) as u32)
        .wrapping_add(interpolation)
}

static logtable: __SlateAlign16<[u16; 256]> = __SlateAlign16(
    [
        0x0000u16, 0x0171u16, 0x02e0u16, 0x044eu16, 0x05bau16, 0x0725u16, 0x088eu16,
        0x09f7u16, 0x0b5du16, 0x0cc3u16, 0x0e27u16, 0x0f8au16, 0x10ebu16, 0x124bu16,
        0x13aau16, 0x1508u16, 0x1664u16, 0x17bfu16, 0x1919u16, 0x1a71u16, 0x1bc8u16,
        0x1d1eu16, 0x1e73u16, 0x1fc6u16, 0x2119u16, 0x226au16, 0x23bau16, 0x2508u16,
        0x2656u16, 0x27a2u16, 0x28edu16, 0x2a37u16, 0x2b80u16, 0x2cc8u16, 0x2e0fu16,
        0x2f54u16, 0x3098u16, 0x31dcu16, 0x331eu16, 0x345fu16, 0x359fu16, 0x36deu16,
        0x381bu16, 0x3958u16, 0x3a94u16, 0x3bceu16, 0x3d08u16, 0x3e41u16, 0x3f78u16,
        0x40afu16, 0x41e4u16, 0x4319u16, 0x444cu16, 0x457fu16, 0x46b0u16, 0x47e1u16,
        0x4910u16, 0x4a3fu16, 0x4b6cu16, 0x4c99u16, 0x4dc5u16, 0x4eefu16, 0x5019u16,
        0x5142u16, 0x526au16, 0x5391u16, 0x54b7u16, 0x55dcu16, 0x5700u16, 0x5824u16,
        0x5946u16, 0x5a68u16, 0x5b89u16, 0x5ca8u16, 0x5dc7u16, 0x5ee5u16, 0x6003u16,
        0x611fu16, 0x623au16, 0x6355u16, 0x646fu16, 0x6588u16, 0x66a0u16, 0x67b7u16,
        0x68ceu16, 0x69e4u16, 0x6af8u16, 0x6c0cu16, 0x6d20u16, 0x6e32u16, 0x6f44u16,
        0x7055u16, 0x7165u16, 0x7274u16, 0x7383u16, 0x7490u16, 0x759du16, 0x76aau16,
        0x77b5u16, 0x78c0u16, 0x79cau16, 0x7ad3u16, 0x7bdbu16, 0x7ce3u16, 0x7deau16,
        0x7ef0u16, 0x7ff6u16, 33019u16, 33279u16, 33538u16, 33797u16, 34055u16, 34312u16,
        34569u16, 34825u16, 35080u16, 35334u16, 35588u16, 35841u16, 36094u16, 36346u16,
        36597u16, 36847u16, 37097u16, 37346u16, 37595u16, 37842u16, 38090u16, 38336u16,
        38582u16, 38827u16, 39072u16, 39316u16, 39559u16, 39802u16, 40044u16, 40286u16,
        40527u16, 40767u16, 41006u16, 41246u16, 41484u16, 41722u16, 41959u16, 42196u16,
        42432u16, 42667u16, 42902u16, 43137u16, 43370u16, 43603u16, 43836u16, 44068u16,
        44300u16, 44530u16, 44761u16, 44990u16, 45220u16, 45448u16, 45676u16, 45904u16,
        46131u16, 46357u16, 46583u16, 46809u16, 47034u16, 47258u16, 47482u16, 47705u16,
        47928u16, 48150u16, 48372u16, 48593u16, 48813u16, 49034u16, 49253u16, 49472u16,
        49691u16, 49909u16, 50127u16, 50344u16, 50560u16, 50776u16, 50992u16, 51207u16,
        51422u16, 51636u16, 51850u16, 52063u16, 52276u16, 52488u16, 52700u16, 52911u16,
        53122u16, 53332u16, 53542u16, 53751u16, 53960u16, 54169u16, 54377u16, 54584u16,
        54791u16, 54998u16, 55204u16, 55410u16, 55615u16, 55820u16, 56025u16, 56229u16,
        56432u16, 56635u16, 56838u16, 57040u16, 57242u16, 57443u16, 57644u16, 57845u16,
        58045u16, 58245u16, 58444u16, 58643u16, 58841u16, 59039u16, 59237u16, 59434u16,
        59631u16, 59827u16, 60023u16, 60219u16, 60414u16, 60609u16, 60803u16, 60997u16,
        61190u16, 61384u16, 61576u16, 61769u16, 61961u16, 62152u16, 62343u16, 62534u16,
        62725u16, 62915u16, 63104u16, 63294u16, 63483u16, 63671u16, 63859u16, 64047u16,
        64234u16, 64421u16, 64608u16, 64794u16, 64980u16, 65166u16, 65351u16,
    ],
);

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_intlog2: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_intlog10: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous",
    sym intlog2,
    sym intlog10,
    options(att_syntax),
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_intlog2_7: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32) -> u32>, *mut ()>(
        Some(intlog2),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.int_log.intlog10")]
extern "C" fn intlog10(value: u32) -> u32 {
    // returns: log10(value) * 2^24
    // wrong result if value = 0 (log10(0) is undefined)
    let mut log: u64 = 0;
    if unlikely!(value == 0) != 0 {
        let __ret_warn_on: i32 = true as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
            unsafe {
                core::arch::asm!(
                    "8: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 8b - ., 3; .popsection\n# {0}",
                    const 8i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_intlog10_0,
                    sym __slate_asm_string_intlog10_1,
                    const 120i32,
                    const 2305i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "9: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 9b - ., 4; .popsection\n# {0}",
                    const 9i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
        return 0;
    }
    log = intlog2(value) as u64;
    // we use the following method:
    // log10(x) = log2(x) * log10(2)
    (log.wrapping_mul(646456993) >> 31i32) as u32
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_intlog10_10: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32) -> u32>, *mut ()>(
        Some(intlog10),
    )
};

static __slate_asm_string_intlog10_0: [u8; 1] = *b"\0";

static __slate_asm_string_intlog10_1: [u8; 48] = *b"/home/takashi/c-corpus/linux/lib/math/int_log.c\0";

static __slate_asm_string_intlog2_0: [u8; 1] = *b"\0";

static __slate_asm_string_intlog2_1: [u8; 48] = *b"/home/takashi/c-corpus/linux/lib/math/int_log.c\0";
