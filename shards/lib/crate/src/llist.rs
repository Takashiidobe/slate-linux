
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
//! SPDX-License-Identifier: GPL-2.0-only
//!
//! Lock-less NULL terminated single linked list
//!
//! The basic atomic operation of this list is cmpxchg on long.  On
//! architectures that don't have NMI-safe cmpxchg implementation, the
//! list can NOT be used in NMI handlers.  So code that uses the list in
//! an NMI handler should depend on CONFIG_ARCH_HAVE_NMI_SAFE_CMPXCHG.
//!
//! Copyright 2010,2011 Intel Corp.
//!   Author: Huang Ying <ying.huang@intel.com>
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
//! LLVM integrated assembler cam merge adjacent string literals (like
//! C and GNU-as) passed to '.ascii', but not to '.asciz' and chokes on:
//!
//!   .asciz "MODULE_" "kvm" ;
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
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! strlen("ratelimit") + 1
//! label
//! Atomic operations are already serializing on x86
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
// IS_BUILTIN(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y', 0
// otherwise. For boolean options, this is equivalent to
// IS_ENABLED(CONFIG_FOO).
// IS_REACHABLE(CONFIG_FOO) evaluates to 1 if the currently compiled
// code can call a function defined in code compiled based on CONFIG_FOO.
// This is similar to IS_ENABLED(), but returns false when invoked from
// built-in code when CONFIG_FOO is set to 'm'.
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
// Force the compiler to emit 'sym' as a symbol, so that we can reference
// it from inline assembler. Necessary in case 'sym' could be inlined
// otherwise, or eliminated entirely due to lack of references that are
// visible to the compiler.
// Useful shorthand for "is this condition known at compile-time?"
//
// Note that the condition may involve non-constant values,
// but the compiler may know enough about the details of the
// values to determine that the condition is statically true.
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
// An exchange-type operation, which takes a value and a pointer, and
// returns the old value.
// Note: no "lock" prefix even on SMP: xchg always implies lock anyway.
// Since this is generally used to protect other memory information, we
// use "asm volatile" and "memory" clobbers to prevent gcc from moving
// information around.
// Atomic compare and exchange.  Compare OLD with MEM, if identical,
// store NEW in MEM.  Return the initial value in MEM.  Success is
// indicated by comparing RETURN with OLD.
// xadd() adds "inc" to "*ptr" and atomically returns the previous
// value of "*ptr".
//
// xadd() is locked when multiple CPUs are online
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
macro_rules! BUGFLAG_TAINT {
    ($taint:expr) => {
        ($taint) << 8i32
    };
}

/// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
/// 0 otherwise.  Note that CONFIG_FOO=y results in "#define CONFIG_FOO 1" in
/// autoconf.h, while CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1".
macro_rules! IS_ENABLED {
    () => {
        IS_MODULE!()
    };
}

/// IS_MODULE(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'm', 0
/// otherwise.  CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1" in
/// autoconf.h.
macro_rules! IS_MODULE {
    () => {
        __is_defined!()
    };
}

macro_rules! ____is_defined {
    () => {
        0i32
    };
}

macro_rules! ___is_defined {
    () => {
        ____is_defined!()
    };
}

/// Getting something that works in C and CPP for an arg that may or may
/// not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
/// we match on the placeholder define, insert the "0," for arg1 and generate
/// the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
/// When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
/// the last step cherry picks the 2nd arg, we get a zero.
macro_rules! __is_defined {
    () => {
        ___is_defined!()
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__9 {
    () => {
        ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

macro_rules! kcsan_check_atomic_read_write {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access($ptr, $size, 1i32 << 2i32 | 1i32 << 0i32 | 1i32 << 1i32);
    };
}

/// kcsan_check_read_write - check regular read-write access for races
///
/// @ptr: address of access
/// @size: size of access
macro_rules! kcsan_check_read_write {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access($ptr, $size, 1i32 << 1i32 | 1i32 << 0i32);
    };
}

macro_rules! kcsan_mb {
    () => {};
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
    fn __cmpxchg_wrong_size();
    fn __compiletime_assert_18();
    fn __compiletime_assert_19();
    fn __compiletime_assert_20();
    fn __compiletime_assert_22();
    fn __compiletime_assert_23();
    fn __compiletime_assert_24();
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

fn kasan_check_write(p: *const (), size: u32) -> bool {
    true
}

fn kcsan_check_access(ptr: *const (), size: u64, r#type: i32) {}

// kcsan_check_read - check regular read access for races
//
// @ptr: address of access
// @size: size of access
// kcsan_check_write - check regular write access for races
//
// @ptr: address of access
// @size: size of access
#[inline(always)]
fn instrument_read_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_read_write!(v, size);
}

#[inline(always)]
fn instrument_atomic_check_alignment(v: *const (), size: u64) {
    if IS_ENABLED!() != 0 {
        let mut mask: u32 = size.wrapping_sub(1) as u32;
        if IS_ENABLED!() != 0 {
            mask = ((mask as u64)
                & (core::mem::size_of::<__SlateRecord_instrumented_h_66>() as u64)
                    .wrapping_sub(1)) as u32;
        }
        let __ret_warn_on: i32 = ((v as u64) & (mask as u64) != 0) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "2: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 2b - ., 3; .popsection\n# {0}",
                    const 2i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_instrument_atomic_check_alignment_0,
                    sym __slate_asm_string_instrument_atomic_check_alignment_1,
                    const 67i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "3: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 3b - ., 4; .popsection\n# {0}",
                    const 3i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
}

#[inline(always)]
fn instrument_atomic_read_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_atomic_read_write!(v, size);
    instrument_atomic_check_alignment(v, size);
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_llist_del_first: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_llist_del_first_this: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_llist_reverse_order: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous",
    sym llist_del_first,
    sym llist_del_first_this,
    sym llist_reverse_order,
    options(att_syntax),
);

#[repr(C)]
#[derive(Clone, Copy)]
struct llist_head {
    first: *mut llist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct llist_node {
    next: *mut llist_node,
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.llist.llist_del_first")]
extern "C" fn llist_del_first(head: *mut llist_head) -> *mut llist_node {
    let mut entry: *mut llist_node = core::ptr::null_mut();
    let mut next: *mut llist_node = core::ptr::null_mut();
    let mut __v0: *mut llist_node;
    let mut __v1: *mut llist_node;
    if !(__native_word__9!()
        || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_18() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*head).first) as *const *mut llist_node,
        )
    };
    let ___p1: *mut llist_node = __v1;
    if !__native_word__9!() {
        unsafe { __compiletime_assert_19() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    entry = __v0;
    loop {
        if ::slate_support::opaque_is_null(entry) {
            return core::ptr::null_mut::<llist_node>();
        }
        let mut __v2: *mut llist_node;
        if !(__native_word__9!()
            || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_20() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*entry).next) as *const *mut llist_node,
            )
        };
        next = __v2;
        let mut __v4: i64;
        let __v5: *mut *mut llist_node = unsafe {
            core::ptr::addr_of_mut!((*head).first)
        };
        let __v6: *mut *mut llist_node = core::ptr::addr_of_mut!(entry);
        kcsan_mb!();
        instrument_atomic_read_write(
            __v5 as *const (),
            core::mem::size_of::<*mut llist_node>() as u64,
        );
        instrument_read_write(
            __v6 as *const (),
            core::mem::size_of::<*mut llist_node>() as u64,
        );
        let mut __v7: i64;
        let mut __v8: bool = false;
        let __v9: *mut *mut llist_node = __v6;
        let mut __v10: *mut llist_node = unsafe { *__v9 };
        let __v11: *mut llist_node = next;
        match (const { core::mem::size_of::<*mut llist_node>() }) as u64 {
            1 => {
                let __v12: *mut u8 = __v5 as *mut u8;
                let __t0: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgb {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t0,
                        in(reg) __v12,
                        in(reg) __v11,
                        inlateout("ax") __v10 => __v10,
                        options(nostack, att_syntax),
                    );
                }
                __v8 = __t0 != 0;
            }
            2 => {
                let __v14: *mut u16 = __v5 as *mut u16;
                let __t1: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgw {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t1,
                        in(reg) __v14,
                        in(reg) __v11,
                        inlateout("ax") __v10 => __v10,
                        options(nostack, att_syntax),
                    );
                }
                __v8 = __t1 != 0;
            }
            4 => {
                let __v15: *mut u32 = __v5 as *mut u32;
                let __t2: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgl {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t2,
                        in(reg) __v15,
                        in(reg) __v11,
                        inlateout("ax") __v10 => __v10,
                        options(nostack, att_syntax),
                    );
                }
                __v8 = __t2 != 0;
            }
            8 => {
                let __v16: *mut u64 = __v5 as *mut u64;
                let __t3: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgq {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t3,
                        in(reg) __v16,
                        in(reg) __v11,
                        inlateout("ax") __v10 => __v10,
                        options(nostack, att_syntax),
                    );
                }
                __v8 = __t3 != 0;
            }
            _ => {
                unsafe { __cmpxchg_wrong_size() };
            }
        }
        if unlikely!(!__v8) != 0 {
            unsafe {
                *__v9 = __v10;
            }
        }
        __v7 = __v8 as i64;
        __v4 = __v7;
        if __v4 != 0 {
            break;
        }
    }
    entry
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.llist.llist_del_first_this")]
extern "C" fn llist_del_first_this(
    head: *mut llist_head,
    this: *mut llist_node,
) -> bool {
    let mut entry: *mut llist_node = core::ptr::null_mut();
    let mut next: *mut llist_node = core::ptr::null_mut();
    // acquire ensures orderig wrt try_cmpxchg() is llist_del_first()
    let mut __v0: *mut llist_node;
    let mut __v1: *mut llist_node;
    if !(__native_word__9!()
        || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_22() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*head).first) as *const *mut llist_node,
        )
    };
    let ___p1: *mut llist_node = __v1;
    if !__native_word__9!() {
        unsafe { __compiletime_assert_23() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    entry = __v0;
    loop {
        if entry != this {
            return false;
        }
        let mut __v2: *mut llist_node;
        if !(__native_word__9!()
            || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_24() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*entry).next) as *const *mut llist_node,
            )
        };
        next = __v2;
        let mut __v4: i64;
        let __v5: *mut *mut llist_node = unsafe {
            core::ptr::addr_of_mut!((*head).first)
        };
        let __v6: *mut *mut llist_node = core::ptr::addr_of_mut!(entry);
        kcsan_mb!();
        instrument_atomic_read_write(
            __v5 as *const (),
            core::mem::size_of::<*mut llist_node>() as u64,
        );
        instrument_read_write(
            __v6 as *const (),
            core::mem::size_of::<*mut llist_node>() as u64,
        );
        let mut __v7: i64;
        let mut __v8: bool = false;
        let __v9: *mut *mut llist_node = __v6;
        let mut __v10: *mut llist_node = unsafe { *__v9 };
        let __v11: *mut llist_node = next;
        match (const { core::mem::size_of::<*mut llist_node>() }) as u64 {
            1 => {
                let __v12: *mut u8 = __v5 as *mut u8;
                let __t0: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgb {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t0,
                        in(reg) __v12,
                        in(reg) __v11,
                        inlateout("ax") __v10 => __v10,
                        options(nostack, att_syntax),
                    );
                }
                __v8 = __t0 != 0;
            }
            2 => {
                let __v14: *mut u16 = __v5 as *mut u16;
                let __t1: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgw {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t1,
                        in(reg) __v14,
                        in(reg) __v11,
                        inlateout("ax") __v10 => __v10,
                        options(nostack, att_syntax),
                    );
                }
                __v8 = __t1 != 0;
            }
            4 => {
                let __v15: *mut u32 = __v5 as *mut u32;
                let __t2: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgl {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t2,
                        in(reg) __v15,
                        in(reg) __v11,
                        inlateout("ax") __v10 => __v10,
                        options(nostack, att_syntax),
                    );
                }
                __v8 = __t2 != 0;
            }
            8 => {
                let __v16: *mut u64 = __v5 as *mut u64;
                let __t3: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgq {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t3,
                        in(reg) __v16,
                        in(reg) __v11,
                        inlateout("ax") __v10 => __v10,
                        options(nostack, att_syntax),
                    );
                }
                __v8 = __t3 != 0;
            }
            _ => {
                unsafe { __cmpxchg_wrong_size() };
            }
        }
        if unlikely!(!__v8) != 0 {
            unsafe {
                *__v9 = __v10;
            }
        }
        __v7 = __v8 as i64;
        __v4 = __v7;
        if __v4 != 0 {
            break;
        }
    }
    true
}

// llist_del_first - delete the first entry of lock-less list
// @head:	the head for your lock-less list
//
// If list is empty, return NULL, otherwise, return the first entry
// deleted, this is the newest added one.
//
// Only one llist_del_first user can be used simultaneously with
// multiple llist_add users without lock.  Because otherwise
// llist_del_first, llist_add, llist_add (or llist_del_all, llist_add,
// llist_add) sequence in another user may change @head->first->next,
// but keep @head->first.  If multiple consumers are needed, please
// use llist_del_all or use lock between consumers.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_llist_del_first_21: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut llist_head) -> *mut llist_node>, *mut ()>(
        Some(llist_del_first),
    )
};

// llist_del_first_this - delete given entry of lock-less list if it is first
// @head:	the head for your lock-less list
// @this:	a list entry.
//
// If head of the list is given entry, delete and return %true else
// return %false.
//
// Multiple callers can safely call this concurrently with multiple
// llist_add() callers, providing all the callers offer a different @this.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_llist_del_first_this_25: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut llist_head, *mut llist_node) -> bool>, *mut ()>(
        Some(llist_del_first_this),
    )
};

/// llist_reverse_order - reverse order of a llist chain
/// @head:	first item of the list to be reversed
///
/// Reverse the order of a chain of llist entries and return the
/// new first entry.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.llist.llist_reverse_order")]
extern "C" fn llist_reverse_order(mut head: *mut llist_node) -> *mut llist_node {
    let mut new_head: *mut llist_node = core::ptr::null_mut::<llist_node>();
    while !::slate_support::opaque_is_null(head) {
        let tmp: *mut llist_node = head;
        head = unsafe { (*head).next };
        unsafe {
            (*tmp).next = new_head;
        }
        new_head = tmp;
    }
    new_head
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_llist_reverse_order_26: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut llist_node) -> *mut llist_node>, *mut ()>(
        Some(llist_reverse_order),
    )
};

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";
