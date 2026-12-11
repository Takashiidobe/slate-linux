
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! __context_unsafe() - function attribute, disable context checking
//! @comment: comment explaining why opt-out is safe
//!
//! Function attribute denoting that context analysis is disabled for the
//! whole function. Forces adding an inline comment as argument.
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! bit search implementation
//!
//! Copyright (C) 2004 Red Hat, Inc. All Rights Reserved.
//! Written by David Howells (dhowells@redhat.com)
//!
//! Copyright (C) 2008 IBM Corporation
//! 'find_last_bit' is written by Rusty Russell <rusty@rustcorp.com.au>
//! (Inspired by David Howell's find_next_bit implementation)
//!
//! Rewritten by Yury Norov <yury.norov@gmail.com> to decrease
//! size and improve performance, 2015.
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
//! @a is a power of 2 value
//! Out of memory
//! Value too large for defined data type
//! IS_ERR_VALUE - Detect an error pointer.
//! @x: The pointer to check.
//!
//! Like IS_ERR(), but does not generate a compiler warning if result is unused.
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! list_for_each	-	iterate over a list
//! @pos:	the &struct list_head to use as a loop cursor.
//! @head:	the head for your list.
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
// This returns a constant expression while determining if an argument is
// a constant expression, most importantly without evaluating the argument.
// Glory to Martin Uecker <Martin.Uecker@med.uni-goettingen.de>
//
// Details:
// - sizeof() return an integer constant expression, and does not evaluate
//   the value of its operand; it only examines the type of its operand.
// - The results of comparing two integer constant expressions is also
//   an integer constant expression.
// - The first literal "8" isn't important. It could be any literal value.
// - The second literal "8" is to avoid warnings about unaligned pointers;
//   this could otherwise just be "1".
// - (long)(x) is used to avoid warnings about 64-bit types on 32-bit
//   architectures.
// - The C Standard defines "null pointer constant", "(void *)0", as
//   distinct from other void pointers.
// - If (x) is an integer constant expression, then the "* 0l" resolves
//   it into an integer constant expression of value 0. Since it is cast to
//   "void *", this makes the second operand a null pointer constant.
// - If (x) is not an integer constant expression, then the second operand
//   resolves to a void pointer (but not a null pointer constant: the value
//   is not an integer constant 0).
// - The conditional operator's third operand, "(int *)8", is an object
//   pointer (to type "int").
// - The behavior (including the return type) of the conditional operator
//   ("operand1 ? operand2 : operand3") depends on the kind of expressions
//   given for the second and third operands. This is the central mechanism
//   of the macro:
//   - When one operand is a null pointer constant (i.e. when x is an integer
//     constant expression) and the other is an object pointer (i.e. our
//     third operand), the conditional operator returns the type of the
//     object pointer operand (i.e. "int *"). Here, within the sizeof(), we
//     would then get:
//       sizeof(*((int *)(...))  == sizeof(int)  == 4
//   - When one operand is a void pointer (i.e. when x is not an integer
//     constant expression) and the other is an object pointer (i.e. our
//     third operand), the conditional operator returns a "void *" type.
//     Here, within the sizeof(), we would then get:
//       sizeof(*((void *)(...)) == sizeof(void) == 1
// - The equality comparison to "sizeof(int)" therefore depends on (x):
//     sizeof(int) == sizeof(int)     (x) was a constant expression
//     sizeof(int) != sizeof(void)    (x) was not a constant expression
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
// kcsan_check_write - check regular write access for races
//
// @ptr: address of access
// @size: size of access
// kcsan_check_read_write - check regular read-write access for races
//
// @ptr: address of access
// @size: size of access
// BUILD_BUG_ON_MSG - break compile if a condition is true & emit supplied
// 		      error message.
// @cond: the condition which the compiler should know is false.
// @msg: build-time error message
//
// See BUILD_BUG_ON for description.
// static_assert - check integer constant expression at build time
// @expr: expression to be checked
//
// static_assert() is a wrapper for the C11 _Static_assert, with a
// little macro magic to make the message optional (defaulting to the
// stringification of the tested expression).
//
// Contrary to BUILD_BUG_ON(), static_assert() can be used at global
// scope, but requires the expression to be an integer constant
// expression (i.e., it is not enough that __builtin_constant_p() is
// true for expr).
//
// Also note that BUILD_BUG_ON() fails the build if the condition is
// true, while static_assert() fails the build if the expression is
// false.
// check_add_overflow() - Calculate addition with overflow checking
// @a: first addend
// @b: second addend
// @d: pointer to store sum
//
// Returns true on wrap-around, false otherwise.
//
// *@d holds the results of the attempted addition, regardless of whether
// wrap-around occurred.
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
// Concatenate two parameters, but allow them to be expanded beforehand.
// Device or resource busy
// min - return minimum of two values of the same or compatible types
// @x: first value
// @y: second value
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
macro_rules! BITMAP_FIRST_WORD_MASK {
    ($start:expr) => {
        !0u64 << (($start) & (64i32.wrapping_sub(1i32) as u64))
    };
}

macro_rules! BITMAP_LAST_WORD_MASK__2 {
    ($nbits:expr) => {
        !0u64 >> ($nbits.wrapping_neg() & (64i32.wrapping_sub(1i32) as u64))
    };
}

macro_rules! BITMAP_LAST_WORD_MASK {
    ($nbits:expr) => {
        !0u64 >> ($nbits.wrapping_neg() & (64i32.wrapping_sub(1i32) as u32))
    };
}

const BITS_PER_LONG: i32 = 64i32;

macro_rules! BITS_PER_TYPE {
    ($type:ty) => {
        (core::mem::size_of::<$type>() as u64).wrapping_mul(8)
    };
}

macro_rules! BIT_WORD {
    ($nr:expr) => {
        ($nr) / 64
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__4 {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_236>() as i32
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_67>() as i32
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__2 {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_207>() as i32
    };
}

macro_rules! GENMASK_INPUT_CHECK {
    () => {
        BUILD_BUG_ON_ZERO!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__2 {
    () => {
        BUILD_BUG_ON_ZERO__2!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__6 {
    () => {
        BUILD_BUG_ON_ZERO__4!()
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
macro_rules! GENMASK_TYPE__2 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__2!() as $t)
            .wrapping_add(
                type_max!() << $l
                    & type_max!() >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub($h),
            ) as $t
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
macro_rules! GENMASK_TYPE {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK!() as $t)
            .wrapping_add(
                type_max!() << $l
                    & type_max!() >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub($h),
            ) as $t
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
macro_rules! GENMASK_TYPE__6 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__6!() as $t)
            .wrapping_add(
                type_max!() << $l
                    & type_max!() >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub($h),
            ) as $t
    };
}

macro_rules! GENMASK {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE!(u64, $h, $l)
    };
}

macro_rules! GENMASK__2 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__2!(u64, $h, $l)
    };
}

macro_rules! GENMASK__5 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__6!(u64, $h, $l)
    };
}

macro_rules! __const_hweight16 {
    ($w:expr) => {
        __const_hweight8!($w).wrapping_add(__const_hweight8!(($w) >> 8i32))
    };
}

macro_rules! __const_hweight32 {
    ($w:expr) => {
        __const_hweight16!($w).wrapping_add(__const_hweight16!(($w) >> 16i32))
    };
}

macro_rules! __const_hweight64 {
    ($w:expr) => {
        __const_hweight32!($w).wrapping_add(__const_hweight32!(($w) >> 32i32))
    };
}

/// Compile time versions of __arch_hweightN()
macro_rules! __const_hweight8 {
    ($w:expr) => {
        (!(!(($w) & 1u64 << 0i32 != 0)) as i32)
            .wrapping_add(!(!(($w) & 1u64 << 1i32 != 0)) as i32)
            .wrapping_add(!(!(($w) & 1u64 << 2i32 != 0)) as i32)
            .wrapping_add(!(!(($w) & 1u64 << 3i32 != 0)) as i32)
            .wrapping_add(!(!(($w) & 1u64 << 4i32 != 0)) as i32)
            .wrapping_add(!(!(($w) & 1u64 << 5i32 != 0)) as i32)
            .wrapping_add(!(!(($w) & 1u64 << 6i32 != 0)) as i32)
            .wrapping_add(!(!(($w) & 1u64 << 7i32 != 0)) as i32) as u32
    };
}

/// __ffs - find first set bit in word
/// @word: The word to search
///
/// Undefined if no bit exists, so code should check against 0 first.
macro_rules! __ffs {
    ($word:expr) => {
        if unsafe { __slate_intrinsic_f217c4720f04f6db($word) } {
            ($word.trailing_zeros() as i32) as u64
        } else {
            variable__ffs($word)
        }
    };
}

macro_rules! __is_nonneg {
    ($ux:expr) => {
        statically_true!((($ux) as i64) >= 0)
    };
}

/// This looks more complex than it should be. But we need to
/// get the type for the ~ right in round_down (it needs to be
/// as wide as the result!), and we want to evaluate the macro
/// arguments just once each.
macro_rules! __round_mask {
    ($y:expr) => {
        $y.wrapping_sub(1) as u64
    };
}

/// __sign_use for integer expressions:
///   bit #0 set if ok for unsigned comparisons
///   bit #1 set if ok for signed comparisons
///
/// In particular, statically non-negative signed integer expressions
/// are ok for both.
///
/// NOTE! Unsigned types smaller than 'int' are implicitly converted to 'int'
/// in expressions, and are accepted for signed conversions for now.
/// This is debatable.
///
/// Note that 'x' is the original expression, and 'ux' is the unique variable
/// that contains the value.
///
/// We use 'ux' for pure type checking, and 'x' for when we need to look at the
/// value (but without evaluating it for side effects!
/// Careful to only ever evaluate it with sizeof() or __builtin_constant_p() etc).
///
/// Pointers end up being checked by the normal C type rules at the actual
/// comparison, and these expressions only need to be careful to not cause
/// warnings for pointer use.
macro_rules! __sign_use__2 {
    ($ux:expr) => {
        if is_signed_type!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32
                        .wrapping_mul(
                            (((const { core::mem::size_of::<u64>() }) as u64) < 4) as i32,
                        ),
                )
        }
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
macro_rules! __type_half_max {
    () => {
        (1i32 as u64)
            << 8u64
                .wrapping_mul(core::mem::size_of::<u64>() as u64)
                .wrapping_sub(1)
                .wrapping_sub((is_signed_type!() as i32) as u64)
    };
}

macro_rules! __type_max {
    () => {
        __type_half_max!().wrapping_sub(1).wrapping_add(__type_half_max!())
    };
}

macro_rules! __types_ok {
    ($ux:expr, $uy:expr) => {
        __sign_use__2!($ux) & __sign_use__2!($uy)
    };
}

macro_rules! bitmap_get_value8 {
    ($map:expr, $start:expr) => {
        bitmap_read($map, $start, 8u64)
    };
}

macro_rules! hweight32 {
    ($w:expr) => {
        {
            let __v: u32 = if unsafe { __slate_intrinsic_f217c4720f04f6db($w) } {
                __const_hweight32!($w)
            } else {
                __arch_hweight32(($w) as u32)
            };
            __v
        }
    };
}

macro_rules! hweight64 {
    ($w:expr) => {
        {
            let __v: u64 = if unsafe { __slate_intrinsic_f217c4720f04f6db($w) } {
                __const_hweight64!($w) as u64
            } else {
                __arch_hweight64($w)
            };
            __v
        }
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type {
    () => {
        (1i32.wrapping_neg() as u64) < (1i32 as u64)
    };
}

macro_rules! likely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

/// round_down - round down to next specified power of 2
/// @x: the value to round
/// @y: multiple to round down to (must be a power of 2)
///
/// Rounds @x down to next multiple of @y (which must be a power of 2).
/// To perform arbitrary rounding down, use rounddown() below.
macro_rules! round_down {
    ($x:expr, $y:expr) => {
        ($x) & !__round_mask!($y)
    };
}

/// small_const_nbits(n) is true precisely when it is known at compile-time
/// that BITMAP_SIZE(n) is 1, i.e. 1 <= n <= BITS_PER_LONG. This allows
/// various bit/bitmap APIs to provide a fast inline implementation. Bitmaps
/// of size 0 are very rare, and a compile-time-known-size 0 is most likely
/// a sign of error. They will be handled correctly by the bit/bitmap APIs,
/// but using the out-of-line functions, so that the inline implementations
/// can unconditionally dereference the pointer(s).
macro_rules! small_const_nbits__2 {
    ($nbits:expr) => {
        (unsafe { __slate_intrinsic_1c5364fcd9da51fe($nbits) }) && ($nbits) <= 64
            && ($nbits) > 0
    };
}

/// small_const_nbits(n) is true precisely when it is known at compile-time
/// that BITMAP_SIZE(n) is 1, i.e. 1 <= n <= BITS_PER_LONG. This allows
/// various bit/bitmap APIs to provide a fast inline implementation. Bitmaps
/// of size 0 are very rare, and a compile-time-known-size 0 is most likely
/// a sign of error. They will be handled correctly by the bit/bitmap APIs,
/// but using the out-of-line functions, so that the inline implementations
/// can unconditionally dereference the pointer(s).
macro_rules! small_const_nbits {
    ($nbits:expr) => {
        (unsafe { __slate_intrinsic_f217c4720f04f6db($nbits) }) && ($nbits) <= 64
            && ($nbits) > 0
    };
}

/// Useful shorthand for "is this condition known at compile-time?"
///
/// Note that the condition may involve non-constant values,
/// but the compiler may know enough about the details of the
/// values to determine that the condition is statically true.
macro_rules! statically_true {
    ($x:expr) => {
        (unsafe { __slate_intrinsic_1cfe0293d0a2af8d($x) }) && $x
    };
}

macro_rules! type_max {
    () => {
        __type_max!()
    };
}

macro_rules! unlikely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

unsafe extern "C" {
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __bitmap_weight(arg0: *const u64, arg1: u32) -> u32;
    fn get_random_u8() -> u8;
    fn get_random_u16() -> u16;
    fn get_random_u32() -> u32;
    fn __get_random_u32_below(arg0: u32) -> u32;
    fn __compiletime_assert_34();
    fn __compiletime_assert_39();
    fn __compiletime_assert_43();
    fn __compiletime_assert_47();
    fn __compiletime_assert_51();
    fn __compiletime_assert_55();
    fn __compiletime_assert_59();
    fn __compiletime_assert_66();
    fn __compiletime_assert_70();
    fn __compiletime_assert_74();
    fn __compiletime_assert_78();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_f217c4720f04f6db(arg0: u64) -> bool;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_find_h_67 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_find_h_207 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_find_h_236 {}

#[inline(always)]
fn variable__ffs(mut word: u64) -> u64 {
    unsafe {
        core::arch::asm!(
            "tzcnt {1:r},{0:r}",
            lateout(reg) word,
            in(reg) word,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    word
}

// ffz - find first zero bit in word
// @word: The word to search
//
// Undefined if no zero exists, so code should check against ~0UL first.
#[inline(always)]
fn __fls(mut word: u64) -> u64 {
    if unsafe { __slate_intrinsic_f217c4720f04f6db(word) } {
        return BITS_PER_LONG.wrapping_sub(1).wrapping_sub(word.leading_zeros() as i32)
            as u64;
    }
    unsafe {
        core::arch::asm!(
            "bsr {1:r},{0:r}",
            lateout(reg) word,
            in(reg) word,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    word
}

#[inline(always)]
fn __arch_hweight32(w: u32) -> u32 {
    let mut res: u32 = 0;
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\tcall __sw_hweight32\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 4*32+23)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tpopcntl %edi, %eax\n775:\n.popsection\n",
            lateout("ax") res,
            in("di") w,
            options(pure, nomem, att_syntax),
        );
    }
    res
}

#[inline(always)]
fn __arch_hweight64(w: u64) -> u64 {
    let mut res: u64 = 0;
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\tcall __sw_hweight64\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 4*32+23)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tpopcntq %rdi, %rax\n775:\n.popsection\n",
            lateout("ax") res,
            in("di") w,
            options(pure, nomem, att_syntax),
        );
    }
    res
}

// The following macros are non-atomic versions of their non-underscored
// counterparts.
// Check that the bitops prototypes are sane
#[inline(always)]
fn hweight_long(w: u64) -> u64 {
    let __v0: u64 = if (core::mem::size_of::<u64>() as u64) == 4 {
        hweight32!(w) as u64
    } else {
        hweight64!(w as u64)
    };
    __v0
}

fn fns(mut word: u64, mut n: u32) -> u32 {
    while word != 0
        && {
            let __v0: u32 = n;
            n = __v0.wrapping_sub(1);
            __v0 != 0
        } {
        word &= word.wrapping_sub(1);
    }
    (if word != 0 { __ffs!(word) } else { BITS_PER_LONG as u64 }) as u32
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit._find_next_bit")]
extern "C" fn _find_next_bit(addr: *const u64, nbits: u64, start: u64) -> u64 {
    let mut __v0: u64;
    let mut mask: u64 = 0;
    let mut idx: u64 = 0;
    let mut tmp: u64 = 0;
    let mut sz: u64 = nbits;
    let __start: u64 = start;
    '__slate_break_1: {
        if unlikely!(__start >= sz) == 0 {
            mask = BITMAP_FIRST_WORD_MASK!(__start);
            idx = __start / 64;
            tmp = (unsafe { *addr.wrapping_offset(idx as isize) }) & mask;
            while tmp == 0 {
                if idx.wrapping_add(1).wrapping_mul(64) >= sz {
                    break '__slate_break_1;
                }
                idx = idx.wrapping_add(1);
                tmp = unsafe { *addr.wrapping_offset(idx as isize) };
            }
            let mut __v3: u64;
            let __UNIQUE_ID_x__57: u64 = idx.wrapping_mul(64).wrapping_add(__ffs!(tmp));
            let __UNIQUE_ID_y__58: u64 = sz;
            if __types_ok!(__UNIQUE_ID_x__57, __UNIQUE_ID_y__58) == 0 {
                unsafe { __compiletime_assert_59() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v3 = if __UNIQUE_ID_x__57 < __UNIQUE_ID_y__58 {
                __UNIQUE_ID_x__57
            } else {
                __UNIQUE_ID_y__58
            };
            sz = __v3;
        }
    }
    __v0 = sz;
    return __v0; // nop
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit._find_next_and_bit")]
extern "C" fn _find_next_and_bit(
    addr1: *const u64,
    addr2: *const u64,
    nbits: u64,
    start: u64,
) -> u64 {
    let mut __v0: u64;
    let mut mask: u64 = 0;
    let mut idx: u64 = 0;
    let mut tmp: u64 = 0;
    let mut sz: u64 = nbits;
    let __start: u64 = start;
    '__slate_break_1: {
        if unlikely!(__start >= sz) == 0 {
            mask = BITMAP_FIRST_WORD_MASK!(__start);
            idx = __start / 64;
            tmp = (unsafe {
                *addr1.wrapping_offset(idx as isize)
                    & *addr2.wrapping_offset(idx as isize)
            }) & mask;
            while tmp == 0 {
                if idx.wrapping_add(1).wrapping_mul(64) >= sz {
                    break '__slate_break_1;
                }
                idx = idx.wrapping_add(1);
                tmp = unsafe {
                    *addr1.wrapping_offset(idx as isize)
                        & *addr2.wrapping_offset(idx as isize)
                };
            }
            let mut __v3: u64;
            let __UNIQUE_ID_x__64: u64 = idx.wrapping_mul(64).wrapping_add(__ffs!(tmp));
            let __UNIQUE_ID_y__65: u64 = sz;
            if __types_ok!(__UNIQUE_ID_x__64, __UNIQUE_ID_y__65) == 0 {
                unsafe { __compiletime_assert_66() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v3 = if __UNIQUE_ID_x__64 < __UNIQUE_ID_y__65 {
                __UNIQUE_ID_x__64
            } else {
                __UNIQUE_ID_y__65
            };
            sz = __v3;
        }
    }
    __v0 = sz;
    return __v0; // nop
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit._find_next_andnot_bit")]
extern "C" fn _find_next_andnot_bit(
    addr1: *const u64,
    addr2: *const u64,
    nbits: u64,
    start: u64,
) -> u64 {
    let mut __v0: u64;
    let mut mask: u64 = 0;
    let mut idx: u64 = 0;
    let mut tmp: u64 = 0;
    let mut sz: u64 = nbits;
    let __start: u64 = start;
    '__slate_break_1: {
        if unlikely!(__start >= sz) == 0 {
            mask = BITMAP_FIRST_WORD_MASK!(__start);
            idx = __start / 64;
            tmp = (unsafe { *addr1.wrapping_offset(idx as isize) })
                & !unsafe { *addr2.wrapping_offset(idx as isize) } & mask;
            while tmp == 0 {
                if idx.wrapping_add(1).wrapping_mul(64) >= sz {
                    break '__slate_break_1;
                }
                idx = idx.wrapping_add(1);
                tmp = (unsafe { *addr1.wrapping_offset(idx as isize) })
                    & !unsafe { *addr2.wrapping_offset(idx as isize) };
            }
            let mut __v3: u64;
            let __UNIQUE_ID_x__68: u64 = idx.wrapping_mul(64).wrapping_add(__ffs!(tmp));
            let __UNIQUE_ID_y__69: u64 = sz;
            if __types_ok!(__UNIQUE_ID_x__68, __UNIQUE_ID_y__69) == 0 {
                unsafe { __compiletime_assert_70() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v3 = if __UNIQUE_ID_x__68 < __UNIQUE_ID_y__69 {
                __UNIQUE_ID_x__68
            } else {
                __UNIQUE_ID_y__69
            };
            sz = __v3;
        }
    }
    __v0 = sz;
    return __v0; // nop
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit._find_next_or_bit")]
extern "C" fn _find_next_or_bit(
    addr1: *const u64,
    addr2: *const u64,
    nbits: u64,
    start: u64,
) -> u64 {
    let mut __v0: u64;
    let mut mask: u64 = 0;
    let mut idx: u64 = 0;
    let mut tmp: u64 = 0;
    let mut sz: u64 = nbits;
    let __start: u64 = start;
    '__slate_break_1: {
        if unlikely!(__start >= sz) == 0 {
            mask = BITMAP_FIRST_WORD_MASK!(__start);
            idx = __start / 64;
            tmp = (unsafe {
                *addr1.wrapping_offset(idx as isize)
                    | *addr2.wrapping_offset(idx as isize)
            }) & mask;
            while tmp == 0 {
                if idx.wrapping_add(1).wrapping_mul(64) >= sz {
                    break '__slate_break_1;
                }
                idx = idx.wrapping_add(1);
                tmp = unsafe {
                    *addr1.wrapping_offset(idx as isize)
                        | *addr2.wrapping_offset(idx as isize)
                };
            }
            let mut __v3: u64;
            let __UNIQUE_ID_x__72: u64 = idx.wrapping_mul(64).wrapping_add(__ffs!(tmp));
            let __UNIQUE_ID_y__73: u64 = sz;
            if __types_ok!(__UNIQUE_ID_x__72, __UNIQUE_ID_y__73) == 0 {
                unsafe { __compiletime_assert_74() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v3 = if __UNIQUE_ID_x__72 < __UNIQUE_ID_y__73 {
                __UNIQUE_ID_x__72
            } else {
                __UNIQUE_ID_y__73
            };
            sz = __v3;
        }
    }
    __v0 = sz;
    return __v0; // nop
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit._find_next_zero_bit")]
extern "C" fn _find_next_zero_bit(addr: *const u64, nbits: u64, start: u64) -> u64 {
    let mut __v0: u64;
    let mut mask: u64 = 0;
    let mut idx: u64 = 0;
    let mut tmp: u64 = 0;
    let mut sz: u64 = nbits;
    let __start: u64 = start;
    '__slate_break_1: {
        if unlikely!(__start >= sz) == 0 {
            mask = BITMAP_FIRST_WORD_MASK!(__start);
            idx = __start / 64;
            tmp = !unsafe { *addr.wrapping_offset(idx as isize) } & mask;
            while tmp == 0 {
                if idx.wrapping_add(1).wrapping_mul(64) >= sz {
                    break '__slate_break_1;
                }
                idx = idx.wrapping_add(1);
                tmp = !unsafe { *addr.wrapping_offset(idx as isize) };
            }
            let mut __v3: u64;
            let __UNIQUE_ID_x__76: u64 = idx.wrapping_mul(64).wrapping_add(__ffs!(tmp));
            let __UNIQUE_ID_y__77: u64 = sz;
            if __types_ok!(__UNIQUE_ID_x__76, __UNIQUE_ID_y__77) == 0 {
                unsafe { __compiletime_assert_78() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v3 = if __UNIQUE_ID_x__76 < __UNIQUE_ID_y__77 {
                __UNIQUE_ID_x__76
            } else {
                __UNIQUE_ID_y__77
            };
            sz = __v3;
        }
    }
    __v0 = sz;
    return __v0; // nop
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit._find_first_bit")]
extern "C" fn _find_first_bit(addr: *const u64, size: u64) -> u64 {
    let mut __v0: u64;
    let mut idx: u64 = 0;
    let mut val: u64 = 0;
    let mut sz: u64 = size;
    idx = 0;
    while idx.wrapping_mul(64) < sz {
        val = unsafe { *addr.wrapping_offset(idx as isize) };
        if val != 0 {
            let mut __v1: u64;
            let __UNIQUE_ID_x__37: u64 = idx.wrapping_mul(64).wrapping_add(__ffs!(val));
            let __UNIQUE_ID_y__38: u64 = sz;
            if __types_ok!(__UNIQUE_ID_x__37, __UNIQUE_ID_y__38) == 0 {
                unsafe { __compiletime_assert_39() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_x__37 < __UNIQUE_ID_y__38 {
                __UNIQUE_ID_x__37
            } else {
                __UNIQUE_ID_y__38
            };
            sz = __v1;
            break;
        }
        idx = idx.wrapping_add(1);
    }
    __v0 = sz;
    return __v0; // nop
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit._find_first_and_bit")]
extern "C" fn _find_first_and_bit(
    addr1: *const u64,
    addr2: *const u64,
    size: u64,
) -> u64 {
    let mut __v0: u64;
    let mut idx: u64 = 0;
    let mut val: u64 = 0;
    let mut sz: u64 = size;
    idx = 0;
    while idx.wrapping_mul(64) < sz {
        val = unsafe {
            *addr1.wrapping_offset(idx as isize) & *addr2.wrapping_offset(idx as isize)
        };
        if val != 0 {
            let mut __v1: u64;
            let __UNIQUE_ID_x__41: u64 = idx.wrapping_mul(64).wrapping_add(__ffs!(val));
            let __UNIQUE_ID_y__42: u64 = sz;
            if __types_ok!(__UNIQUE_ID_x__41, __UNIQUE_ID_y__42) == 0 {
                unsafe { __compiletime_assert_43() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_x__41 < __UNIQUE_ID_y__42 {
                __UNIQUE_ID_x__41
            } else {
                __UNIQUE_ID_y__42
            };
            sz = __v1;
            break;
        }
        idx = idx.wrapping_add(1);
    }
    __v0 = sz;
    return __v0; // nop
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit._find_first_andnot_bit")]
extern "C" fn _find_first_andnot_bit(
    addr1: *const u64,
    addr2: *const u64,
    size: u64,
) -> u64 {
    let mut __v0: u64;
    let mut idx: u64 = 0;
    let mut val: u64 = 0;
    let mut sz: u64 = size;
    idx = 0;
    while idx.wrapping_mul(64) < sz {
        val = (unsafe { *addr1.wrapping_offset(idx as isize) })
            & !unsafe { *addr2.wrapping_offset(idx as isize) };
        if val != 0 {
            let mut __v1: u64;
            let __UNIQUE_ID_x__45: u64 = idx.wrapping_mul(64).wrapping_add(__ffs!(val));
            let __UNIQUE_ID_y__46: u64 = sz;
            if __types_ok!(__UNIQUE_ID_x__45, __UNIQUE_ID_y__46) == 0 {
                unsafe { __compiletime_assert_47() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_x__45 < __UNIQUE_ID_y__46 {
                __UNIQUE_ID_x__45
            } else {
                __UNIQUE_ID_y__46
            };
            sz = __v1;
            break;
        }
        idx = idx.wrapping_add(1);
    }
    __v0 = sz;
    return __v0; // nop
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit._find_first_and_and_bit")]
extern "C" fn _find_first_and_and_bit(
    addr1: *const u64,
    addr2: *const u64,
    addr3: *const u64,
    size: u64,
) -> u64 {
    let mut __v0: u64;
    let mut idx: u64 = 0;
    let mut val: u64 = 0;
    let mut sz: u64 = size;
    idx = 0;
    while idx.wrapping_mul(64) < sz {
        val = unsafe {
            *addr1.wrapping_offset(idx as isize) & *addr2.wrapping_offset(idx as isize)
                & *addr3.wrapping_offset(idx as isize)
        };
        if val != 0 {
            let mut __v1: u64;
            let __UNIQUE_ID_x__49: u64 = idx.wrapping_mul(64).wrapping_add(__ffs!(val));
            let __UNIQUE_ID_y__50: u64 = sz;
            if __types_ok!(__UNIQUE_ID_x__49, __UNIQUE_ID_y__50) == 0 {
                unsafe { __compiletime_assert_51() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_x__49 < __UNIQUE_ID_y__50 {
                __UNIQUE_ID_x__49
            } else {
                __UNIQUE_ID_y__50
            };
            sz = __v1;
            break;
        }
        idx = idx.wrapping_add(1);
    }
    __v0 = sz;
    return __v0; // nop
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit._find_first_zero_bit")]
extern "C" fn _find_first_zero_bit(addr: *const u64, size: u64) -> u64 {
    let mut __v0: u64;
    let mut idx: u64 = 0;
    let mut val: u64 = 0;
    let mut sz: u64 = size;
    idx = 0;
    while idx.wrapping_mul(64) < sz {
        val = !unsafe { *addr.wrapping_offset(idx as isize) };
        if val != 0 {
            let mut __v1: u64;
            let __UNIQUE_ID_x__53: u64 = idx.wrapping_mul(64).wrapping_add(__ffs!(val));
            let __UNIQUE_ID_y__54: u64 = sz;
            if __types_ok!(__UNIQUE_ID_x__53, __UNIQUE_ID_y__54) == 0 {
                unsafe { __compiletime_assert_55() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_x__53 < __UNIQUE_ID_y__54 {
                __UNIQUE_ID_x__53
            } else {
                __UNIQUE_ID_y__54
            };
            sz = __v1;
            break;
        }
        idx = idx.wrapping_add(1);
    }
    __v0 = sz;
    return __v0; // nop
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol__find_first_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__find_first_and_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__find_first_andnot_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__find_first_and_and_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__find_first_zero_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__find_next_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___find_nth_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___find_nth_and_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___find_nth_and_andnot_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__find_next_and_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__find_next_andnot_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__find_next_or_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__find_next_zero_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__find_last_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_find_next_clump8: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_find_random_bit: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous",
    sym _find_first_bit,
    sym _find_first_and_bit,
    sym _find_first_andnot_bit,
    sym _find_first_and_and_bit,
    sym _find_first_zero_bit,
    sym _find_next_bit,
    sym __find_nth_bit,
    sym __find_nth_and_bit,
    sym __find_nth_and_andnot_bit,
    sym _find_next_and_bit,
    sym _find_next_andnot_bit,
    sym _find_next_or_bit,
    sym _find_next_zero_bit,
    sym _find_last_bit,
    sym find_next_clump8,
    sym find_random_bit,
    options(att_syntax),
);

#[inline(always)]
fn find_next_bit(addr: *const u64, size: u64, offset: u64) -> u64 {
    if small_const_nbits!(size) {
        let mut val: u64 = 0;
        if unlikely!(offset >= size) != 0 {
            return size;
        }
        val = (unsafe { *addr }) & GENMASK!(size.wrapping_sub(1), offset);
        return if val != 0 { __ffs!(val) } else { size };
    }
    _find_next_bit(addr, size, offset)
}

#[inline(always)]
fn find_first_bit(addr: *const u64, size: u64) -> u64 {
    if small_const_nbits!(size) {
        let val: u64 = (unsafe { *addr }) & GENMASK__2!(size.wrapping_sub(1), 0i32);
        return if val != 0 { __ffs!(val) } else { size };
    }
    _find_first_bit(addr, size)
}

#[inline(always)]
fn find_nth_bit(addr: *const u64, size: u64, n: u64) -> u64 {
    if n >= size {
        return size;
    }
    if small_const_nbits!(size) {
        let val: u64 = (unsafe { *addr }) & GENMASK__5!(size.wrapping_sub(1), 0i32);
        return if val != 0 { fns(val, n as u32) as u64 } else { size };
    }
    __find_nth_bit(addr, size, n)
}

#[inline(always)]
fn bitmap_weight(src: *const u64, nbits: u32) -> u32 {
    if small_const_nbits__2!(nbits) {
        return hweight_long((unsafe { *src }) & BITMAP_LAST_WORD_MASK!(nbits)) as u32;
    }
    unsafe { __bitmap_weight(src, nbits) }
}

#[inline(always)]
fn bitmap_read(map: *const u64, start: u64, nbits: u64) -> u64 {
    let index: u64 = BIT_WORD!(start);
    let offset: u64 = start % (BITS_PER_LONG as u64);
    let space: u64 = (BITS_PER_LONG as u64).wrapping_sub(offset);
    let mut value_low: u64 = 0;
    let mut value_high: u64 = 0;
    if unlikely!(!(nbits != 0) || nbits > (BITS_PER_LONG as u64)) != 0 {
        return 0;
    }
    if space >= nbits {
        return (unsafe { *map.wrapping_offset(index as isize) }) >> offset
            & BITMAP_LAST_WORD_MASK__2!(nbits);
    }
    value_low = (unsafe { *map.wrapping_offset(index as isize) })
        & BITMAP_FIRST_WORD_MASK!(start);
    value_high = (unsafe { *map.wrapping_offset(index.wrapping_add(1) as isize) })
        & BITMAP_LAST_WORD_MASK__2!(start.wrapping_add(nbits));
    value_low >> offset | value_high << space
}

#[inline(always)]
fn is_power_of_2(n: u64) -> bool {
    n.wrapping_sub(1) < n ^ n.wrapping_sub(1)
}

// ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
// @n: parameter
//
// constant-capable log of base 2 calculation
// - this can be used to initialise global variables from constant data, hence
// the massive ternary operator construction
//
// selects the appropriately-sized optimised version depending on sizeof(n)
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
fn get_random_u32_below(ceil: u32) -> u32 {
    if !unsafe { __slate_intrinsic_1c5364fcd9da51fe(ceil) } {
        return unsafe { __get_random_u32_below(ceil) };
    }
    // For the fast path, below, all operations on ceil are precomputed by
    // the compiler, so this incurs no overhead for checking pow2, doing
    // divisions, or branching based on integer size. The resultant
    // algorithm does traditional reciprocal multiplication (typically
    // optimized by the compiler into shifts and adds), rejecting samples
    // whose lower half would indicate a range indivisible by ceil.
    if ceil == 0 {
        unsafe { __compiletime_assert_34() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ceil <= 1 {
        return 0;
    }
    loop {
        if ceil <= 1u32 << 8i32 {
            let mult: u32 = ceil.wrapping_mul(unsafe { get_random_u8() as u32 });
            if likely!(
                is_power_of_2(ceil as u64)
                    || ((mult as u8) as u32) >= (1u32 << 8i32) % ceil
            ) != 0 {
                return mult >> 8i32;
            }
        } else {
            if ceil <= 1u32 << 16i32 {
                let mult: u32 = ceil.wrapping_mul(unsafe { get_random_u16() as u32 });
                if likely!(
                    is_power_of_2(ceil as u64)
                        || ((mult as u16) as u32) >= (1u32 << 16i32) % ceil
                ) != 0 {
                    return mult >> 16i32;
                }
            } else {
                let mult: u64 = (ceil as u64)
                    .wrapping_mul(unsafe { get_random_u32() as u64 });
                if likely!(
                    is_power_of_2(ceil as u64)
                        || (mult as u32) >= ceil.wrapping_neg() % ceil
                ) != 0 {
                    return (mult >> 32i32) as u32;
                }
            }
        }
    }
}

// Common helper for find_bit() function family
// @FETCH: The expression that fetches and pre-processes each word of bitmap(s)
// @MUNGE: The expression that post-processes a word containing found bit (may be empty)
// @size: The bitmap size in bits
// Common helper for find_next_bit() function family
// @FETCH: The expression that fetches and pre-processes each word of bitmap(s)
// @MUNGE: The expression that post-processes a word containing found bit (may be empty)
// @size: The bitmap size in bits
// @start: The bitnumber to start searching at
// Find the first set bit in a memory region.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__find_first_bit_40: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, u64) -> u64>, *mut ()>(
        Some(_find_first_bit),
    )
};

// Find the first set bit in two memory regions.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__find_first_and_bit_44: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, *const u64, u64) -> u64>, *mut ()>(
        Some(_find_first_and_bit),
    )
};

// Find the first bit set in 1st memory region and unset in 2nd.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__find_first_andnot_bit_48: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, *const u64, u64) -> u64>, *mut ()>(
        Some(_find_first_andnot_bit),
    )
};

// Find the first set bit in three memory regions.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__find_first_and_and_bit_52: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, *const u64, *const u64, u64) -> u64>, *mut ()>(
        Some(_find_first_and_and_bit),
    )
};

// Find the first cleared bit in a memory region.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__find_first_zero_bit_56: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, u64) -> u64>, *mut ()>(
        Some(_find_first_zero_bit),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__find_next_bit_60: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, u64, u64) -> u64>, *mut ()>(
        Some(_find_next_bit),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit.__find_nth_bit")]
extern "C" fn __find_nth_bit(addr: *const u64, size: u64, n: u64) -> u64 {
    let mut __v0: u64;
    let mut sz: u64 = size;
    let mut nr: u64 = n;
    let mut idx: u64 = 0;
    let mut w: u64 = 0;
    let mut tmp: u64 = 0;
    '__slate_break_1: {
        '__slate_break_2: {
            idx = 0;
            while idx.wrapping_add(1).wrapping_mul(64) <= sz {
                if idx.wrapping_mul(64).wrapping_add(nr) >= sz {
                    break '__slate_break_1;
                }
                tmp = unsafe { *addr.wrapping_offset(idx as isize) };
                w = hweight_long(tmp);
                if w > nr {
                    break '__slate_break_2;
                }
                nr = nr.wrapping_sub(w);
                idx = idx.wrapping_add(1);
            }
            if sz % 64 != 0 {
                tmp = (unsafe { *addr.wrapping_offset(idx as isize) })
                    & BITMAP_LAST_WORD_MASK__2!(sz);
            }
        }
        sz = idx.wrapping_mul(64).wrapping_add(fns(tmp, nr as u32) as u64);
    }
    __v0 = sz;
    __v0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___find_nth_bit_61: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, u64, u64) -> u64>, *mut ()>(
        Some(__find_nth_bit),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit.__find_nth_and_bit")]
extern "C" fn __find_nth_and_bit(
    addr1: *const u64,
    addr2: *const u64,
    size: u64,
    n: u64,
) -> u64 {
    let mut __v0: u64;
    let mut sz: u64 = size;
    let mut nr: u64 = n;
    let mut idx: u64 = 0;
    let mut w: u64 = 0;
    let mut tmp: u64 = 0;
    '__slate_break_1: {
        '__slate_break_2: {
            idx = 0;
            while idx.wrapping_add(1).wrapping_mul(64) <= sz {
                if idx.wrapping_mul(64).wrapping_add(nr) >= sz {
                    break '__slate_break_1;
                }
                tmp = unsafe {
                    *addr1.wrapping_offset(idx as isize)
                        & *addr2.wrapping_offset(idx as isize)
                };
                w = hweight_long(tmp);
                if w > nr {
                    break '__slate_break_2;
                }
                nr = nr.wrapping_sub(w);
                idx = idx.wrapping_add(1);
            }
            if sz % 64 != 0 {
                tmp = (unsafe {
                    *addr1.wrapping_offset(idx as isize)
                        & *addr2.wrapping_offset(idx as isize)
                }) & BITMAP_LAST_WORD_MASK__2!(sz);
            }
        }
        sz = idx.wrapping_mul(64).wrapping_add(fns(tmp, nr as u32) as u64);
    }
    __v0 = sz;
    __v0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___find_nth_and_bit_62: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, *const u64, u64, u64) -> u64>, *mut ()>(
        Some(__find_nth_and_bit),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit.__find_nth_and_andnot_bit")]
extern "C" fn __find_nth_and_andnot_bit(
    addr1: *const u64,
    addr2: *const u64,
    addr3: *const u64,
    size: u64,
    n: u64,
) -> u64 {
    let mut __v0: u64;
    let mut sz: u64 = size;
    let mut nr: u64 = n;
    let mut idx: u64 = 0;
    let mut w: u64 = 0;
    let mut tmp: u64 = 0;
    '__slate_break_1: {
        '__slate_break_2: {
            idx = 0;
            while idx.wrapping_add(1).wrapping_mul(64) <= sz {
                if idx.wrapping_mul(64).wrapping_add(nr) >= sz {
                    break '__slate_break_1;
                }
                tmp = (unsafe {
                    *addr1.wrapping_offset(idx as isize)
                        & *addr2.wrapping_offset(idx as isize)
                }) & !unsafe { *addr3.wrapping_offset(idx as isize) };
                w = hweight_long(tmp);
                if w > nr {
                    break '__slate_break_2;
                }
                nr = nr.wrapping_sub(w);
                idx = idx.wrapping_add(1);
            }
            if sz % 64 != 0 {
                tmp = (unsafe {
                    *addr1.wrapping_offset(idx as isize)
                        & *addr2.wrapping_offset(idx as isize)
                }) & !unsafe { *addr3.wrapping_offset(idx as isize) }
                    & BITMAP_LAST_WORD_MASK__2!(sz);
            }
        }
        sz = idx.wrapping_mul(64).wrapping_add(fns(tmp, nr as u32) as u64);
    }
    __v0 = sz;
    __v0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___find_nth_and_andnot_bit_63: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, *const u64, *const u64, u64, u64) -> u64>, *mut ()>(
        Some(__find_nth_and_andnot_bit),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__find_next_and_bit_67: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, *const u64, u64, u64) -> u64>, *mut ()>(
        Some(_find_next_and_bit),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__find_next_andnot_bit_71: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, *const u64, u64, u64) -> u64>, *mut ()>(
        Some(_find_next_andnot_bit),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__find_next_or_bit_75: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, *const u64, u64, u64) -> u64>, *mut ()>(
        Some(_find_next_or_bit),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__find_next_zero_bit_79: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, u64, u64) -> u64>, *mut ()>(
        Some(_find_next_zero_bit),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit._find_last_bit")]
extern "C" fn _find_last_bit(addr: *const u64, size: u64) -> u64 {
    if size != 0 {
        let mut val: u64 = BITMAP_LAST_WORD_MASK__2!(size);
        let mut idx: u64 = size.wrapping_sub(1) / (BITS_PER_LONG as u64);
        loop {
            val &= unsafe { *addr.wrapping_offset(idx as isize) };
            if val != 0 {
                return idx.wrapping_mul(BITS_PER_LONG as u64).wrapping_add(__fls(val));
            }
            val = !0;
            let __v1: u64 = idx;
            idx = __v1.wrapping_sub(1);
            if __v1 == 0 {
                break;
            }
        }
    }
    size
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__find_last_bit_80: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, u64) -> u64>, *mut ()>(
        Some(_find_last_bit),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit.find_next_clump8")]
extern "C" fn find_next_clump8(
    clump: *mut u64,
    addr: *const u64,
    size: u64,
    mut offset: u64,
) -> u64 {
    offset = find_next_bit(addr, size, offset);
    if offset == size {
        return size;
    }
    offset = round_down!(offset, 8i32);
    unsafe {
        *clump = bitmap_get_value8!(addr, offset);
    }
    offset
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_find_next_clump8_81: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u64, *const u64, u64, u64) -> u64>, *mut ()>(
        Some(find_next_clump8),
    )
};

/// find_random_bit - find a set bit at random position
/// @addr: The address to base the search on
/// @size: The bitmap size in bits
///
/// Returns: a position of a random set bit; >= @size otherwise
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.find_bit.find_random_bit")]
extern "C" fn find_random_bit(addr: *const u64, size: u64) -> u64 {
    let w: i32 = bitmap_weight(addr, size as u32) as i32;
    match w {
        0 => {
            return size;
        }
        1 => {
            return find_first_bit(
                addr,
                size,
            ); // Performance trick for single-bit bitmaps
        }
        _ => {
            return find_nth_bit(addr, size, get_random_u32_below(w as u32) as u64);
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_find_random_bit_82: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u64, u64) -> u64>, *mut ()>(
        Some(find_random_bit),
    )
};
