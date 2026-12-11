
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
//! SPDX-License-Identifier: GPL-2.0-only
//!
//! -*- linux-c -*- ------------------------------------------------------- *
//!
//! Copyright (C) 1991, 1992 Linus Torvalds
//! Copyright 2007 rPath, Inc. - All Rights Reserved
//! Copyright 2009 Intel Corporation; author H. Peter Anvin
//! number of edd_info structs starting at EDDBUF
//! This returns a constant expression while determining if an argument is
//! a constant expression, most importantly without evaluating the argument.
//! Glory to Martin Uecker <Martin.Uecker@med.uni-goettingen.de>
//!
//! Details:
//! - sizeof() return an integer constant expression, and does not evaluate
//!   the value of its operand; it only examines the type of its operand.
//! - The results of comparing two integer constant expressions is also
//!   an integer constant expression.
//! - The first literal "8" isn't important. It could be any literal value.
//! - The second literal "8" is to avoid warnings about unaligned pointers;
//!   this could otherwise just be "1".
//! - (long)(x) is used to avoid warnings about 64-bit types on 32-bit
//!   architectures.
//! - The C Standard defines "null pointer constant", "(void *)0", as
//!   distinct from other void pointers.
//! - If (x) is an integer constant expression, then the "* 0l" resolves
//!   it into an integer constant expression of value 0. Since it is cast to
//!   "void *", this makes the second operand a null pointer constant.
//! - If (x) is not an integer constant expression, then the second operand
//!   resolves to a void pointer (but not a null pointer constant: the value
//!   is not an integer constant 0).
//! - The conditional operator's third operand, "(int *)8", is an object
//!   pointer (to type "int").
//! - The behavior (including the return type) of the conditional operator
//!   ("operand1 ? operand2 : operand3") depends on the kind of expressions
//!   given for the second and third operands. This is the central mechanism
//!   of the macro:
//!   - When one operand is a null pointer constant (i.e. when x is an integer
//!     constant expression) and the other is an object pointer (i.e. our
//!     third operand), the conditional operator returns the type of the
//!     object pointer operand (i.e. "int *"). Here, within the sizeof(), we
//!     would then get:
//!       sizeof(*((int *)(...))  == sizeof(int)  == 4
//!   - When one operand is a void pointer (i.e. when x is not an integer
//!     constant expression) and the other is an object pointer (i.e. our
//!     third operand), the conditional operator returns a "void *" type.
//!     Here, within the sizeof(), we would then get:
//!       sizeof(*((void *)(...)) == sizeof(void) == 1
//! - The equality comparison to "sizeof(int)" therefore depends on (x):
//!     sizeof(int) == sizeof(int)     (x) was a constant expression
//!     sizeof(int) != sizeof(void)    (x) was not a constant expression
//! kcsan_check_read - check regular read access for races
//!
//! @ptr: address of access
//! @size: size of access
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! PAGE_SHIFT determines the page size.
//!
//! Note: This definition is required because PAGE_SHIFT is used
//! in several places throughout the codebase.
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
//! Defines x86 CPU feature bits
//! Useful macros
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
// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
// bool and also pointer types.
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
// N 32-bit words worth of info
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
const ADAPTER_CGA: i32 = 0i32;

const ADAPTER_EGA: i32 = 1i32;

const ADAPTER_VGA: i32 = 2i32;

unsafe extern "C" {
    static mut ist_info: ist_info;
    static mut pio_ops: port_io_ops;
    static mut boot_params: boot_params;
    static mut adapter: i32;
    static mut force_x: i32;
    static mut force_y: i32;
    static mut do_restore: i32;
    fn intcall(arg0: u8, arg1: *const biosregs, arg2: *mut biosregs);
    fn initregs(arg0: *mut biosregs);
}

// max number of signatures to store
/// Optional: only supported since gcc >= 15, clang >= 19
///
///   gcc: https://gcc.gnu.org/onlinedocs/gcc/Other-Builtins.html#index-_005f_005fbuiltin_005fcounted_005fby_005fref
/// clang: https://clang.llvm.org/docs/LanguageExtensions.html#builtin-counted-by-ref
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct edd_device_params {
    length: u16,
    info_flags: u16,
    num_default_cylinders: u32,
    num_default_heads: u32,
    sectors_per_track: u32,
    number_of_sectors: u64,
    bytes_per_sector: u16,
    dpte_ptr: u32,
    key: u16,
    device_path_info_length: u8,
    reserved2: u8,
    reserved3: u16,
    host_bus_type: [u8; 4],
    interface_type: [u8; 8],
    interface_path: __SlateRecord_edd_h_87,
    device_path: __SlateRecord_edd_h_114,
    reserved4: u8,
    checksum: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_edd_h_87 {
    isa: __SlateRecord_edd_h_88,
    pci: __SlateRecord_edd_h_93,
    ibnd: __SlateRecord_edd_h_101,
    xprs: __SlateRecord_edd_h_104,
    htpt: __SlateRecord_edd_h_107,
    unknown: __SlateRecord_edd_h_110,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_88 {
    base_address: u16,
    reserved1: u16,
    reserved2: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_93 {
    bus: u8,
    slot: u8,
    function: u8,
    channel: u8,
    reserved: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_101 {
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_104 {
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_107 {
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_110 {
    reserved: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_edd_h_114 {
    ata: __SlateRecord_edd_h_115,
    atapi: __SlateRecord_edd_h_122,
    scsi: __SlateRecord_edd_h_130,
    usb: __SlateRecord_edd_h_136,
    i1394: __SlateRecord_edd_h_140,
    fibre: __SlateRecord_edd_h_144,
    i2o: __SlateRecord_edd_h_148,
    raid: __SlateRecord_edd_h_152,
    sata: __SlateRecord_edd_h_157,
    unknown: __SlateRecord_edd_h_164,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_115 {
    device: u8,
    reserved1: u8,
    reserved2: u16,
    reserved3: u32,
    reserved4: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_122 {
    device: u8,
    lun: u8,
    reserved1: u8,
    reserved2: u8,
    reserved3: u32,
    reserved4: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_130 {
    id: u16,
    lun: u64,
    reserved1: u16,
    reserved2: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_136 {
    serial_number: u64,
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_140 {
    eui: u64,
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_144 {
    wwid: u64,
    lun: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_148 {
    identity_tag: u64,
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_152 {
    array_number: u32,
    reserved1: u32,
    reserved2: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_157 {
    device: u8,
    reserved1: u8,
    reserved2: u16,
    reserved3: u32,
    reserved4: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_164 {
    reserved1: u64,
    reserved2: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct edd_info {
    device: u8,
    version: u8,
    interface_support: u16,
    legacy_max_cylinder: u16,
    legacy_max_head: u8,
    legacy_sectors_per_track: u8,
    params: edd_device_params,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct boot_e820_entry {
    addr: u64,
    size: u64,
    r#type: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct screen_info {
    orig_x: u8,
    orig_y: u8,
    ext_mem_k: u16,
    orig_video_page: u16,
    orig_video_mode: u8,
    orig_video_cols: u8,
    flags: u8,
    unused2: u8,
    orig_video_ega_bx: u16,
    unused3: u16,
    orig_video_lines: u8,
    orig_video_isVGA: u8,
    orig_video_points: u16,
    lfb_width: u16,
    lfb_height: u16,
    lfb_depth: u16,
    lfb_base: u32,
    lfb_size: u32,
    cl_magic: u16,
    cl_offset: u16,
    lfb_linelength: u16,
    red_size: u8,
    red_pos: u8,
    green_size: u8,
    green_pos: u8,
    blue_size: u8,
    blue_pos: u8,
    rsvd_size: u8,
    rsvd_pos: u8,
    vesapm_seg: u16,
    vesapm_off: u16,
    pages: u16,
    vesa_attributes: u16,
    capabilities: u32,
    ext_lfb_base: u32,
    _reserved: [u8; 2],
}

// Monochrome Text Display
// CGA Display
// EGA/VGA in Monochrome Mode
// EGA in Color Mode
// VGA+ in Color Mode
// VESA VGA in graphic mode
// ACER PICA-61 local S3 video
// MIPS Magnum 4000 G364 video
// Various SGI graphics hardware
// DEC TGA
// Sun frame buffer.
// Sun PCI based frame buffer.
// PowerMacintosh frame buffer.
// EFI graphic mode
// Frame buffer base is 64-bit
#[repr(C)]
#[derive(Clone, Copy)]
struct apm_bios_info {
    version: u16,
    cseg: u16,
    offset: u32,
    cseg_16: u16,
    dseg: u16,
    flags: u16,
    cseg_len: u16,
    cseg_16_len: u16,
    dseg_len: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ist_info {
    signature: u32,
    command: u32,
    event: u32,
    perf_level: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct edid_info {
    dummy: [u8; 128],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct setup_header {
    setup_sects: u8,
    root_flags: u16,
    syssize: u32,
    ram_size: u16,
    vid_mode: u16,
    root_dev: u16,
    boot_flag: u16,
    jump: u16,
    header: u32,
    version: u16,
    realmode_swtch: u32,
    start_sys_seg: u16,
    kernel_version: u16,
    type_of_loader: u8,
    loadflags: u8,
    setup_move_size: u16,
    code32_start: u32,
    ramdisk_image: u32,
    ramdisk_size: u32,
    bootsect_kludge: u32,
    heap_end_ptr: u16,
    ext_loader_ver: u8,
    ext_loader_type: u8,
    cmd_line_ptr: u32,
    initrd_addr_max: u32,
    kernel_alignment: u32,
    relocatable_kernel: u8,
    min_alignment: u8,
    xloadflags: u16,
    cmdline_size: u32,
    hardware_subarch: u32,
    hardware_subarch_data: u64,
    payload_offset: u32,
    payload_length: u32,
    setup_data: u64,
    pref_address: u64,
    init_size: u32,
    handover_offset: u32,
    kernel_info_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sys_desc_table {
    length: u16,
    table: [u8; 14],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct olpc_ofw_header {
    ofw_magic: u32,
    ofw_version: u32,
    cif_handler: u32,
    irq_desc_table: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct efi_info {
    efi_loader_signature: u32,
    efi_systab: u32,
    efi_memdesc_size: u32,
    efi_memdesc_version: u32,
    efi_memmap: u32,
    efi_memmap_size: u32,
    efi_systab_hi: u32,
    efi_memmap_hi: u32,
}

// This is the maximum number of entries in struct boot_params::e820_table
// (the zeropage), which is part of the x86 boot protocol ABI:
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct boot_params {
    screen_info: screen_info,
    apm_bios_info: apm_bios_info,
    _pad2: [u8; 4],
    tboot_addr: u64,
    ist_info: ist_info,
    acpi_rsdp_addr: u64,
    _pad3: [u8; 8],
    hd0_info: [u8; 16],
    hd1_info: [u8; 16],
    sys_desc_table: sys_desc_table,
    olpc_ofw_header: olpc_ofw_header,
    ext_ramdisk_image: u32,
    ext_ramdisk_size: u32,
    ext_cmd_line_ptr: u32,
    _pad4: [u8; 112],
    cc_blob_address: u32,
    edid_info: edid_info,
    efi_info: efi_info,
    alt_mem_k: u32,
    scratch: u32,
    e820_entries: u8,
    eddbuf_entries: u8,
    edd_mbr_sig_buf_entries: u8,
    kbd_status: u8,
    secure_boot: u8,
    _pad5: [u8; 2],
    sentinel: u8,
    _pad6: [u8; 1],
    hdr: setup_header,
    _pad7: [u8; 36],
    edd_mbr_sig_buffer: [u32; 16],
    e820_table: [boot_e820_entry; 128],
    _pad8: [u8; 48],
    eddbuf: [edd_info; 6],
    _pad9: [u8; 276],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct port_io_ops {
    f_inb: Option<unsafe extern "C" fn(u16) -> u8>,
    f_outb: Option<unsafe extern "C" fn(u8, u16)>,
    f_outw: Option<unsafe extern "C" fn(u16, u16)>,
}

// Redirect port I/O operations via pio_ops callbacks.
// TDX guests override these callbacks with TDX-specific helpers.
#[repr(C)]
#[derive(Clone, Copy)]
struct biosregs {
    __slate_anon_0: __SlateRecord_boot_h_205,
}

impl biosregs {
    const ZERO: Self = Self {
        __slate_anon_0: __SlateRecord_boot_h_205::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_boot_h_205 {
    __slate_anon_0: __SlateRecord_boot_h_206,
    __slate_anon_1: __SlateRecord_boot_h_219,
    __slate_anon_2: __SlateRecord_boot_h_232,
}

impl __SlateRecord_boot_h_205 {
    const ZERO: Self = Self {
        __slate_anon_0: __SlateRecord_boot_h_206::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_boot_h_206 {
    edi: u32,
    esi: u32,
    ebp: u32,
    _esp: u32,
    ebx: u32,
    edx: u32,
    ecx: u32,
    eax: u32,
    _fsgs: u32,
    _dses: u32,
    eflags: u32,
}

impl __SlateRecord_boot_h_206 {
    const ZERO: Self = Self {
        edi: 0u32,
        esi: 0u32,
        ebp: 0u32,
        _esp: 0u32,
        ebx: 0u32,
        edx: 0u32,
        ecx: 0u32,
        eax: 0u32,
        _fsgs: 0u32,
        _dses: 0u32,
        eflags: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_boot_h_219 {
    di: u16,
    hdi: u16,
    si: u16,
    hsi: u16,
    bp: u16,
    hbp: u16,
    _sp: u16,
    _hsp: u16,
    bx: u16,
    hbx: u16,
    dx: u16,
    hdx: u16,
    cx: u16,
    hcx: u16,
    ax: u16,
    hax: u16,
    gs: u16,
    fs: u16,
    es: u16,
    ds: u16,
    flags: u16,
    hflags: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_boot_h_232 {
    dil: u8,
    dih: u8,
    edi2: u8,
    edi3: u8,
    sil: u8,
    sih: u8,
    esi2: u8,
    esi3: u8,
    bpl: u8,
    bph: u8,
    ebp2: u8,
    ebp3: u8,
    _spl: u8,
    _sph: u8,
    _esp2: u8,
    _esp3: u8,
    bl: u8,
    bh: u8,
    ebx2: u8,
    ebx3: u8,
    dl: u8,
    dh: u8,
    edx2: u8,
    edx3: u8,
    cl: u8,
    ch: u8,
    ecx2: u8,
    ecx3: u8,
    al: u8,
    ah: u8,
    eax2: u8,
    eax3: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mode_info {
    mode: u16,
    x: u16,
    y: u16,
    depth: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct card_info {
    card_name: *const i8,
    set_mode: Option<unsafe extern "C" fn(*mut mode_info) -> i32>,
    probe: Option<unsafe extern "C" fn() -> i32>,
    modes: *mut mode_info,
    nmodes: i32,
    r#unsafe: i32,
    xmode_first: u16,
    xmode_n: u16,
}

impl card_info {
    const ZERO: Self = Self {
        card_name: core::ptr::null(),
        set_mode: None,
        probe: None,
        modes: core::ptr::null_mut(),
        nmodes: 0i32,
        r#unsafe: 0i32,
        xmode_first: 0u16,
        xmode_n: 0u16,
    };
}

fn out_idx(v: u8, port: u16, index: u8) {
    unsafe {
        pio_ops.f_outw.unwrap()(((index as i32) + ((v as i32) << 8i32)) as u16, port)
    };
}

// Common all-VGA modes
static mut vga_modes: [mode_info; 7] = [
    mode_info {
        mode: 0x0f00u16,
        x: 80u16,
        y: 25u16,
        depth: 0u16,
    },
    mode_info {
        mode: 0x0f01u16,
        x: 80u16,
        y: 50u16,
        depth: 0u16,
    },
    mode_info {
        mode: 0x0f02u16,
        x: 80u16,
        y: 43u16,
        depth: 0u16,
    },
    mode_info {
        mode: 0x0f03u16,
        x: 80u16,
        y: 28u16,
        depth: 0u16,
    },
    mode_info {
        mode: 0x0f05u16,
        x: 80u16,
        y: 30u16,
        depth: 0u16,
    },
    mode_info {
        mode: 0x0f06u16,
        x: 80u16,
        y: 34u16,
        depth: 0u16,
    },
    mode_info {
        mode: 0x0f07u16,
        x: 80u16,
        y: 60u16,
        depth: 0u16,
    },
];

static mut ega_modes: [mode_info; 2] = [
    mode_info {
        mode: 0x0f00u16,
        x: 80u16,
        y: 25u16,
        depth: 0u16,
    },
    mode_info {
        mode: 0x0f01u16,
        x: 80u16,
        y: 43u16,
        depth: 0u16,
    },
];

static mut cga_modes: [mode_info; 1] = [
    mode_info {
        mode: 0x0f00u16,
        x: 80u16,
        y: 25u16,
        depth: 0u16,
    },
];

#[used(compiler)]
#[unsafe(link_section = ".videocards")]
static mut video_vga: card_info = card_info {
    card_name: c"VGA".as_ptr(),
    set_mode: Some(vga_set_mode),
    probe: Some(vga_probe),
    ..card_info::ZERO
};

/// Set basic 80x25 mode
fn vga_set_basic_mode() -> u8 {
    let mut ireg: biosregs = biosregs::ZERO;
    let mut oreg: biosregs = biosregs::ZERO;
    unsafe { initregs(core::ptr::addr_of_mut!(ireg)) };
    // Query current mode
    ireg.__slate_anon_0.__slate_anon_1.ax = 0x0f00;
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::addr_of_mut!(oreg),
        )
    };
    let mut mode: u8 = unsafe { oreg.__slate_anon_0.__slate_anon_2.al };
    if (mode as i32) != 3 && (mode as i32) != 7 {
        mode = 3;
    }
    // Set the mode
    ireg.__slate_anon_0.__slate_anon_1.ax = mode as u16; // AH=0: set mode
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::null_mut::<biosregs>(),
        )
    };
    unsafe {
        do_restore = 1;
    }
    mode
}

fn vga_set_8font() {
    // Set 8x8 font - 80x43 on EGA, 80x50 on VGA
    let mut ireg: biosregs = biosregs::ZERO;
    unsafe { initregs(core::ptr::addr_of_mut!(ireg)) };
    // Set 8x8 font
    ireg.__slate_anon_0.__slate_anon_1.ax = 0x1112;
    // ireg.bl = 0;
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::null_mut::<biosregs>(),
        )
    };
    // Use alternate print screen
    ireg.__slate_anon_0.__slate_anon_1.ax = 0x1200;
    ireg.__slate_anon_0.__slate_anon_2.bl = 0x20;
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::null_mut::<biosregs>(),
        )
    };
    // Turn off cursor emulation
    ireg.__slate_anon_0.__slate_anon_1.ax = 0x1201;
    ireg.__slate_anon_0.__slate_anon_2.bl = 0x34;
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::null_mut::<biosregs>(),
        )
    };
    // Cursor is scan lines 6-7
    ireg.__slate_anon_0.__slate_anon_1.ax = 0x0100;
    ireg.__slate_anon_0.__slate_anon_1.cx = 0x0607;
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::null_mut::<biosregs>(),
        )
    };
}

fn vga_set_14font() {
    // Set 9x14 font - 80x28 on VGA
    let mut ireg: biosregs = biosregs::ZERO;
    unsafe { initregs(core::ptr::addr_of_mut!(ireg)) };
    // Set 9x14 font
    ireg.__slate_anon_0.__slate_anon_1.ax = 0x1111;
    // ireg.bl = 0;
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::null_mut::<biosregs>(),
        )
    };
    // Turn off cursor emulation
    ireg.__slate_anon_0.__slate_anon_1.ax = 0x1201;
    ireg.__slate_anon_0.__slate_anon_2.bl = 0x34;
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::null_mut::<biosregs>(),
        )
    };
    // Cursor is scan lines 11-12
    ireg.__slate_anon_0.__slate_anon_1.ax = 0x0100;
    ireg.__slate_anon_0.__slate_anon_1.cx = 0x0b0c;
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::null_mut::<biosregs>(),
        )
    };
}

fn vga_set_80x43() {
    // Set 80x43 mode on VGA (not EGA)
    let mut ireg: biosregs = biosregs::ZERO;
    unsafe { initregs(core::ptr::addr_of_mut!(ireg)) };
    // Set 350 scans
    ireg.__slate_anon_0.__slate_anon_1.ax = 0x1201;
    ireg.__slate_anon_0.__slate_anon_2.bl = 0x30;
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::null_mut::<biosregs>(),
        )
    };
    // Reset video mode
    ireg.__slate_anon_0.__slate_anon_1.ax = 0x0003;
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::null_mut::<biosregs>(),
        )
    };
    vga_set_8font();
}

/// I/O address of the VGA CRTC
#[unsafe(no_mangle)]
extern "C" fn vga_crtc() -> u16 {
    (if (unsafe { pio_ops.f_inb.unwrap()(0x3ccu16) as i32 }) & 1 != 0 {
        0x3d4i32
    } else {
        0x3b4i32
    }) as u16
}

fn vga_set_480_scanlines() {
    // CRTC base address
    // CRTC miscellaneous output register
    let crtc: u16 = vga_crtc();
    out_idx(0x0cu8, crtc, 0x11u8); // Vertical sync end, unlock CR0-7
    out_idx(0x0bu8, crtc, 0x06u8); // Vertical total
    out_idx(0x3eu8, crtc, 0x07u8); // Vertical overflow
    out_idx(234u8, crtc, 0x10u8); // Vertical sync start
    out_idx(223u8, crtc, 0x12u8); // Vertical display end
    out_idx(231u8, crtc, 0x15u8); // Vertical blank start
    out_idx(0x04u8, crtc, 0x16u8); // Vertical blank end
    let mut csel: u8 = unsafe { pio_ops.f_inb.unwrap()(0x3ccu16) };
    csel = ((csel as i32) & 0x0d) as u8;
    csel = ((csel as i32) | 0xe2) as u8;
    unsafe { pio_ops.f_outb.unwrap()(csel, 0x3c2u16) };
}

fn vga_set_vertical_end(lines: i32) {
    // CRTC base address
    // CRTC overflow register
    let end: i32 = lines - 1;
    let crtc: u16 = vga_crtc();
    let ovfw: u8 = (0x3c | end >> 8i32 - 1i32 & 0x02 | end >> 9i32 - 6i32 & 0x40) as u8;
    out_idx(ovfw, crtc, 0x07u8); // Vertical overflow
    out_idx(end as u8, crtc, 0x12u8); // Vertical display end
}

fn vga_set_80x30() {
    vga_set_480_scanlines();
    vga_set_vertical_end(30i32 * 16i32);
}

fn vga_set_80x34() {
    vga_set_480_scanlines();
    vga_set_14font();
    vga_set_vertical_end(34i32 * 14i32);
}

fn vga_set_80x60() {
    vga_set_480_scanlines();
    vga_set_8font();
    vga_set_vertical_end(60i32 * 8i32);
}

#[unsafe(link_section = ".text.slate_distinct.video_vga.vga_set_mode")]
extern "C" fn vga_set_mode(mode: *mut mode_info) -> i32 {
    // Set the basic mode
    vga_set_basic_mode();
    // Override a possibly broken BIOS
    unsafe {
        force_x = (*mode).x as i32;
        force_y = (*mode).y as i32;
    }
    match unsafe { (*mode).mode as i32 } {
        0x0f00 => {}
        0x0f01 => {
            vga_set_8font();
        }
        0x0f02 => {
            vga_set_80x43();
        }
        0x0f03 => {
            vga_set_14font();
        }
        0x0f05 => {
            vga_set_80x30();
        }
        0x0f06 => {
            vga_set_80x34();
        }
        0x0f07 => {
            vga_set_80x60();
        }
        _ => {}
    }
    0
}

/// Note: this probe includes basic information required by all
/// systems.  It should be executed first, by making sure
/// video-vga.c is listed first in the Makefile.
#[unsafe(link_section = ".text.slate_distinct.video_vga.vga_probe")]
extern "C" fn vga_probe() -> i32 {
    let mut ireg: biosregs = biosregs::ZERO;
    let mut oreg: biosregs = biosregs::ZERO;
    unsafe { initregs(core::ptr::addr_of_mut!(ireg)) };
    ireg.__slate_anon_0.__slate_anon_1.ax = 0x1200;
    ireg.__slate_anon_0.__slate_anon_2.bl = 0x10; // Check EGA/VGA
    unsafe {
        intcall(
            0x10u8,
            core::ptr::addr_of_mut!(ireg) as *const biosregs,
            core::ptr::addr_of_mut!(oreg),
        )
    };
    unsafe {
        boot_params.screen_info.orig_video_ega_bx = oreg.__slate_anon_0.__slate_anon_1.bx;
    }
    // If we have MDA/CGA/HGC then BL will be unchanged at 0x10
    if (unsafe { oreg.__slate_anon_0.__slate_anon_2.bl as i32 }) != 0x10 {
        // EGA/VGA
        ireg.__slate_anon_0.__slate_anon_1.ax = 0x1a00;
        unsafe {
            intcall(
                0x10u8,
                core::ptr::addr_of_mut!(ireg) as *const biosregs,
                core::ptr::addr_of_mut!(oreg),
            )
        };
        if (unsafe { oreg.__slate_anon_0.__slate_anon_2.al as i32 }) == 0x1a {
            unsafe {
                adapter = ADAPTER_VGA;
                boot_params.screen_info.orig_video_isVGA = 1;
            }
        } else {
            unsafe {
                adapter = ADAPTER_EGA;
            }
        }
    } else {
        unsafe {
            adapter = ADAPTER_CGA;
        }
    }
    unsafe {
        video_vga.modes = mode_lists[adapter as usize];
        video_vga.card_name = card_name[adapter as usize];
    }
    unsafe { mode_count[adapter as usize] }
}

static mut card_name: [*const i8; 3] = [
    c"CGA/MDA/HGC".as_ptr(),
    c"EGA".as_ptr(),
    c"VGA".as_ptr(),
];

static mut mode_lists: [*mut mode_info; 3] = [
    core::ptr::addr_of_mut!(cga_modes) as *mut mode_info,
    core::ptr::addr_of_mut!(ega_modes) as *mut mode_info,
    core::ptr::addr_of_mut!(vga_modes) as *mut mode_info,
];

static mut mode_count: [i32; 3] = [
    ((core::mem::size_of::<[mode_info; 1]>() as u32)
        / (core::mem::size_of::<mode_info>() as u32)) as i32,
    ((core::mem::size_of::<[mode_info; 2]>() as u32)
        / (core::mem::size_of::<mode_info>() as u32)) as i32,
    ((core::mem::size_of::<[mode_info; 7]>() as u32)
        / (core::mem::size_of::<mode_info>() as u32)) as i32,
];
