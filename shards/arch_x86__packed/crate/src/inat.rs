
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! x86 instruction attribute tables
//!
//! Written by Masami Hiramatsu <mhiramat@redhat.com>
//! kcsan_check_read - check regular read access for races
//!
//! @ptr: address of access
//! @size: size of access
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! Legacy last prefixes
//! REX2 M0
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
// VEX bit flags
// VEX3 Byte2
// VEX bit fields
// EVEX Byte1
// VEX3 Byte1
// VEX2.M always 1
// VEX3 Byte2, VEX2 Byte1
// XOP Byte2
// XOP Byte3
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
macro_rules! INAT_ESC_MASK {
    () => {
        (1i32 << 2i32).wrapping_sub(1) << 0i32.wrapping_add(5i32)
    };
}

/// Escape opcodes
macro_rules! INAT_ESC_OFFS {
    () => {
        0i32.wrapping_add(5i32)
    };
}

macro_rules! INAT_GRP_MASK {
    () => {
        (1i32 << 5i32).wrapping_sub(1) << 0i32.wrapping_add(5i32).wrapping_add(2)
    };
}

/// Group opcodes (1-16)
macro_rules! INAT_GRP_OFFS {
    () => {
        0i32.wrapping_add(5i32).wrapping_add(2)
    };
}

const INAT_LSTPFX_MAX: i32 = 3i32;

macro_rules! INAT_PFX_MASK {
    () => {
        (1i32 << 5i32).wrapping_sub(1) << 0i32
    };
}

macro_rules! INAT_VARIANT {
    () => {
        1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2)
                .wrapping_add(5)
                .wrapping_add(3)
                .wrapping_add(4)
    };
}

macro_rules! X86_MODRM_REG {
    ($modrm:expr) => {
        ((($modrm) as i32) & 0x38) >> 3i32
    };
}

const X86_VEX_M_MAX: i32 = 0x1fi32;

const X86_XOP_M_MAX: i32 = 0x1fi32;

const X86_XOP_M_MIN: i32 = 0x08i32;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

// 0x66
//
// LPFX1
// 0xF3
//
// LPFX2
// 0xF2
//
// LPFX3
// Other Legacy prefixes
// 0xF0
// 0x2E
// 0x3E
// 0x26
// 0x64
// 0x65
// 0x36
// 0x67
// x86-64 REX prefix
// 0x4X
// AVX VEX prefixes
// 2-bytes VEX prefix
// 3-bytes VEX prefix
// EVEX prefix
// x86-64 REX2 prefix
// 0xD5
// AMD XOP prefix
// 0x8F
// Immediate size
// Immediates
// Attribute making macros for attribute tables
fn inat_last_prefix_id(attr: u32) -> i32 {
    if attr & (INAT_PFX_MASK!() as u32) > (INAT_LSTPFX_MAX as u32) {
        return 0;
    } else {
        return (attr & (INAT_PFX_MASK!() as u32)) as i32;
    }
}

fn inat_escape_id(attr: u32) -> i32 {
    ((attr & (INAT_ESC_MASK!() as u32)) >> INAT_ESC_OFFS!()) as i32
}

fn inat_is_group(attr: u32) -> i32 {
    (attr & (INAT_GRP_MASK!() as u32)) as i32
}

fn inat_group_id(attr: u32) -> i32 {
    ((attr & (INAT_GRP_MASK!() as u32)) >> INAT_GRP_OFFS!()) as i32
}

fn inat_group_common_attribute(attr: u32) -> i32 {
    (attr & (!INAT_GRP_MASK!() as u32)) as i32
}

fn inat_has_variant(attr: u32) -> i32 {
    (attr & (INAT_VARIANT!() as u32)) as i32
}

#[unsafe(no_mangle)]
static inat_primary_table: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[0] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[1] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[2] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[3] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[4] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32))
            as u32;
        __t0[5] = (6i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32))
            as u32;
        __t0[6] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[7] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[8] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[9] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[10] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[11] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[12] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[13] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[14] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[15] = (1i32 << 0i32.wrapping_add(5i32)) as u32;
        __t0[16] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[18] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[19] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[20] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[21] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[22] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[23] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[24] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[25] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[26] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[27] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[28] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[29] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[30] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[31] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[32] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[33] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[34] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[35] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[36] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[37] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[38] = (7i32 << 0i32) as u32;
        __t0[39] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[40] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[41] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[42] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[43] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[44] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[45] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[46] = (5i32 << 0i32) as u32;
        __t0[47] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[48] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[49] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[50] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[51] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[52] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[53] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[54] = (10i32 << 0i32) as u32;
        __t0[55] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[56] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[57] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[58] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[59] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[60] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[61] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[62] = (6i32 << 0i32) as u32;
        __t0[63] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[64] = (12i32 << 0i32) as u32;
        __t0[65] = (12i32 << 0i32) as u32;
        __t0[66] = (12i32 << 0i32) as u32;
        __t0[67] = (12i32 << 0i32) as u32;
        __t0[68] = (12i32 << 0i32) as u32;
        __t0[69] = (12i32 << 0i32) as u32;
        __t0[70] = (12i32 << 0i32) as u32;
        __t0[71] = (12i32 << 0i32) as u32;
        __t0[72] = (12i32 << 0i32) as u32;
        __t0[73] = (12i32 << 0i32) as u32;
        __t0[74] = (12i32 << 0i32) as u32;
        __t0[75] = (12i32 << 0i32) as u32;
        __t0[76] = (12i32 << 0i32) as u32;
        __t0[77] = (12i32 << 0i32) as u32;
        __t0[78] = (12i32 << 0i32) as u32;
        __t0[79] = (12i32 << 0i32) as u32;
        __t0[80] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[82] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[83] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[84] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[85] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[86] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[87] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[88] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[89] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[90] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[91] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[92] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[93] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[94] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[95] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[96] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[97] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[98] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32) | 15i32 << 0i32) as u32;
        __t0[99] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[100] = (8i32 << 0i32) as u32;
        __t0[101] = (9i32 << 0i32) as u32;
        __t0[102] = (1i32 << 0i32) as u32;
        __t0[103] = (11i32 << 0i32) as u32;
        __t0[104] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[105] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[106] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)) as u32;
        __t0[107] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[112] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[113] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[114] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[115] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[116] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[117] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[118] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[119] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[120] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[121] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[122] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[123] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[124] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[125] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[126] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[127] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[128] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[129] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[130] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(11i32)) as u32;
        __t0[131] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[132] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[133] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[134] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[135] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[136] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[137] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[138] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[139] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[140] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[141] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[142] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[143] = (2i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32) | 17i32 << 0i32) as u32;
        __t0[154] = (5i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(11i32)) as u32;
        __t0[156] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[157] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[160] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[161] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[162] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[163] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[164] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[165] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[166] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[167] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[168] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[169] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[170] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[171] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[172] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[173] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[174] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[175] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[176] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[177] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[178] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[179] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[180] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[181] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[182] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[183] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[184] = (7i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[185] = (7i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[186] = (7i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[187] = (7i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[188] = (7i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[189] = (7i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[190] = (7i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[191] = (7i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[192] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[193] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[194] = (2i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)) as u32;
        __t0[196] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32) | 14i32 << 0i32) as u32;
        __t0[197] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32) | 13i32 << 0i32) as u32;
        __t0[198] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (4i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[199] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (5i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[200] = (2i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(2i32)) as u32;
        __t0[201] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[202] = (2i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[205] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32;
        __t0[206] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(11i32)) as u32;
        __t0[208] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[209] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[210] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[211] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[212] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(11i32)) as u32;
        __t0[213] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 16i32 << 0i32) as u32;
        __t0[216] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[217] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[218] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[219] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[220] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[221] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[222] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[223] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[224] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[225] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[226] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[227] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[228] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[229] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[230] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[231] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[232] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[233] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[234] = (5i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(11i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[235] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[236] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[237] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[238] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[239] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[240] = (4i32 << 0i32) as u32;
        __t0[242] = (3i32 << 0i32 | 3i32 << 0i32) as u32;
        __t0[243] = (2i32 << 0i32 | 2i32 << 0i32) as u32;
        __t0[246] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (6i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[247] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (7i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[254] = (8i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[255] = (9i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_1: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[0] = (10i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[1] = (11i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[2] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[3] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[13] = (12i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[15] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[16] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[18] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[19] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[20] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[21] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[22] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[23] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[24] = (13i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[26] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[27] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[28] = (14i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[30] = (15i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[31] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[32] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[33] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[34] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[35] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[40] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[41] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[42] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[43] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[44] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[45] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[46] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[47] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[48] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[49] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[50] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[51] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[52] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[53] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[55] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(8i32)) as u32;
        __t0[56] = (2i32 << 0i32.wrapping_add(5i32)) as u32;
        __t0[58] = (3i32 << 0i32.wrapping_add(5i32)) as u32;
        __t0[64] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[65] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[66] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[67] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[68] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[69] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[70] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[71] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[72] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[73] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[74] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[75] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[76] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[77] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[78] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[79] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[80] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[82] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[83] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[84] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[85] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[86] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[87] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[88] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[89] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[90] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[91] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[92] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[93] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[94] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[95] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[96] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[97] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[98] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[99] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[100] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[101] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[102] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[103] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[104] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[105] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[106] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[107] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[108] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[109] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[110] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[111] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[112] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[113] = (16i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[114] = (17i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[115] = (18i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[116] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[117] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[118] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[119] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[120] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[121] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[122] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[123] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[124] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[125] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[126] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[127] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[128] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[129] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[130] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[131] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[132] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[133] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[134] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[135] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[136] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[137] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[138] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[139] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[140] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[141] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[142] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[143] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(8i32)) as u32;
        __t0[144] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[145] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[146] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[147] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[148] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[149] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[150] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[151] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[152] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[153] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[154] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[155] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[156] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[157] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[158] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[159] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[160] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[161] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[163] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[164] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[165] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[166] = (19i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[167] = (20i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[168] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[169] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(1i32)) as u32;
        __t0[171] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[172] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[173] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[174] = (21i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[175] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[176] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[177] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[178] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[179] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[180] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[181] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[182] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[183] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[184] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[185] = (22i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[186] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (23i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))) as u32;
        __t0[187] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[188] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[189] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[190] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[191] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[192] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[193] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[194] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[195] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[196] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[197] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[198] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[199] = (24i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[208] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[209] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[210] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[211] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[212] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[213] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[214] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[215] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[216] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[217] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[218] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[219] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[220] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[221] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[222] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[223] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[224] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[225] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[226] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[227] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[228] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[229] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[230] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[231] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[232] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[233] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[234] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[235] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[236] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[237] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[238] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[239] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[240] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[241] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[242] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[243] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[244] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[245] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[246] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[247] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[248] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[249] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[250] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[251] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[252] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[253] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[254] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_1_1: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[16] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[18] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[19] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[20] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[21] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[22] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[23] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[26] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[27] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[40] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[41] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[42] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[43] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[44] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[45] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[46] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[47] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[65] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[66] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[68] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[69] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[70] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[71] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[74] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[75] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[80] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[84] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[85] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[86] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[87] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[88] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[89] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[90] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[91] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[92] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[93] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[94] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[95] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[96] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[97] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[98] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[99] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[100] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[101] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[102] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[103] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[104] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[105] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[106] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[107] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[108] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[109] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[110] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[111] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[112] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[116] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[117] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[118] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[120] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[121] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[122] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[123] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[124] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[125] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[126] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[127] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[144] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[145] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[146] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[147] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[152] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[153] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[188] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[189] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[194] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[196] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[197] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[198] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[208] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[209] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[210] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[211] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[212] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[213] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[214] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[215] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[216] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[217] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[218] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[219] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[220] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[221] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[222] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[223] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[224] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[225] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[226] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[227] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[228] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[229] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[230] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[231] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[232] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[233] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[234] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[235] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[236] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[237] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[238] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[239] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[241] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[242] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[243] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[244] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[245] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[246] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[247] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[248] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[249] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[250] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[251] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[252] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[253] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[254] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_1_2: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[16] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[18] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[22] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[26] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[27] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[42] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[44] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[45] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[82] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[83] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[88] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[89] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[90] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[91] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[92] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[93] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[94] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[95] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[111] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[112] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[120] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[121] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[122] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[123] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[126] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[127] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[184] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[188] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[189] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[194] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[214] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[230] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_1_3: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[16] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[18] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[26] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[27] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[42] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[44] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[45] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[88] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[89] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[90] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[92] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[93] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[94] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[95] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[111] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[112] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[120] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[121] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[122] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[123] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[124] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[125] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[127] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[146] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[147] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[188] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[189] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[194] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[208] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[214] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[230] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[240] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_2: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[0] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[1] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[2] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[3] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[4] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[5] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[6] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[7] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[8] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[9] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[10] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[11] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[12] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[13] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[14] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[15] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[16] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[18] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[19] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[20] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[21] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[22] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[23] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[24] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[25] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[26] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[27] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[28] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[29] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[30] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[31] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[32] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[33] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[34] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[35] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[36] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[37] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[38] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[39] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[40] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[41] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[42] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[43] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[44] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[45] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[46] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[47] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[48] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[49] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[50] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[51] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[52] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[53] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[54] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[55] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[56] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[57] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[58] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[59] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[60] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[61] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[62] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[63] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[64] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[65] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[66] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[67] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[68] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[69] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[70] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[71] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[73] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[75] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[76] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[77] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[78] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[79] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[80] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[82] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[83] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[84] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[85] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[88] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[89] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[90] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[91] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[92] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[94] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[98] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[99] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[100] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[101] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[102] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[104] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[108] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[112] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[113] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[114] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[115] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[117] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[118] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[119] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[120] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[121] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[122] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[123] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[124] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[125] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[126] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[127] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[128] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[129] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[130] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[131] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[136] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[137] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[138] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[139] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[140] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[141] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[142] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[143] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[144] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[145] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[146] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[147] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[150] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[151] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[152] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[153] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[154] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[155] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[156] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[157] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[158] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[159] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[160] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[161] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[162] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[163] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[166] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[167] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[168] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[169] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[170] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[171] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[172] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[173] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[174] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[175] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[176] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[177] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[180] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[181] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[182] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[183] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[184] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[185] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[186] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[187] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[188] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[189] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[190] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[191] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[196] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[198] = (25i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[199] = (26i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[200] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[201] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[202] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[203] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[204] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[205] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[207] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[210] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[211] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[216] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[218] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[219] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[220] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[221] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[222] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[223] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[224] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[225] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[226] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[227] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[228] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[229] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[230] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[231] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[232] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[233] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[234] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[235] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[236] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[237] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[238] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[239] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[240] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[241] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[242] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[243] = (27i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[245] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[246] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[247] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[248] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[249] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[250] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[251] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[252] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_2_1: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[0] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[1] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[2] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[3] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[4] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[5] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[6] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[7] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[8] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[9] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[10] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[11] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[12] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[13] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[14] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[15] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[16] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[18] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[19] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[20] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[21] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[22] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[23] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[24] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[25] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[26] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[27] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[28] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[29] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[30] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[31] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[32] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[33] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[34] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[35] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[36] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[37] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[38] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[39] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[40] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[41] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[42] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[43] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[44] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[45] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[46] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[47] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[48] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[49] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[50] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[51] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[52] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[53] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[54] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[55] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[56] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[57] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[58] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[59] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[60] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[61] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[62] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[63] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[64] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[65] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[66] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[67] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[68] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[69] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[70] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[71] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[73] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[75] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[76] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[77] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[78] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[79] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[80] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[82] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[83] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[84] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[85] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[88] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[89] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[90] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[91] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[94] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[98] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[99] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[100] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[101] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[102] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[108] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[112] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[113] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[114] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[115] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[117] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[118] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[119] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[120] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[121] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[122] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[123] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[124] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[125] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[126] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[127] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[128] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[129] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[130] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[131] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[136] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[137] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[138] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[139] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[140] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[141] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[142] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[143] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[144] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[145] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[146] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[147] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[150] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[151] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[152] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[153] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[154] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[155] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[156] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[157] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[158] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[159] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[160] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[161] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[162] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[163] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[166] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[167] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[168] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[169] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[170] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[171] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[172] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[173] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[174] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[175] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[176] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[177] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[180] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[181] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[182] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[183] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[184] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[185] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[186] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[187] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[188] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[189] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[190] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[191] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[196] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[200] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[202] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[203] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[204] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[205] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[207] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[210] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[211] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[218] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[219] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[220] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[221] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[222] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[223] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[224] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[225] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[226] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[227] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[228] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[229] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[230] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[231] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[232] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[233] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[234] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[235] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[236] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[237] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[238] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[239] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[240] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[241] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[245] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[246] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[247] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[248] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[252] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_2_2: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[16] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[18] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[19] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[20] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[21] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[32] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[33] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[34] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[35] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[36] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[37] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[38] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[39] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[40] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[41] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[42] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[48] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[49] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[50] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[51] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[52] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[53] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[56] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[57] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[58] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[75] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[80] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[82] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[92] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[94] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[114] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[176] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[177] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[210] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[211] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[216] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[218] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[220] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[221] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[222] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[223] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[245] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[246] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[247] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[248] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[250] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[251] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0[252] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_2_3: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[73] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[75] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[80] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[82] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[83] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[92] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[94] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[104] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[114] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[154] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[155] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[170] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[171] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[176] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[203] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[204] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[205] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[218] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[240] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[241] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[245] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[246] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[247] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[248] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[252] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_3: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[0] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[1] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[2] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[3] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[4] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[5] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[6] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[8] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[9] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[10] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[11] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[12] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[13] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[14] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[15] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[20] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[21] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[22] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[23] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[24] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[25] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[26] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[27] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[29] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[30] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[31] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[32] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[33] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[34] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[35] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[37] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[38] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[39] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[48] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[49] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[50] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[51] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[56] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[57] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[58] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[59] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[62] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[63] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[64] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[65] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[66] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[67] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[68] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[70] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[74] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[75] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[76] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[80] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[84] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[85] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[86] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[87] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[96] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[97] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[98] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[99] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[102] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[103] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[112] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[113] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[114] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[115] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[194] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[204] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0[206] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[207] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[222] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[223] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[240] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_3_1: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[0] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[1] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[2] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[3] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[4] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[5] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[6] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[8] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[9] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[10] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[11] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[12] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[13] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[14] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[15] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[20] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[21] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[22] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[23] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[24] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[25] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[26] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[27] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[29] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[30] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[31] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[32] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[33] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[34] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[35] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[37] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[38] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[39] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[48] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[49] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[50] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[51] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[56] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[57] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[58] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[59] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[62] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[63] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[64] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[65] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[66] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[67] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[68] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[70] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[74] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[75] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0[76] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[80] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[81] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[84] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[85] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[86] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[87] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[96] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[97] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[98] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[99] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[102] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[103] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[112] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[113] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[114] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[115] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[206] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[207] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[222] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[223] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_3_2: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[194] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[240] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_escape_table_3_3: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[240] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_4: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[0] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[1] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[2] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[3] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[8] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[9] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[10] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[11] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[16] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[18] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[19] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[24] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[25] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[26] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[27] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[32] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[33] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[34] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[35] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[36] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[40] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[41] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[42] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[43] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[44] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[48] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[49] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[50] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[51] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[56] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[57] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[58] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[59] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[64] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[65] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[66] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[67] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[68] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[69] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[70] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[71] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[72] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[73] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[74] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[75] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[76] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[77] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[78] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[79] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[96] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[97] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[101] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[102] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[105] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[107] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[128] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[129] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[131] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[132] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[133] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[136] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[143] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[165] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[173] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[175] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[192] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[193] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[208] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[209] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[210] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[211] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[240] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[241] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[242] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[244] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[245] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[246] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (6i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[247] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | (7i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
                | 1i32
                    << 0i32
                        .wrapping_add(5i32)
                        .wrapping_add(2i32)
                        .wrapping_add(5i32)
                        .wrapping_add(3i32))
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[248] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[249] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[254] = (8i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[255] = (9i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_4_1: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[1] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[3] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[9] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[11] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[19] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[25] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[27] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[33] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[35] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[36] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[41] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[43] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[44] = (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[49] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[51] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[57] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[59] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[64] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[65] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[66] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[67] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[68] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[69] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[70] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[71] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[72] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[73] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[74] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[75] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[76] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[77] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[78] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[79] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[96] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[97] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[101] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[102] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[105] = (6i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[107] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[133] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[136] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[165] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[173] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[175] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[241] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[244] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[245] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(10i32)) as u32;
        __t0[248] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_4_2: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[102] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[240] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[241] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[242] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[248] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_4_3: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[64] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[65] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[66] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[67] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[68] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[69] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[70] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[71] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[72] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[73] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[74] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[75] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[76] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[77] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[78] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[79] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[248] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_5: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[16] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[29] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[42] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[44] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[45] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[46] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[47] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[88] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[89] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[90] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[91] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[92] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[93] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[94] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[95] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[110] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[120] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[121] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[122] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[123] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[124] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[125] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[126] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_5_1: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[29] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[90] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[91] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[110] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[120] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[121] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[122] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[123] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[124] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[125] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[126] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_5_2: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[16] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[17] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[42] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[44] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[45] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[81] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[88] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[89] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[90] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[91] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[92] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[93] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[94] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[95] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[120] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[121] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[123] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[125] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_5_3: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[90] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[122] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[125] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_6: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[19] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32;
        __t0[44] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[45] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[66] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[67] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[76] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[77] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[78] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[79] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[86] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[87] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[150] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[151] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[152] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[153] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[154] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[155] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[156] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[157] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[158] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[159] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[166] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[167] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[168] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[169] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[170] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[171] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[172] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[173] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[174] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[175] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[182] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[183] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[184] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[185] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[186] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[187] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[188] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[189] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[190] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[191] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[214] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0[215] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_6_1: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[19] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[44] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[45] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[66] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[67] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[76] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[77] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[78] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[79] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[150] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[151] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[152] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[153] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[154] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[155] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[156] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[157] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[158] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[159] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[166] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[167] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[168] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[169] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[170] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[171] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[172] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[173] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[174] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[175] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[182] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[183] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[184] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[185] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[186] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[187] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[188] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[189] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[190] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[191] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_6_2: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[86] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[87] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[214] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[215] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_6_3: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[86] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[87] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[214] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0[215] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_7: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[248] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_7_2: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[248] = (3i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_table_7_3: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[248] = (3i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_xop_table_0: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[133] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[134] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[135] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[142] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[143] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[149] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[150] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[151] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[158] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[159] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[162] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[163] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[166] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[182] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[192] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[193] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[194] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[195] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[204] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[205] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[206] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[207] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[236] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[237] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[238] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[239] = (1i32
            << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_xop_table_1: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[1] = (28i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[2] = (29i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[18] = (30i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[128] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[129] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[130] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[131] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[144] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[145] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[146] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[147] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[148] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[149] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[150] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[151] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[152] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[153] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[154] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[155] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[193] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[194] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[195] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[198] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[199] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[203] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[209] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[210] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[211] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[214] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[215] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[219] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[225] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[226] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[227] = (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_xop_table_2: __SlateAlign16<[u32; 256]> = __SlateAlign16(
    {
        let mut __t0: [u32; 256] = unsafe { core::mem::zeroed() };
        __t0[16] = (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0[18] = (31i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32;
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_group_table_6: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_7: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (6i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32,
        (6i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_8: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_9: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(1i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_10: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_10_3: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_11: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_11_2: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        0u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_24: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_24_1: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_24_2: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_4: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_5: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (6i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        (6i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)) as u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_16: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_16_1: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_17: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_17_1: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_18: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        0u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_18_1: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        0u32,
        0u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        (1i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_21: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_21_1: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_21_2: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_21_3: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_13: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_27: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(6i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_25: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_25_1: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_26: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_26_1: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(7i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_14: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_15: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
                .wrapping_add(4i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_15_2: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_28: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_29: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_30: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        (1i32
            << 0i32
                .wrapping_add(5i32)
                .wrapping_add(2i32)
                .wrapping_add(5i32)
                .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_group_table_31: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [
        (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        (3i32 << 0i32.wrapping_add(5i32).wrapping_add(2i32).wrapping_add(5i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
            | 1i32
                << 0i32
                    .wrapping_add(5i32)
                    .wrapping_add(2i32)
                    .wrapping_add(5i32)
                    .wrapping_add(3i32)
                    .wrapping_add(5i32)) as u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
        0u32,
    ],
);

#[unsafe(no_mangle)]
static inat_escape_tables: __SlateAlign16<[[*const u32; 4]; 4]> = __SlateAlign16(
    {
        let mut __t0: [[*const u32; 4]; 4] = unsafe { core::mem::zeroed() };
        __t0[1] = [
            core::ptr::addr_of!(inat_escape_table_1.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_1_1.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_1_2.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_1_3.0) as *const u32,
        ];
        __t0[2] = [
            core::ptr::addr_of!(inat_escape_table_2.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_2_1.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_2_2.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_2_3.0) as *const u32,
        ];
        __t0[3] = [
            core::ptr::addr_of!(inat_escape_table_3.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_3_1.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_3_2.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_3_3.0) as *const u32,
        ];
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_group_tables: __SlateAlign16<[[*const u32; 4]; 32]> = __SlateAlign16(
    {
        let mut __t0: [[*const u32; 4]; 32] = unsafe { core::mem::zeroed() };
        __t0[4] = [
            core::ptr::addr_of!(inat_group_table_4.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[5] = [
            core::ptr::addr_of!(inat_group_table_5.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[6] = [
            core::ptr::addr_of!(inat_group_table_6.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[7] = [
            core::ptr::addr_of!(inat_group_table_7.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[8] = [
            core::ptr::addr_of!(inat_group_table_8.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[9] = [
            core::ptr::addr_of!(inat_group_table_9.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[10] = [
            core::ptr::addr_of!(inat_group_table_10.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::addr_of!(inat_group_table_10_3.0) as *const u32,
        ];
        __t0[11] = [
            core::ptr::addr_of!(inat_group_table_11.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::addr_of!(inat_group_table_11_2.0) as *const u32,
            core::ptr::null::<u32>(),
        ];
        __t0[13] = [
            core::ptr::addr_of!(inat_group_table_13.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[14] = [
            core::ptr::addr_of!(inat_group_table_14.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[15] = [
            core::ptr::addr_of!(inat_group_table_15.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::addr_of!(inat_group_table_15_2.0) as *const u32,
            core::ptr::null::<u32>(),
        ];
        __t0[16] = [
            core::ptr::addr_of!(inat_group_table_16.0) as *const u32,
            core::ptr::addr_of!(inat_group_table_16_1.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[17] = [
            core::ptr::addr_of!(inat_group_table_17.0) as *const u32,
            core::ptr::addr_of!(inat_group_table_17_1.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[18] = [
            core::ptr::addr_of!(inat_group_table_18.0) as *const u32,
            core::ptr::addr_of!(inat_group_table_18_1.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[21] = [
            core::ptr::addr_of!(inat_group_table_21.0) as *const u32,
            core::ptr::addr_of!(inat_group_table_21_1.0) as *const u32,
            core::ptr::addr_of!(inat_group_table_21_2.0) as *const u32,
            core::ptr::addr_of!(inat_group_table_21_3.0) as *const u32,
        ];
        __t0[24] = [
            core::ptr::addr_of!(inat_group_table_24.0) as *const u32,
            core::ptr::addr_of!(inat_group_table_24_1.0) as *const u32,
            core::ptr::addr_of!(inat_group_table_24_2.0) as *const u32,
            core::ptr::null::<u32>(),
        ];
        __t0[25] = [
            core::ptr::addr_of!(inat_group_table_25.0) as *const u32,
            core::ptr::addr_of!(inat_group_table_25_1.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[26] = [
            core::ptr::addr_of!(inat_group_table_26.0) as *const u32,
            core::ptr::addr_of!(inat_group_table_26_1.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[27] = [
            core::ptr::addr_of!(inat_group_table_27.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[28] = [
            core::ptr::addr_of!(inat_group_table_28.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[29] = [
            core::ptr::addr_of!(inat_group_table_29.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[30] = [
            core::ptr::addr_of!(inat_group_table_30.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0[31] = [
            core::ptr::addr_of!(inat_group_table_31.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
            core::ptr::null::<u32>(),
        ];
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_avx_tables: __SlateAlign16<[[*const u32; 4]; 32]> = __SlateAlign16(
    {
        let mut __t0: [[*const u32; 4]; 32] = unsafe { core::mem::zeroed() };
        __t0[1] = [
            core::ptr::addr_of!(inat_escape_table_1.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_1_1.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_1_2.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_1_3.0) as *const u32,
        ];
        __t0[2] = [
            core::ptr::addr_of!(inat_escape_table_2.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_2_1.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_2_2.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_2_3.0) as *const u32,
        ];
        __t0[3] = [
            core::ptr::addr_of!(inat_escape_table_3.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_3_1.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_3_2.0) as *const u32,
            core::ptr::addr_of!(inat_escape_table_3_3.0) as *const u32,
        ];
        __t0[4] = [
            core::ptr::addr_of!(inat_avx_table_4.0) as *const u32,
            core::ptr::addr_of!(inat_avx_table_4_1.0) as *const u32,
            core::ptr::addr_of!(inat_avx_table_4_2.0) as *const u32,
            core::ptr::addr_of!(inat_avx_table_4_3.0) as *const u32,
        ];
        __t0[5] = [
            core::ptr::addr_of!(inat_avx_table_5.0) as *const u32,
            core::ptr::addr_of!(inat_avx_table_5_1.0) as *const u32,
            core::ptr::addr_of!(inat_avx_table_5_2.0) as *const u32,
            core::ptr::addr_of!(inat_avx_table_5_3.0) as *const u32,
        ];
        __t0[6] = [
            core::ptr::addr_of!(inat_avx_table_6.0) as *const u32,
            core::ptr::addr_of!(inat_avx_table_6_1.0) as *const u32,
            core::ptr::addr_of!(inat_avx_table_6_2.0) as *const u32,
            core::ptr::addr_of!(inat_avx_table_6_3.0) as *const u32,
        ];
        __t0[7] = [
            core::ptr::addr_of!(inat_avx_table_7.0) as *const u32,
            core::ptr::null::<u32>(),
            core::ptr::addr_of!(inat_avx_table_7_2.0) as *const u32,
            core::ptr::addr_of!(inat_avx_table_7_3.0) as *const u32,
        ];
        __t0
    },
);

#[unsafe(no_mangle)]
static inat_xop_tables: __SlateAlign16<[*const u32; 24]> = __SlateAlign16(
    {
        let mut __t0: [*const u32; 24] = unsafe { core::mem::zeroed() };
        __t0[0] = core::ptr::addr_of!(inat_xop_table_0.0) as *const u32;
        __t0[1] = core::ptr::addr_of!(inat_xop_table_1.0) as *const u32;
        __t0[2] = core::ptr::addr_of!(inat_xop_table_2.0) as *const u32;
        __t0
    },
);

// __ignore_sync_check__
// Attribute tables are generated from opcode map
/// Attribute search APIs
#[unsafe(no_mangle)]
extern "C" fn inat_get_opcode_attribute(opcode: u8) -> u32 {
    inat_primary_table.0[opcode as usize]
}

#[unsafe(no_mangle)]
extern "C" fn inat_get_last_prefix_id(last_pfx: u8) -> i32 {
    let mut lpfx_attr: u32 = 0;
    lpfx_attr = inat_get_opcode_attribute(last_pfx);
    inat_last_prefix_id(lpfx_attr)
}

#[unsafe(no_mangle)]
extern "C" fn inat_get_escape_attribute(opcode: u8, lpfx_id: i32, esc_attr: u32) -> u32 {
    let mut table: *const u32 = core::ptr::null();
    let mut n: i32 = 0;
    n = inat_escape_id(esc_attr);
    table = inat_escape_tables.0[n as usize][0];
    if ::slate_support::opaque_is_null(table) {
        return 0;
    }
    if inat_has_variant(unsafe { *table.wrapping_offset(opcode as isize) }) != 0
        && lpfx_id != 0 {
        table = inat_escape_tables.0[n as usize][lpfx_id as usize];
        if ::slate_support::opaque_is_null(table) {
            return 0;
        }
    }
    unsafe { *table.wrapping_offset(opcode as isize) }
}

#[unsafe(no_mangle)]
extern "C" fn inat_get_group_attribute(modrm: u8, lpfx_id: i32, grp_attr: u32) -> u32 {
    let mut table: *const u32 = core::ptr::null();
    let mut n: i32 = 0;
    n = inat_group_id(grp_attr);
    table = inat_group_tables.0[n as usize][0];
    if ::slate_support::opaque_is_null(table) {
        return inat_group_common_attribute(grp_attr) as u32;
    }
    if inat_has_variant(
        unsafe { *table.wrapping_offset(X86_MODRM_REG!(modrm) as isize) },
    ) != 0 && lpfx_id != 0 {
        table = inat_group_tables.0[n as usize][lpfx_id as usize];
        if ::slate_support::opaque_is_null(table) {
            return inat_group_common_attribute(grp_attr) as u32;
        }
    }
    (unsafe { *table.wrapping_offset(X86_MODRM_REG!(modrm) as isize) })
        | (inat_group_common_attribute(grp_attr) as u32)
}

#[unsafe(no_mangle)]
extern "C" fn inat_get_avx_attribute(opcode: u8, vex_m: u8, vex_p: u8) -> u32 {
    let mut table: *const u32 = core::ptr::null();
    if (vex_m as i32) > X86_VEX_M_MAX || (vex_p as i32) > INAT_LSTPFX_MAX {
        return 0;
    }
    // At first, this checks the master table
    table = inat_avx_tables.0[vex_m as usize][0];
    if ::slate_support::opaque_is_null(table) {
        return 0;
    }
    if inat_is_group(unsafe { *table.wrapping_offset(opcode as isize) }) == 0
        && vex_p != 0 {
        // If this is not a group, get attribute directly
        table = inat_avx_tables.0[vex_m as usize][vex_p as usize];
        if ::slate_support::opaque_is_null(table) {
            return 0;
        }
    }
    unsafe { *table.wrapping_offset(opcode as isize) }
}

#[unsafe(no_mangle)]
extern "C" fn inat_get_xop_attribute(opcode: u8, mut map_select: u8) -> u32 {
    let mut table: *const u32 = core::ptr::null();
    if (map_select as i32) < X86_XOP_M_MIN || (map_select as i32) > X86_XOP_M_MAX {
        return 0;
    }
    map_select = (map_select as i32).wrapping_sub(X86_XOP_M_MIN) as u8;
    // At first, this checks the master table
    table = inat_xop_tables.0[map_select as usize];
    if ::slate_support::opaque_is_null(table) {
        return 0;
    }
    unsafe { *table.wrapping_offset(opcode as isize) }
}
