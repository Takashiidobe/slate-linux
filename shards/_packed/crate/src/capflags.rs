
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! Defines x86 CPU feature bits
//! Defines VMX CPU feature bits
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
// N 32-bit words worth of info
// N 32-bit bug flags
// Intel-defined CPU features, CPUID level 0x00000001 (EDX), word 0
// "fpu" Onboard FPU
// "vme" Virtual Mode Extensions
// "de" Debugging Extensions
// "pse" Page Size Extensions
// "tsc" Time Stamp Counter
// "msr" Model-Specific Registers
// "pae" Physical Address Extensions
// "mce" Machine Check Exception
// "cx8" CMPXCHG8 instruction
// "apic" Onboard APIC
// "sep" SYSENTER/SYSEXIT
// "mtrr" Memory Type Range Registers
// "pge" Page Global Enable
// "mca" Machine Check Architecture
// "cmov" CMOV instructions (plus FCMOVcc, FCOMI with FPU)
// "pat" Page Attribute Table
// "pse36" 36-bit PSEs
// "pn" Processor serial number
// "clflush" CLFLUSH instruction
// "dts" Debug Store
// "acpi" ACPI via MSR
// "mmx" Multimedia Extensions
// "fxsr" FXSAVE/FXRSTOR, CR4.OSFXSR
// "sse"
// "sse2"
// "ss" CPU self snoop
// "ht" Hyper-Threading
// "tm" Automatic clock control
// "ia64" IA-64 processor
// "pbe" Pending Break Enable
// AMD-defined CPU features, CPUID level 0x80000001, word 1
//
// Don't duplicate feature flags which are redundant with Intel!
// "syscall" SYSCALL/SYSRET
// "mp" MP Capable
// "nx" Execute Disable
// "mmxext" AMD MMX extensions
// "fxsr_opt" FXSAVE/FXRSTOR optimizations
// "pdpe1gb" GB pages
// "rdtscp" RDTSCP
// "lm" Long Mode (x86-64, 64-bit support)
// "3dnowext" AMD 3DNow extensions
// "3dnow" 3DNow
// Transmeta-defined CPU features, CPUID level 0x80860001, word 2
// "recovery" CPU in recovery mode
// "longrun" Longrun power control
// "lrti" LongRun table interface
// Other features, Linux-defined mapping, word 3
//
// This range is used for feature bits which conflict or are synthesized
// "cxmmx" Cyrix MMX extensions
// "k6_mtrr" AMD K6 nonstandard MTRRs
// "cyrix_arr" Cyrix ARRs (= MTRRs)
// "centaur_mcr" Centaur MCRs (= MTRRs)
// Free                                 ( 3*32+ 7)
// "constant_tsc" TSC ticks at a constant rate
// free: was #define X86_FEATURE_UP	( 3*32+ 9) * "up" SMP kernel running on UP
// "art" Always running timer (ART)
// "arch_perfmon" Intel Architectural PerfMon
// "pebs" Precise-Event Based Sampling
// "bts" Branch Trace Store
// "rep_good" REP microcode works well
// "amd_lbr_v2" AMD Last Branch Record Extension Version 2
// "acc_power" AMD Accumulated Power Mechanism
// "nopl" The NOPL (0F 1F) instructions
// "xtopology" CPU topology enum extensions
// "tsc_reliable" TSC is known to be reliable
// "nonstop_tsc" TSC does not stop in C states
// "cpuid" CPU has CPUID instruction itself
// "extd_apicid" Extended APICID (8 bits)
// "amd_dcm" AMD multi-node processor
// "aperfmperf" P-State hardware coordination feedback capability (APERF/MPERF MSRs)
// "rapl" AMD/Hygon RAPL interface
// "nonstop_tsc_s3" TSC doesn't stop in S3 state
// "tsc_known_freq" TSC has known frequency
// Intel-defined CPU features, CPUID level 0x00000001 (ECX), word 4
// "pni" SSE-3
// "pclmulqdq" PCLMULQDQ instruction
// "dtes64" 64-bit Debug Store
// "monitor" MONITOR/MWAIT support
// "ds_cpl" CPL-qualified (filtered) Debug Store
// "vmx" Hardware virtualization
// "smx" Safer Mode eXtensions
// "est" Enhanced SpeedStep
// "tm2" Thermal Monitor 2
// "ssse3" Supplemental SSE-3
// "cid" Context ID
// "sdbg" Silicon Debug
// "fma" Fused multiply-add
// "cx16" CMPXCHG16B instruction
// "xtpr" Send Task Priority Messages
// "pdcm" Perf/Debug Capabilities MSR
// "pcid" Process Context Identifiers
// "dca" Direct Cache Access
// "sse4_1" SSE-4.1
// "sse4_2" SSE-4.2
// "x2apic" X2APIC
// "movbe" MOVBE instruction
// "popcnt" POPCNT instruction
// "tsc_deadline_timer" TSC deadline timer
// "aes" AES instructions
// "xsave" XSAVE/XRSTOR/XSETBV/XGETBV instructions
// "avx" Advanced Vector Extensions
// "f16c" 16-bit FP conversions
// "rdrand" RDRAND instruction
// "hypervisor" Running on a hypervisor
// VIA/Cyrix/Centaur-defined CPU features, CPUID level 0xC0000001, word 5
// "sm2" SM2 algorithm
// "sm2_en" SM2 enabled
// "rng" RNG present (xstore)
// "rng_en" RNG enabled
// "ccs" SM3 + SM4 instructions
// "ccs_en" CCS enabled
// "ace" on-CPU crypto (xcrypt)
// "ace_en" on-CPU crypto enabled
// "ace2" Advanced Cryptography Engine v2
// "ace2_en" ACE v2 enabled
// "phe" PadLock Hash Engine
// "phe_en" PHE enabled
// "pmm" PadLock Montgomery Multiplier
// "pmm_en" PMM enabled
// "rng2" RNG v2
// "rng2_en" RNG2 enabled
// "phe2" PadLock Hash Engine v2
// "phe2_en" PHE2 enabled
// "rsa" Big-number arithmetic
// "rsa_en" RSA enabled
// More extended AMD flags: CPUID level 0x80000001, ECX, word 6
// "lahf_lm" LAHF/SAHF in long mode
// "cmp_legacy" If yes HyperThreading not valid
// "svm" Secure Virtual Machine
// "extapic" Extended APIC space
// "cr8_legacy" CR8 in 32-bit mode
// "abm" Advanced bit manipulation
// "sse4a" SSE-4A
// "misalignsse" Misaligned SSE mode
// "3dnowprefetch" 3DNow prefetch instructions
// "osvw" OS Visible Workaround
// "ibs" Instruction Based Sampling
// "xop" Extended AVX instructions
// "skinit" SKINIT/STGI instructions
// "wdt" Watchdog timer
// "lwp" Light Weight Profiling
// "fma4" 4 operands MAC instructions
// "tce" Translation Cache Extension
// "nodeid_msr" NodeId MSR
// "tbm" Trailing Bit Manipulations
// "topoext" Topology extensions CPUID leafs
// "perfctr_core" Core performance counter extensions
// "perfctr_nb" NB performance counter extensions
// "bpext" Data breakpoint extension
// "ptsc" Performance time-stamp counter
// "perfctr_llc" Last Level Cache performance counter extensions
// "mwaitx" MWAIT extension (MONITORX/MWAITX instructions)
// Auxiliary flags: Linux defined - For features scattered in various
// CPUID levels like 0x6, 0xA etc, word 7.
//
// Reuse free bits when adding new feature flags!
// "ring3mwait" Ring 3 MONITOR/MWAIT instructions
// "cpuid_fault" Intel CPUID faulting
// "cpb" AMD Core Performance Boost
// "epb" IA32_ENERGY_PERF_BIAS support
// "cat_l3" Cache Allocation Technology L3
// "cat_l2" Cache Allocation Technology L2
// "cdp_l3" Code and Data Prioritization L3
// "tdx_host_platform" Platform supports being a TDX host
// "hw_pstate" AMD HW-PState
// "proc_feedback" AMD ProcFeedbackInterface
// "pti" Kernel Page Table Isolation enabled
// "intel_ppin" Intel Processor Inventory Number
// "cdp_l2" Code and Data Prioritization L2
// "ssbd" Speculative Store Bypass Disable
// "mba" Memory Bandwidth Allocation
// "perfmon_v2" AMD Performance Monitoring Version 2
// "ibrs" Indirect Branch Restricted Speculation
// "ibpb" Indirect Branch Prediction Barrier without a guaranteed RSB flush
// "stibp" Single Thread Indirect Branch Predictors
// "ibrs_enhanced" Enhanced IBRS
// Virtualization flags: Linux defined, word 8
// "tpr_shadow" Intel TPR Shadow
// "flexpriority" Intel FlexPriority
// "ept" Intel Extended Page Table
// "vpid" Intel Virtual Processor ID
// "vmmcall" Prefer VMMCALL to VMCALL
// "ept_ad" Intel Extended Page Table access-dirty bit
// "tdx_guest" Intel Trust Domain Extensions Guest
// Intel-defined CPU features, CPUID level 0x00000007:0 (EBX), word 9
// "fsgsbase" RDFSBASE, WRFSBASE, RDGSBASE, WRGSBASE instructions
// "tsc_adjust" TSC adjustment MSR 0x3B
// "sgx" Software Guard Extensions
// "bmi1" 1st group bit manipulation extensions
// "hle" Hardware Lock Elision
// "avx2" AVX2 instructions
// "smep" Supervisor Mode Execution Protection
// "bmi2" 2nd group bit manipulation extensions
// "erms" Enhanced REP MOVSB/STOSB instructions
// "invpcid" Invalidate Processor Context ID
// "rtm" Restricted Transactional Memory
// "cqm" Cache QoS Monitoring
// "mpx" Memory Protection Extension
// "rdt_a" Resource Director Technology Allocation
// "avx512f" AVX-512 Foundation
// "avx512dq" AVX-512 DQ (Double/Quad granular) Instructions
// "rdseed" RDSEED instruction
// "adx" ADCX and ADOX instructions
// "smap" Supervisor Mode Access Prevention
// "avx512ifma" AVX-512 Integer Fused Multiply-Add instructions
// "clflushopt" CLFLUSHOPT instruction
// "clwb" CLWB instruction
// "intel_pt" Intel Processor Trace
// "avx512pf" AVX-512 Prefetch
// "avx512er" AVX-512 Exponential and Reciprocal
// "avx512cd" AVX-512 Conflict Detection
// "sha_ni" SHA1/SHA256 Instruction Extensions
// "avx512bw" AVX-512 BW (Byte/Word granular) Instructions
// "avx512vl" AVX-512 VL (128/256 Vector Length) Extensions
// Extended state features, CPUID level 0x0000000d:1 (EAX), word 10
// "xsaveopt" XSAVEOPT instruction
// "xsavec" XSAVEC instruction
// "xgetbv1" XGETBV with ECX = 1 instruction
// "xsaves" XSAVES/XRSTORS instructions
// Extended auxiliary flags: Linux defined - for features scattered in various
// CPUID levels like 0xf, etc.
//
// Reuse free bits when adding new feature flags!
// "cqm_llc" LLC QoS if 1
// "cqm_occup_llc" LLC occupancy monitoring
// "cqm_mbm_total" LLC Total MBM monitoring
// "cqm_mbm_local" LLC Local MBM monitoring
// "split_lock_detect" #AC for split lock
// "user_shstk" Shadow stack support for user mode applications
// "avx_vnni" AVX VNNI instructions
// "avx512_bf16" AVX512 BFLOAT16 instructions
// "lass" Linear Address Space Separation
// "fred" Flexible Return and Event Delivery
// "lam" Linear Address Masking
// AMD-defined CPU features, CPUID level 0x80000008 (EBX), word 13
// "clzero" CLZERO instruction
// "irperf" Instructions Retired Count
// "xsaveerptr" Always save/restore FP error pointers
// "rdpru" Read processor register at user level
// "wbnoinvd" WBNOINVD instruction
// "amd_ppin" Protected Processor Inventory Number
// "virt_ssbd" Virtualized Speculative Store Bypass Disable
// "cppc" Collaborative Processor Performance Control
// "brs" Branch Sampling available
// Thermal and Power Management Leaf, CPUID level 0x00000006 (EAX), word 14
// "dtherm" Digital Thermal Sensor
// "ida" Intel Dynamic Acceleration
// "arat" Always Running APIC Timer
// "pln" Intel Power Limit Notification
// "pts" Intel Package Thermal Status
// "hwp" Intel Hardware P-states
// "hwp_notify" HWP Notification
// "hwp_act_window" HWP Activity Window
// "hwp_epp" HWP Energy Perf. Preference
// "hwp_pkg_req" HWP Package Level Request
// "hfi" Hardware Feedback Interface
// AMD SVM Feature Identification, CPUID level 0x8000000a (EDX), word 15
// "npt" Nested Page Table support
// "lbrv" LBR Virtualization support
// "svm_lock" SVM locking MSR
// "nrip_save" SVM next_rip save
// "tsc_scale" TSC scaling support
// "vmcb_clean" VMCB clean bits support
// "flushbyasid" Flush-by-ASID support
// "decodeassists" Decode Assists support
// "pausefilter" Filtered pause intercept
// "pfthreshold" Pause filter threshold
// "avic" Virtual Interrupt Controller
// "v_vmsave_vmload" Virtual VMSAVE VMLOAD
// "vgif" Virtual GIF
// "x2avic" Virtual x2apic
// "v_spec_ctrl" Virtual SPEC_CTRL
// "vnmi" Virtual NMI
// Intel-defined CPU features, CPUID level 0x00000007:0 (ECX), word 16
// "avx512vbmi" AVX512 Vector Bit Manipulation instructions
// "umip" User Mode Instruction Protection
// "pku" Protection Keys for Userspace
// "ospke" OS Protection Keys Enable
// "waitpkg" UMONITOR/UMWAIT/TPAUSE Instructions
// "avx512_vbmi2" Additional AVX512 Vector Bit Manipulation Instructions
// "gfni" Galois Field New Instructions
// "vaes" Vector AES
// "vpclmulqdq" Carry-Less Multiplication Double Quadword
// "avx512_vnni" Vector Neural Network Instructions
// "avx512_bitalg" Support for VPOPCNT[B,W] and VPSHUF-BITQMB instructions
// "tme" Intel Total Memory Encryption
// "avx512_vpopcntdq" POPCNT for vectors of DW/QW
// "la57" 5-level page tables
// "rdpid" RDPID instruction
// "bus_lock_detect" Bus Lock detect
// "cldemote" CLDEMOTE instruction
// "movdiri" MOVDIRI instruction
// "movdir64b" MOVDIR64B instruction
// "enqcmd" ENQCMD and ENQCMDS instructions
// "sgx_lc" Software Guard Extensions Launch Control
// Linux-defined word for use with scattered/synthetic bits.
// "overflow_recov" MCA overflow recovery support
// "succor" Uncorrectable error containment and recovery
// "smca" Scalable MCA
// Intel-defined CPU features, CPUID level 0x00000007:0 (EDX), word 18
// "avx512_4vnniw" AVX-512 Neural Network Instructions
// "avx512_4fmaps" AVX-512 Multiply Accumulation Single precision
// "fsrm" Fast Short Rep Mov
// "avx512_vp2intersect" AVX-512 Intersect for D/Q
// "md_clear" VERW clears CPU buffers
// "serialize" SERIALIZE instruction
// "tsxldtrk" TSX Suspend Load Address Tracking
// "pconfig" Intel PCONFIG
// "arch_lbr" Intel ARCH LBR
// "ibt" Indirect Branch Tracking
// "amx_bf16" AMX bf16 Support
// "avx512_fp16" AVX512 FP16
// "amx_tile" AMX tile Support
// "amx_int8" AMX int8 Support
// "flush_l1d" Flush L1D cache
// "arch_capabilities" IA32_ARCH_CAPABILITIES MSR (Intel)
// AMD-defined memory encryption features, CPUID level 0x8000001f (EAX), word 19
// "sme" Secure Memory Encryption
// "sev" Secure Encrypted Virtualization
// "sev_es" Secure Encrypted Virtualization - Encrypted State
// "sev_snp" Secure Encrypted Virtualization - Secure Nested Paging
// "debug_swap" SEV-ES full debug state swap support
// "svsm" SVSM present
// Extended auxiliary flags: Linux defined - for features scattered in various
// CPUID levels like 0x80000022, etc and Linux defined features.
//
// Reuse free bits when adding new feature flags!
// "amd_lbr_pmc_freeze" AMD LBR and PMC Freeze
// BUG word(s)
// "f00f" Intel F00F
// "fdiv" FPU FDIV
// "coma" Cyrix 6x86 coma
// "tlb_mmatch" AMD Erratum 383
// "apic_c1e" AMD Erratum 400
// "11ap" Bad local APIC aka 11AP
// "fxsave_leak" FXSAVE leaks FOP/FIP/FOP
// "clflush_monitor" AAI65, CLFLUSH required before MONITOR
// "sysret_ss_attrs" SYSRET doesn't fix up SS attrs
// "null_seg" Nulling a selector preserves the base
// "swapgs_fence" SWAPGS without input dep on GS
// "monitor" IPI required to wake up remote CPU
// "amd_e400" CPU is among the affected by Erratum 400
// "cpu_meltdown" CPU is affected by meltdown attack and needs kernel page table isolation
// "spectre_v1" CPU is affected by Spectre variant 1 attack with conditional branches
// "spectre_v2" CPU is affected by Spectre variant 2 attack with indirect branches
// "spec_store_bypass" CPU is affected by speculative store bypass attack
// "l1tf" CPU is affected by L1 Terminal Fault
// "mds" CPU is affected by Microarchitectural data sampling
// "msbds_only" CPU is only affected by the  MSDBS variant of BUG_MDS
// "swapgs" CPU is affected by speculation through SWAPGS
// "taa" CPU is affected by TSX Async Abort(TAA)
// "itlb_multihit" CPU may incur MCE during certain page attribute changes
// "srbds" CPU may leak RNG bits if not mitigated
// "mmio_stale_data" CPU is affected by Processor MMIO Stale Data vulnerabilities
// unused, was #define X86_BUG_MMIO_UNKNOWN		X86_BUG(26) "mmio_unknown" CPU is too old and its MMIO Stale Data status is unknown
// "retbleed" CPU is affected by RETBleed
// "eibrs_pbrsb" EIBRS is vulnerable to Post Barrier RSB Predictions
// "smt_rsb" CPU is vulnerable to Cross-Thread Return Address Predictions
// "gds" CPU is affected by Gather Data Sampling
// "tdx_pw_mce" CPU may incur #MC if non-TD software does partial write to TDX private memory
// BUG word 2
// "srso" AMD SRSO bug
// "div0" AMD DIV0 speculation bug
// "rfds" CPU is vulnerable to Register File Data Sampling
// "bhi" CPU is affected by Branch History Injection
// "ibpb_no_ret" IBPB omits return target predictions
// "spectre_v2_user" CPU is affected by Spectre variant 2 attack between user processes
// "old_microcode" CPU has old microcode, it is surely vulnerable to something
// "its" CPU is affected by Indirect Target Selection
// "its_native_only" CPU is affected by ITS, VMX is not affected
// "tsa" CPU is affected by Transient Scheduler Attacks
// "vmscape" CPU is affected by VMSCAPE attacks from guests
// "seamret_invd_vmcs" SEAMRET from P-SEAMLDR clears the current VMCS
// N 32-bit words worth of info
// "vnmi" NMI virtualization
// "preemption_timer" VMX Preemption Timer
// "posted_intr" Posted Interrupts
// EPT/VPID features, scattered to bits 16-23
// "invvpid" INVVPID is supported
// "ept_x_only" EPT entries can be execute only
// "ept_ad" EPT Accessed/Dirty bits
// "ept_1gb" 1GB EPT pages
// "ept_5level" 5-level EPT paging
// Aggregated APIC features 24-27
// "flexpriority" TPR shadow + virt APIC
// "apicv" TPR shadow + APIC reg virt + virt intr delivery + posted interrupts
// VM-Functions, shifted to bits 28-31
// "eptp_switching" EPTP switching (in guest)
// "tsc_offset" Offset hardware TSC when read in guest
// "vtpr" TPR virtualization, a.k.a. TPR shadow
// "mtf" VMX single-step VM-Exits
// Secondary Processor-Based VM-Execution Controls, word 2
// "vapic" Virtualize memory mapped APIC accesses
// "ept" Extended Page Tables, a.k.a. Two-Dimensional Paging
// "vpid" Virtual Processor ID (TLB ASID modifier)
// "unrestricted_guest" Allow Big Real Mode and other "invalid" states
// "vapic_reg" Hardware emulation of reads to the virtual-APIC
// "vid" Evaluation and delivery of pending virtual interrupts
// "ple" Conditionally VM-Exit on PAUSE at CPL0
// "shadow_vmcs" VMREAD/VMWRITE in guest can access shadow VMCS
// "pml" Log dirty pages into buffer
// "ept_violation_ve" Conditionally reflect EPT violations as #VE exceptions
// "ept_mode_based_exec" Enable separate EPT EXEC bits for supervisor vs. user
// "tsc_scaling" Scale hardware TSC when read in guest
// "usr_wait_pause" Enable TPAUSE, UMONITOR, UMWAIT in guest
// "notify_vm_exiting" VM-Exit when no event windows after notify window
// Tertiary Processor-Based VM-Execution Controls, word 3
// "ipi_virt" Enable IPI virtualization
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
#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

// Optional: only supported since gcc >= 15, clang >= 19
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Other-Builtins.html#index-_005f_005fbuiltin_005fcounted_005fby_005fref
// clang: https://clang.llvm.org/docs/LanguageExtensions.html#builtin-counted-by-ref
#[unsafe(no_mangle)]
static x86_cap_flags: __SlateAlign16<[*const u8; 704]> = __SlateAlign16(
    {
        let mut __t0: [*const u8; 704] = unsafe { core::mem::zeroed() };
        __t0[0] = c"fpu".as_ptr() as *const u8;
        __t0[1] = c"vme".as_ptr() as *const u8;
        __t0[2] = c"de".as_ptr() as *const u8;
        __t0[3] = c"pse".as_ptr() as *const u8;
        __t0[4] = c"tsc".as_ptr() as *const u8;
        __t0[5] = c"msr".as_ptr() as *const u8;
        __t0[6] = c"pae".as_ptr() as *const u8;
        __t0[7] = c"mce".as_ptr() as *const u8;
        __t0[8] = c"cx8".as_ptr() as *const u8;
        __t0[9] = c"apic".as_ptr() as *const u8;
        __t0[11] = c"sep".as_ptr() as *const u8;
        __t0[12] = c"mtrr".as_ptr() as *const u8;
        __t0[13] = c"pge".as_ptr() as *const u8;
        __t0[14] = c"mca".as_ptr() as *const u8;
        __t0[15] = c"cmov".as_ptr() as *const u8;
        __t0[16] = c"pat".as_ptr() as *const u8;
        __t0[17] = c"pse36".as_ptr() as *const u8;
        __t0[18] = c"pn".as_ptr() as *const u8;
        __t0[19] = c"clflush".as_ptr() as *const u8;
        __t0[21] = c"dts".as_ptr() as *const u8;
        __t0[22] = c"acpi".as_ptr() as *const u8;
        __t0[23] = c"mmx".as_ptr() as *const u8;
        __t0[24] = c"fxsr".as_ptr() as *const u8;
        __t0[25] = c"sse".as_ptr() as *const u8;
        __t0[26] = c"sse2".as_ptr() as *const u8;
        __t0[27] = c"ss".as_ptr() as *const u8;
        __t0[28] = c"ht".as_ptr() as *const u8;
        __t0[29] = c"tm".as_ptr() as *const u8;
        __t0[30] = c"ia64".as_ptr() as *const u8;
        __t0[31] = c"pbe".as_ptr() as *const u8;
        __t0[43] = c"syscall".as_ptr() as *const u8;
        __t0[51] = c"mp".as_ptr() as *const u8;
        __t0[52] = c"nx".as_ptr() as *const u8;
        __t0[54] = c"mmxext".as_ptr() as *const u8;
        __t0[57] = c"fxsr_opt".as_ptr() as *const u8;
        __t0[58] = c"pdpe1gb".as_ptr() as *const u8;
        __t0[59] = c"rdtscp".as_ptr() as *const u8;
        __t0[61] = c"lm".as_ptr() as *const u8;
        __t0[62] = c"3dnowext".as_ptr() as *const u8;
        __t0[63] = c"3dnow".as_ptr() as *const u8;
        __t0[64] = c"recovery".as_ptr() as *const u8;
        __t0[65] = c"longrun".as_ptr() as *const u8;
        __t0[67] = c"lrti".as_ptr() as *const u8;
        __t0[96] = c"cxmmx".as_ptr() as *const u8;
        __t0[97] = c"k6_mtrr".as_ptr() as *const u8;
        __t0[98] = c"cyrix_arr".as_ptr() as *const u8;
        __t0[99] = c"centaur_mcr".as_ptr() as *const u8;
        __t0[104] = c"constant_tsc".as_ptr() as *const u8;
        __t0[106] = c"art".as_ptr() as *const u8;
        __t0[107] = c"arch_perfmon".as_ptr() as *const u8;
        __t0[108] = c"pebs".as_ptr() as *const u8;
        __t0[109] = c"bts".as_ptr() as *const u8;
        __t0[112] = c"rep_good".as_ptr() as *const u8;
        __t0[113] = c"amd_lbr_v2".as_ptr() as *const u8;
        __t0[115] = c"acc_power".as_ptr() as *const u8;
        __t0[116] = c"nopl".as_ptr() as *const u8;
        __t0[118] = c"xtopology".as_ptr() as *const u8;
        __t0[119] = c"tsc_reliable".as_ptr() as *const u8;
        __t0[120] = c"nonstop_tsc".as_ptr() as *const u8;
        __t0[121] = c"cpuid".as_ptr() as *const u8;
        __t0[122] = c"extd_apicid".as_ptr() as *const u8;
        __t0[123] = c"amd_dcm".as_ptr() as *const u8;
        __t0[124] = c"aperfmperf".as_ptr() as *const u8;
        __t0[125] = c"rapl".as_ptr() as *const u8;
        __t0[126] = c"nonstop_tsc_s3".as_ptr() as *const u8;
        __t0[127] = c"tsc_known_freq".as_ptr() as *const u8;
        __t0[128] = c"pni".as_ptr() as *const u8;
        __t0[129] = c"pclmulqdq".as_ptr() as *const u8;
        __t0[130] = c"dtes64".as_ptr() as *const u8;
        __t0[131] = c"monitor".as_ptr() as *const u8;
        __t0[132] = c"ds_cpl".as_ptr() as *const u8;
        __t0[133] = c"vmx".as_ptr() as *const u8;
        __t0[134] = c"smx".as_ptr() as *const u8;
        __t0[135] = c"est".as_ptr() as *const u8;
        __t0[136] = c"tm2".as_ptr() as *const u8;
        __t0[137] = c"ssse3".as_ptr() as *const u8;
        __t0[138] = c"cid".as_ptr() as *const u8;
        __t0[139] = c"sdbg".as_ptr() as *const u8;
        __t0[140] = c"fma".as_ptr() as *const u8;
        __t0[141] = c"cx16".as_ptr() as *const u8;
        __t0[142] = c"xtpr".as_ptr() as *const u8;
        __t0[143] = c"pdcm".as_ptr() as *const u8;
        __t0[145] = c"pcid".as_ptr() as *const u8;
        __t0[146] = c"dca".as_ptr() as *const u8;
        __t0[147] = c"sse4_1".as_ptr() as *const u8;
        __t0[148] = c"sse4_2".as_ptr() as *const u8;
        __t0[149] = c"x2apic".as_ptr() as *const u8;
        __t0[150] = c"movbe".as_ptr() as *const u8;
        __t0[151] = c"popcnt".as_ptr() as *const u8;
        __t0[152] = c"tsc_deadline_timer".as_ptr() as *const u8;
        __t0[153] = c"aes".as_ptr() as *const u8;
        __t0[154] = c"xsave".as_ptr() as *const u8;
        __t0[156] = c"avx".as_ptr() as *const u8;
        __t0[157] = c"f16c".as_ptr() as *const u8;
        __t0[158] = c"rdrand".as_ptr() as *const u8;
        __t0[159] = c"hypervisor".as_ptr() as *const u8;
        __t0[160] = c"sm2".as_ptr() as *const u8;
        __t0[161] = c"sm2_en".as_ptr() as *const u8;
        __t0[162] = c"rng".as_ptr() as *const u8;
        __t0[163] = c"rng_en".as_ptr() as *const u8;
        __t0[164] = c"ccs".as_ptr() as *const u8;
        __t0[165] = c"ccs_en".as_ptr() as *const u8;
        __t0[166] = c"ace".as_ptr() as *const u8;
        __t0[167] = c"ace_en".as_ptr() as *const u8;
        __t0[168] = c"ace2".as_ptr() as *const u8;
        __t0[169] = c"ace2_en".as_ptr() as *const u8;
        __t0[170] = c"phe".as_ptr() as *const u8;
        __t0[171] = c"phe_en".as_ptr() as *const u8;
        __t0[172] = c"pmm".as_ptr() as *const u8;
        __t0[173] = c"pmm_en".as_ptr() as *const u8;
        __t0[182] = c"rng2".as_ptr() as *const u8;
        __t0[183] = c"rng2_en".as_ptr() as *const u8;
        __t0[185] = c"phe2".as_ptr() as *const u8;
        __t0[186] = c"phe2_en".as_ptr() as *const u8;
        __t0[187] = c"rsa".as_ptr() as *const u8;
        __t0[188] = c"rsa_en".as_ptr() as *const u8;
        __t0[192] = c"lahf_lm".as_ptr() as *const u8;
        __t0[193] = c"cmp_legacy".as_ptr() as *const u8;
        __t0[194] = c"svm".as_ptr() as *const u8;
        __t0[195] = c"extapic".as_ptr() as *const u8;
        __t0[196] = c"cr8_legacy".as_ptr() as *const u8;
        __t0[197] = c"abm".as_ptr() as *const u8;
        __t0[198] = c"sse4a".as_ptr() as *const u8;
        __t0[199] = c"misalignsse".as_ptr() as *const u8;
        __t0[200] = c"3dnowprefetch".as_ptr() as *const u8;
        __t0[201] = c"osvw".as_ptr() as *const u8;
        __t0[202] = c"ibs".as_ptr() as *const u8;
        __t0[203] = c"xop".as_ptr() as *const u8;
        __t0[204] = c"skinit".as_ptr() as *const u8;
        __t0[205] = c"wdt".as_ptr() as *const u8;
        __t0[207] = c"lwp".as_ptr() as *const u8;
        __t0[208] = c"fma4".as_ptr() as *const u8;
        __t0[209] = c"tce".as_ptr() as *const u8;
        __t0[211] = c"nodeid_msr".as_ptr() as *const u8;
        __t0[213] = c"tbm".as_ptr() as *const u8;
        __t0[214] = c"topoext".as_ptr() as *const u8;
        __t0[215] = c"perfctr_core".as_ptr() as *const u8;
        __t0[216] = c"perfctr_nb".as_ptr() as *const u8;
        __t0[218] = c"bpext".as_ptr() as *const u8;
        __t0[219] = c"ptsc".as_ptr() as *const u8;
        __t0[220] = c"perfctr_llc".as_ptr() as *const u8;
        __t0[221] = c"mwaitx".as_ptr() as *const u8;
        __t0[224] = c"ring3mwait".as_ptr() as *const u8;
        __t0[225] = c"cpuid_fault".as_ptr() as *const u8;
        __t0[226] = c"cpb".as_ptr() as *const u8;
        __t0[227] = c"epb".as_ptr() as *const u8;
        __t0[228] = c"cat_l3".as_ptr() as *const u8;
        __t0[229] = c"cat_l2".as_ptr() as *const u8;
        __t0[230] = c"cdp_l3".as_ptr() as *const u8;
        __t0[231] = c"tdx_host_platform".as_ptr() as *const u8;
        __t0[232] = c"hw_pstate".as_ptr() as *const u8;
        __t0[233] = c"proc_feedback".as_ptr() as *const u8;
        __t0[235] = c"pti".as_ptr() as *const u8;
        __t0[238] = c"intel_ppin".as_ptr() as *const u8;
        __t0[239] = c"cdp_l2".as_ptr() as *const u8;
        __t0[241] = c"ssbd".as_ptr() as *const u8;
        __t0[242] = c"mba".as_ptr() as *const u8;
        __t0[244] = c"perfmon_v2".as_ptr() as *const u8;
        __t0[249] = c"ibrs".as_ptr() as *const u8;
        __t0[250] = c"ibpb".as_ptr() as *const u8;
        __t0[251] = c"stibp".as_ptr() as *const u8;
        __t0[254] = c"ibrs_enhanced".as_ptr() as *const u8;
        __t0[256] = c"tpr_shadow".as_ptr() as *const u8;
        __t0[257] = c"flexpriority".as_ptr() as *const u8;
        __t0[258] = c"ept".as_ptr() as *const u8;
        __t0[259] = c"vpid".as_ptr() as *const u8;
        __t0[271] = c"vmmcall".as_ptr() as *const u8;
        __t0[273] = c"ept_ad".as_ptr() as *const u8;
        __t0[278] = c"tdx_guest".as_ptr() as *const u8;
        __t0[288] = c"fsgsbase".as_ptr() as *const u8;
        __t0[289] = c"tsc_adjust".as_ptr() as *const u8;
        __t0[290] = c"sgx".as_ptr() as *const u8;
        __t0[291] = c"bmi1".as_ptr() as *const u8;
        __t0[292] = c"hle".as_ptr() as *const u8;
        __t0[293] = c"avx2".as_ptr() as *const u8;
        __t0[295] = c"smep".as_ptr() as *const u8;
        __t0[296] = c"bmi2".as_ptr() as *const u8;
        __t0[297] = c"erms".as_ptr() as *const u8;
        __t0[298] = c"invpcid".as_ptr() as *const u8;
        __t0[299] = c"rtm".as_ptr() as *const u8;
        __t0[300] = c"cqm".as_ptr() as *const u8;
        __t0[302] = c"mpx".as_ptr() as *const u8;
        __t0[303] = c"rdt_a".as_ptr() as *const u8;
        __t0[304] = c"avx512f".as_ptr() as *const u8;
        __t0[305] = c"avx512dq".as_ptr() as *const u8;
        __t0[306] = c"rdseed".as_ptr() as *const u8;
        __t0[307] = c"adx".as_ptr() as *const u8;
        __t0[308] = c"smap".as_ptr() as *const u8;
        __t0[309] = c"avx512ifma".as_ptr() as *const u8;
        __t0[311] = c"clflushopt".as_ptr() as *const u8;
        __t0[312] = c"clwb".as_ptr() as *const u8;
        __t0[313] = c"intel_pt".as_ptr() as *const u8;
        __t0[314] = c"avx512pf".as_ptr() as *const u8;
        __t0[315] = c"avx512er".as_ptr() as *const u8;
        __t0[316] = c"avx512cd".as_ptr() as *const u8;
        __t0[317] = c"sha_ni".as_ptr() as *const u8;
        __t0[318] = c"avx512bw".as_ptr() as *const u8;
        __t0[319] = c"avx512vl".as_ptr() as *const u8;
        __t0[320] = c"xsaveopt".as_ptr() as *const u8;
        __t0[321] = c"xsavec".as_ptr() as *const u8;
        __t0[322] = c"xgetbv1".as_ptr() as *const u8;
        __t0[323] = c"xsaves".as_ptr() as *const u8;
        __t0[352] = c"cqm_llc".as_ptr() as *const u8;
        __t0[353] = c"cqm_occup_llc".as_ptr() as *const u8;
        __t0[354] = c"cqm_mbm_total".as_ptr() as *const u8;
        __t0[355] = c"cqm_mbm_local".as_ptr() as *const u8;
        __t0[358] = c"split_lock_detect".as_ptr() as *const u8;
        __t0[375] = c"user_shstk".as_ptr() as *const u8;
        __t0[388] = c"avx_vnni".as_ptr() as *const u8;
        __t0[389] = c"avx512_bf16".as_ptr() as *const u8;
        __t0[390] = c"lass".as_ptr() as *const u8;
        __t0[401] = c"fred".as_ptr() as *const u8;
        __t0[410] = c"lam".as_ptr() as *const u8;
        __t0[416] = c"clzero".as_ptr() as *const u8;
        __t0[417] = c"irperf".as_ptr() as *const u8;
        __t0[418] = c"xsaveerptr".as_ptr() as *const u8;
        __t0[420] = c"rdpru".as_ptr() as *const u8;
        __t0[425] = c"wbnoinvd".as_ptr() as *const u8;
        __t0[439] = c"amd_ppin".as_ptr() as *const u8;
        __t0[441] = c"virt_ssbd".as_ptr() as *const u8;
        __t0[443] = c"cppc".as_ptr() as *const u8;
        __t0[447] = c"brs".as_ptr() as *const u8;
        __t0[448] = c"dtherm".as_ptr() as *const u8;
        __t0[449] = c"ida".as_ptr() as *const u8;
        __t0[450] = c"arat".as_ptr() as *const u8;
        __t0[452] = c"pln".as_ptr() as *const u8;
        __t0[454] = c"pts".as_ptr() as *const u8;
        __t0[455] = c"hwp".as_ptr() as *const u8;
        __t0[456] = c"hwp_notify".as_ptr() as *const u8;
        __t0[457] = c"hwp_act_window".as_ptr() as *const u8;
        __t0[458] = c"hwp_epp".as_ptr() as *const u8;
        __t0[459] = c"hwp_pkg_req".as_ptr() as *const u8;
        __t0[467] = c"hfi".as_ptr() as *const u8;
        __t0[480] = c"npt".as_ptr() as *const u8;
        __t0[481] = c"lbrv".as_ptr() as *const u8;
        __t0[482] = c"svm_lock".as_ptr() as *const u8;
        __t0[483] = c"nrip_save".as_ptr() as *const u8;
        __t0[484] = c"tsc_scale".as_ptr() as *const u8;
        __t0[485] = c"vmcb_clean".as_ptr() as *const u8;
        __t0[486] = c"flushbyasid".as_ptr() as *const u8;
        __t0[487] = c"decodeassists".as_ptr() as *const u8;
        __t0[490] = c"pausefilter".as_ptr() as *const u8;
        __t0[492] = c"pfthreshold".as_ptr() as *const u8;
        __t0[493] = c"avic".as_ptr() as *const u8;
        __t0[495] = c"v_vmsave_vmload".as_ptr() as *const u8;
        __t0[496] = c"vgif".as_ptr() as *const u8;
        __t0[498] = c"x2avic".as_ptr() as *const u8;
        __t0[500] = c"v_spec_ctrl".as_ptr() as *const u8;
        __t0[505] = c"vnmi".as_ptr() as *const u8;
        __t0[513] = c"avx512vbmi".as_ptr() as *const u8;
        __t0[514] = c"umip".as_ptr() as *const u8;
        __t0[515] = c"pku".as_ptr() as *const u8;
        __t0[516] = c"ospke".as_ptr() as *const u8;
        __t0[517] = c"waitpkg".as_ptr() as *const u8;
        __t0[518] = c"avx512_vbmi2".as_ptr() as *const u8;
        __t0[520] = c"gfni".as_ptr() as *const u8;
        __t0[521] = c"vaes".as_ptr() as *const u8;
        __t0[522] = c"vpclmulqdq".as_ptr() as *const u8;
        __t0[523] = c"avx512_vnni".as_ptr() as *const u8;
        __t0[524] = c"avx512_bitalg".as_ptr() as *const u8;
        __t0[525] = c"tme".as_ptr() as *const u8;
        __t0[526] = c"avx512_vpopcntdq".as_ptr() as *const u8;
        __t0[528] = c"la57".as_ptr() as *const u8;
        __t0[534] = c"rdpid".as_ptr() as *const u8;
        __t0[536] = c"bus_lock_detect".as_ptr() as *const u8;
        __t0[537] = c"cldemote".as_ptr() as *const u8;
        __t0[539] = c"movdiri".as_ptr() as *const u8;
        __t0[540] = c"movdir64b".as_ptr() as *const u8;
        __t0[541] = c"enqcmd".as_ptr() as *const u8;
        __t0[542] = c"sgx_lc".as_ptr() as *const u8;
        __t0[544] = c"overflow_recov".as_ptr() as *const u8;
        __t0[545] = c"succor".as_ptr() as *const u8;
        __t0[547] = c"smca".as_ptr() as *const u8;
        __t0[578] = c"avx512_4vnniw".as_ptr() as *const u8;
        __t0[579] = c"avx512_4fmaps".as_ptr() as *const u8;
        __t0[580] = c"fsrm".as_ptr() as *const u8;
        __t0[584] = c"avx512_vp2intersect".as_ptr() as *const u8;
        __t0[586] = c"md_clear".as_ptr() as *const u8;
        __t0[590] = c"serialize".as_ptr() as *const u8;
        __t0[592] = c"tsxldtrk".as_ptr() as *const u8;
        __t0[594] = c"pconfig".as_ptr() as *const u8;
        __t0[595] = c"arch_lbr".as_ptr() as *const u8;
        __t0[596] = c"ibt".as_ptr() as *const u8;
        __t0[598] = c"amx_bf16".as_ptr() as *const u8;
        __t0[599] = c"avx512_fp16".as_ptr() as *const u8;
        __t0[600] = c"amx_tile".as_ptr() as *const u8;
        __t0[601] = c"amx_int8".as_ptr() as *const u8;
        __t0[604] = c"flush_l1d".as_ptr() as *const u8;
        __t0[605] = c"arch_capabilities".as_ptr() as *const u8;
        __t0[608] = c"sme".as_ptr() as *const u8;
        __t0[609] = c"sev".as_ptr() as *const u8;
        __t0[611] = c"sev_es".as_ptr() as *const u8;
        __t0[612] = c"sev_snp".as_ptr() as *const u8;
        __t0[622] = c"debug_swap".as_ptr() as *const u8;
        __t0[636] = c"svsm".as_ptr() as *const u8;
        __t0[672] = c"amd_lbr_pmc_freeze".as_ptr() as *const u8;
        __t0
    },
);

#[unsafe(no_mangle)]
static x86_bug_flags: __SlateAlign16<[*const u8; 64]> = __SlateAlign16(
    {
        let mut __t0: [*const u8; 64] = unsafe { core::mem::zeroed() };
        __t0[0] = c"f00f".as_ptr() as *const u8;
        __t0[1] = c"fdiv".as_ptr() as *const u8;
        __t0[2] = c"coma".as_ptr() as *const u8;
        __t0[3] = c"tlb_mmatch".as_ptr() as *const u8;
        __t0[4] = c"apic_c1e".as_ptr() as *const u8;
        __t0[5] = c"11ap".as_ptr() as *const u8;
        __t0[6] = c"fxsave_leak".as_ptr() as *const u8;
        __t0[7] = c"clflush_monitor".as_ptr() as *const u8;
        __t0[8] = c"sysret_ss_attrs".as_ptr() as *const u8;
        __t0[10] = c"null_seg".as_ptr() as *const u8;
        __t0[11] = c"swapgs_fence".as_ptr() as *const u8;
        __t0[12] = c"monitor".as_ptr() as *const u8;
        __t0[13] = c"amd_e400".as_ptr() as *const u8;
        __t0[14] = c"cpu_meltdown".as_ptr() as *const u8;
        __t0[15] = c"spectre_v1".as_ptr() as *const u8;
        __t0[16] = c"spectre_v2".as_ptr() as *const u8;
        __t0[17] = c"spec_store_bypass".as_ptr() as *const u8;
        __t0[18] = c"l1tf".as_ptr() as *const u8;
        __t0[19] = c"mds".as_ptr() as *const u8;
        __t0[20] = c"msbds_only".as_ptr() as *const u8;
        __t0[21] = c"swapgs".as_ptr() as *const u8;
        __t0[22] = c"taa".as_ptr() as *const u8;
        __t0[23] = c"itlb_multihit".as_ptr() as *const u8;
        __t0[24] = c"srbds".as_ptr() as *const u8;
        __t0[25] = c"mmio_stale_data".as_ptr() as *const u8;
        __t0[27] = c"retbleed".as_ptr() as *const u8;
        __t0[28] = c"eibrs_pbrsb".as_ptr() as *const u8;
        __t0[29] = c"smt_rsb".as_ptr() as *const u8;
        __t0[30] = c"gds".as_ptr() as *const u8;
        __t0[31] = c"tdx_pw_mce".as_ptr() as *const u8;
        __t0[32] = c"srso".as_ptr() as *const u8;
        __t0[33] = c"div0".as_ptr() as *const u8;
        __t0[34] = c"rfds".as_ptr() as *const u8;
        __t0[35] = c"bhi".as_ptr() as *const u8;
        __t0[36] = c"ibpb_no_ret".as_ptr() as *const u8;
        __t0[37] = c"spectre_v2_user".as_ptr() as *const u8;
        __t0[38] = c"old_microcode".as_ptr() as *const u8;
        __t0[39] = c"its".as_ptr() as *const u8;
        __t0[40] = c"its_native_only".as_ptr() as *const u8;
        __t0[41] = c"tsa".as_ptr() as *const u8;
        __t0[42] = c"vmscape".as_ptr() as *const u8;
        __t0[43] = c"seamret_invd_vmcs".as_ptr() as *const u8;
        __t0
    },
);

#[unsafe(no_mangle)]
static x86_vmx_flags: __SlateAlign16<[*const u8; 160]> = __SlateAlign16(
    {
        let mut __t0: [*const u8; 160] = unsafe { core::mem::zeroed() };
        __t0[5] = c"vnmi".as_ptr() as *const u8;
        __t0[6] = c"preemption_timer".as_ptr() as *const u8;
        __t0[7] = c"posted_intr".as_ptr() as *const u8;
        __t0[16] = c"invvpid".as_ptr() as *const u8;
        __t0[17] = c"ept_x_only".as_ptr() as *const u8;
        __t0[18] = c"ept_ad".as_ptr() as *const u8;
        __t0[19] = c"ept_1gb".as_ptr() as *const u8;
        __t0[20] = c"ept_5level".as_ptr() as *const u8;
        __t0[24] = c"flexpriority".as_ptr() as *const u8;
        __t0[25] = c"apicv".as_ptr() as *const u8;
        __t0[28] = c"eptp_switching".as_ptr() as *const u8;
        __t0[35] = c"tsc_offset".as_ptr() as *const u8;
        __t0[53] = c"vtpr".as_ptr() as *const u8;
        __t0[59] = c"mtf".as_ptr() as *const u8;
        __t0[64] = c"vapic".as_ptr() as *const u8;
        __t0[65] = c"ept".as_ptr() as *const u8;
        __t0[69] = c"vpid".as_ptr() as *const u8;
        __t0[71] = c"unrestricted_guest".as_ptr() as *const u8;
        __t0[72] = c"vapic_reg".as_ptr() as *const u8;
        __t0[73] = c"vid".as_ptr() as *const u8;
        __t0[74] = c"ple".as_ptr() as *const u8;
        __t0[78] = c"shadow_vmcs".as_ptr() as *const u8;
        __t0[81] = c"pml".as_ptr() as *const u8;
        __t0[82] = c"ept_violation_ve".as_ptr() as *const u8;
        __t0[86] = c"ept_mode_based_exec".as_ptr() as *const u8;
        __t0[89] = c"tsc_scaling".as_ptr() as *const u8;
        __t0[90] = c"usr_wait_pause".as_ptr() as *const u8;
        __t0[95] = c"notify_vm_exiting".as_ptr() as *const u8;
        __t0[100] = c"ipi_virt".as_ptr() as *const u8;
        __t0
    },
);
