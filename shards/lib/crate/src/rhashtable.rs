
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! These attributes define new context lock (Clang: capability) types.
//! Internal only.
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
//! Turn individual warnings and errors on and off locally, depending
//! on version.
//! SPDX-License-Identifier: GPL-2.0-only
//!
//! Resizable, Scalable, Concurrent Hash Table
//!
//! Copyright (c) 2015 Herbert Xu <herbert@gondor.apana.org.au>
//! Copyright (c) 2014-2015 Thomas Graf <tgraf@suug.ch>
//! Copyright (c) 2008-2014 Patrick McHardy <kaber@trash.net>
//!
//! Code partially derived from nft_hash
//! Rewritten with rehash code from br_multicast plus single list
//! pointer as suggested by Josh Triplett
//! small_const_nbits(n) is true precisely when it is known at compile-time
//! that BITMAP_SIZE(n) is 1, i.e. 1 <= n <= BITS_PER_LONG. This allows
//! various bit/bitmap APIs to provide a fast inline implementation. Bitmaps
//! of size 0 are very rare, and a compile-time-known-size 0 is most likely
//! a sign of error. They will be handled correctly by the bit/bitmap APIs,
//! but using the out-of-line functions, so that the inline implementations
//! can unconditionally dereference the pointer(s).
//! __DECLARE_FLEX_ARRAY() - Declare a flexible array usable in a union
//!
//! @TYPE: The type of each flexible array element
//! @NAME: The name of the flexible array member
//!
//! In order to have a flexible array member in a union or alone in a
//! struct, it needs to be wrapped in an anonymous struct with at least 1
//! named member, but that member can be empty.
//! aligned_u64 should be used in defining kernel<->userspace ABIs to avoid
//! common 32/64-bit compat problems.
//! 64-bit values align to 4-byte boundaries on x86_32 (and possibly other
//! architectures) and to 8-byte boundaries on 64-bit architectures.  The new
//! aligned_64 type enforces 8-byte alignment so that structs containing
//! aligned_64 values have the same alignment on 32-bit and 64-bit architectures.
//! No conversions are necessary between 32-bit user-space and a 64-bit kernel.
//! These are the special 64-bit data types that are 8-byte aligned
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
//! Begin/end of an instrumentation safe region
//! inhibit tail-call optimization
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! LLVM integrated assembler cam merge adjacent string literals (like
//! C and GNU-as) passed to '.ascii', but not to '.asciz' and chokes on:
//!
//!   .asciz "MODULE_" "kvm" ;
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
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
//! Internal kernel timer frequency
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! issue num suppressed message on exit
//! strlen("ratelimit") + 1
//! label
//! Defines x86 CPU feature bits
//! This counts to 15. Any more, it will return 16th argument.
//! Prevent speculative execution past this barrier.
//! @a is a power of 2 value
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
//! Compile time versions of __arch_hweightN()
//! This looks more complex than it should be. But we need to
//! get the type for the ~ right in round_down (it needs to be
//! as wide as the result!), and we want to evaluate the macro
//! arguments just once each.
//! Operation not permitted
//! Value too large for defined data type
//! Kernel pointers have redundant information, so we can use a
//! scheme where we can return either an error code or a normal
//! pointer with the same return value.
//!
//! This should be a per-architecture thing, to allow different
//! error and pointer decisions.
//! To support Context Analysis, we need to allow the compiler to see the
//! acquisition and release of the context lock. However, the "cleanup" helpers
//! wrap the lock in a struct passed through separate helper functions, which
//! hides the lock alias from the compiler (no inter-procedural analysis).
//!
//! To make it work, we introduce an explicit alias to the context lock instance
//! that is "cleaned" up with a separate cleanup helper. This helper is a dummy
//! function that does nothing at runtime, but has the "_unlock" attribute to
//! tell the compiler what happens at the end of the scope.
//!
//! To generalize the pattern, the WITH_LOCK_GUARD_1_ATTRS() macro should be used
//! to redefine the constructor, which then also creates the alias variable with
//! the right "cleanup" attribute, *after* DECLARE_LOCK_GUARD_1_ATTRS() has been
//! used.
//!
//! Example usage:
//!
//!   DECLARE_LOCK_GUARD_1_ATTRS(mutex, __acquires(_T), __releases(*(struct mutex **)_T))
//!   #define class_mutex_constructor(_T) WITH_LOCK_GUARD_1_ATTRS(mutex, _T)
//!
//! Note: To support the for-loop based scoped helpers, the auxiliary variable
//! must be a pointer to the "class" type because it is defined in the same
//! statement as the guard variable. However, we initialize it with the lock
//! pointer (despite the type mismatch, the compiler's alias analysis still works
//! as expected). The "_unlock" attribute receives a pointer to the auxiliary
//! variable (a double pointer to the class type), and must be cast and
//! dereferenced appropriately.
//! The __sme_pa() and __sme_pa_nodebug() macros are meant for use when
//! writing to or comparing values from the cr3 register.  Having the
//! encryption mask set in cr3 enables the PGD entry to be encrypted and
//! avoid special case handling of PGD allocations.
//! CR3's layout varies depending on several things.
//!
//! If CR4.PCIDE is set (64-bit only), then CR3[11:0] is the address space ID.
//! If PAE is enabled, then CR3[11:5] is part of the PDPT address
//! (i.e. it's 32-byte aligned, not page-aligned) and CR3[4:0] is ignored.
//! Otherwise (non-PAE, non-PCID), CR3[3] is PWT, CR3[4] is PCD, and
//! CR3[2:0] and CR3[11:5] are ignored.
//!
//! In all cases, Linux puts zeros in the low ignored bits and in PWT and PCD.
//!
//! CR3[63] is always read as zero.  If CR4.PCIDE is set, then CR3[63] may be
//! written as 1 to prevent the write to CR3 from flushing the TLB.
//!
//! On systems with SME, one bit (in a variable position!) is stolen to indicate
//! that the top-level paging structure is encrypted.
//!
//! On systemms with LAM, bits 61 and 62 are used to indicate LAM mode.
//!
//! All of the remaining bits indicate the physical address of the top-level
//! paging structure.
//!
//! CR3_ADDR_MASK is the mask used by read_cr3_pa().
//!
//! Mask off the address space ID and SME encryption bits.
//! The generic per-CPU infrastrucutre is not suitable for
//! reading const-qualified variables.
//! Maximum supported processors.  Setting this smaller saves quite a
//! bit of memory.  Use nr_cpu_ids instead of this except for static bitmaps.
//!
//! Places which use this should consider cpumask_var_t.
//! Base implementations of per-CPU variable declarations and definitions, where
//! the section in which the variable is to be placed is provided by the
//! 'sec' argument.  This may be used to affect the parameters governing the
//! variable's storage.
//!
//! NOTE!  The sections for the DECLARE and for the DEFINE must match, lest
//! linkage errors occur due the compiler generating the wrong code to access
//! that section.
//! Bit size and mask of CPU number stored in the per CPU data (and TSC_AUX)
//! writeable
//! Use alternative patching for paravirt calls:
//! - For replacing an indirect call with a direct one, use the "normal"
//!   ALTERNATIVE() macro with the indirect call as the initial code sequence,
//!   which will be replaced with the related direct call by using the
//!   ALT_FLAG_DIRECT_CALL special case and the "always on" feature.
//! - In case the replacement is either a direct call or a short code sequence
//!   depending on a feature bit, the ALTERNATIVE_2() macro is being used.
//!   The indirect call is the initial code sequence again, while the special
//!   code sequence is selected with the specified feature bit. In case the
//!   feature is not active, the direct call is used as above via the
//!   ALT_FLAG_DIRECT_CALL special case and the "always on" feature.
//! restart by calling sys_restart_syscall
//! strscpy - Copy a C-string into a sized buffer
//! @dst: Where to copy the string to
//! @src: Where to copy the string from
//! @...: Size of destination buffer (optional)
//!
//! Copy the source string @src, or as much of it as fits, into the
//! destination @dst buffer. The behavior is undefined if the string
//! buffers overlap. The destination @dst buffer is always NUL terminated,
//! unless it's zero-sized.
//!
//! The size argument @... is only required when @dst is not an array, or
//! when the copy needs to be smaller than sizeof(@dst).
//!
//! Preferred to strncpy() since it always returns a valid string, and
//! doesn't unnecessarily force the tail of the destination buffer to be
//! zero padded. If padding is desired please use strscpy_pad().
//!
//! Returns the number of characters copied in @dst (not including the
//! trailing %NUL) or -E2BIG if @size is 0 or the copy from @src was
//! truncated.
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! used to decode ioctl numbers..
//! The inline keyword gives the compiler room to decide to inline, or
//! not inline a function as it sees best.  However, as these functions
//! are called in both __init and non-__init functions, if they are not
//! inlined we will end up with a section mismatch error (of the type of
//! freeable items not being freed).  So we must use __always_inline here
//! to fix the problem.  If other functions in the future also end up in
//! this situation they will also need to be annotated as __always_inline
//! for_each_cpu - iterate over every cpu in a mask
//! @cpu: the (optionally unsigned) integer iterator
//! @mask: the cpumask pointer
//!
//! After the loop, cpu is >= nr_cpu_ids.
//! Wrap the arch provided IRQ routines to provide appropriate checks.
//! SCHED_ISO: reserved but not implemented yet
//! Ensure that leaf 0x2 cache and TLB type values do not intersect,
//! since they share the same type field at struct cpuid_0x2_table.
//! virt_to_page(kaddr) returns a valid pointer if and only if
//! virt_addr_valid(kaddr) returns true.
//! Instruction encoding provided for binutils backwards compatibility.
//! Defines VMX CPU feature bits
//! DIV_U64_ROUND_UP - unsigned 64bit divide with 32bit divisor rounded up
//! @ll: unsigned 64bit dividend
//! @d: unsigned 32bit divisor
//!
//! Divide unsigned 64bit dividend by unsigned 32bit divisor
//! and round up.
//!
//! Return: dividend / divisor rounded up
//! Parameters used to convert the timespec values:
//! AUX clock support. AUXiliary clocks are dynamically configured by
//! enabling a clock ID. These clock can be steered independently of the
//! core timekeeper. The kernel can support up to 8 auxiliary clocks, but
//! the actual limit depends on eventual architecture constraints vs. VDSO.
//! This is the default CPU features testing macro to use in code.
//!
//! It is for detection of features which need kernel infrastructure to be
//! used.  It may *not* directly test the CPU itself.  Use the cpu_has() family
//! if you want true runtime testing of CPU features, like in hypervisor code
//! where you are supporting a possible guest feature where host support for it
//! is not relevant.
//! signal pending
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
//! These constants are defined in the MSan LLVM instrumentation pass.
//! ignore signal
//! bit-flags
//! Shortcut for the queued_spin_lock_slowpath() function that allows
//! virt to hijack it.
//!
//! Returns:
//!   true - lock has been negotiated, all done;
//!   false - queued_spin_lock_slowpath() will do its thing.
//! If a tracepoint needs to be called from a header file, it is not
//! recommended to call it directly, as tracepoints in header files
//! may cause side-effects and bloat the kernel. Instead, use
//! tracepoint_enabled() to test if the tracepoint is enabled, then if
//! it is, call a wrapper function defined in a C file that will then
//! call the tracepoint.
//!
//! For "trace_foo_bar()", you would need to create a wrapper function
//! in a C file to call trace_foo_bar():
//!   void do_trace_foo_bar(args) { trace_foo_bar(args); }
//! Then in the header file, declare the tracepoint:
//!   DECLARE_TRACEPOINT(foo_bar);
//! And call your wrapper:
//!   static inline void some_inlined_function() {
//!            [..]
//!            if (tracepoint_enabled(foo_bar))
//!                    do_trace_foo_bar(args);
//!            [..]
//!   }
//!
//! Note: tracepoint_enabled(foo_bar) is equivalent to trace_foo_bar_enabled()
//!   but is safe to have in headers, where trace_foo_bar_enabled() is not.
//! Remapping spinlock architecture specific functions to the corresponding
//! queued spinlock functions.
//! A writer holds the lock
//! Define the various spin_lock methods.  Note we define these
//! regardless of whether CONFIG_SMP or CONFIG_PREEMPTION are set. The
//! various methods are defined as nops in the case they are not
//! required.
//! Convenience macros for the sake of set_current_state:
//! return the ->next pointer of a list_head in an rcu safe
//! way, we must not access it directly
//! 'empty' nodes are nodes that are known not to be inserted in an rbtree
//! Allocated nodes are mutable until they have been inserted into the tree,
//! at which time they cannot change their type until they have been removed
//! from the tree and an RCU grace period has passed.
//!
//! Removed nodes have their ->parent set to point to themselves.  RCU readers
//! check ->parent before relying on the value that they loaded from the
//! slots array.  This lets us reuse the slots array for the RCU head.
//!
//! Nodes in the tree point to their parent unless bit 0 is set.
//!
//! 64bit sizes
//! wait_queue_entry::flags
//! Instruction opcode for WRMSRNS supported in binutils >= 2.40
//! Change timeval to jiffies, trying to avoid the
//! most obvious overflows..
//!
//! And some not so obvious.
//!
//! Note that we don't want to return LONG_MAX, because
//! for various timeout reasons we often end up having
//! to wait "jiffies+1" in order to guarantee that we wait
//! at _least_ "jiffies" - so "jiffies+1" had better still
//! be positive.
//! mutex_init - initialize the mutex
//! @mutex: the mutex to be initialized
//!
//! Initialize the mutex to unlocked state.
//!
//! It is not allowed to initialize an already locked mutex.
//! The seqlock seqcount_t interface does not prescribe a precise sequence of
//! read begin/retry/end. For readers, typically there is a call to
//! read_seqcount_begin() and read_seqcount_retry(), however, there are more
//! esoteric cases which do not follow this pattern.
//!
//! As a consequence, we take the following best-effort approach for raw usage
//! via seqcount_t under KCSAN: upon beginning a seq-reader critical section,
//! pessimistically mark the next KCSAN_SEQLOCK_REGION_MAX memory accesses as
//! atomics; if there is a matching read_seqcount_retry() call, no following
//! memory operations are considered atomic. Usage of the seqlock_t interface
//! is not affected.
//! Suits me
//! __MAX_NR_ZONES
//! percpu_counter batch for local add or sub
//! page_folio - Converts from page to folio.
//! @p: The page.
//!
//! Every page is part of a folio.  This function cannot be called on a
//! NULL pointer.
//!
//! Context: No reference, nor lock is required on @page.  If the caller
//! does not hold a reference, this call may race with a folio split, so
//! it should re-check the folio still contains this page after gaining
//! a reference on the folio.
//! Return: The folio which contains this page.
//! local_lock_init - Runtime initialize a lock instance
//! @lock:	The lock variable
//! We do arithmetic on the LRU lists in various places in the code,
//! so it is important to keep the active lists LRU_ACTIVE higher in
//! the array than the corresponding inactive lists, and to keep
//! the *_FILE lists LRU_FILE higher than the corresponding _ANON lists.
//!
//! This has to be kept in sync with the statistics in zone_stat_item
//! above and the descriptions in vmstat_text in mm/vmstat.c
//! VMA locks do not behave like most ordinary locks found in the kernel, so we
//! cannot quite have full lockdep tracking in the way we would ideally prefer.
//!
//! Read locks act as shared locks which exclude an exclusive lock being
//! taken. We therefore mark these accordingly on read lock acquire/release.
//!
//! Write locks are acquired exclusively per-VMA, but released in a shared
//! fashion, that is upon vma_end_write_all(), we update the mmap's seqcount such
//! that write lock is released.
//!
//! We therefore cannot track write locks per-VMA, nor do we try. Mitigating this
//! is the fact that, of course, we do lockdep-track the mmap lock rwsem which
//! must be held when taking a VMA write lock.
//!
//! We do, however, want to indicate that during either acquisition of a VMA
//! write lock or detachment of a VMA that we require the lock held be exclusive,
//! so we utilise lockdep to do so.
//! MXCSR will be initialized
//! mprotect needs to preserve PAT and encryption bits when updating
//! vm_page_prot
//! 6 because 6 should be plenty and struct tlb_state will fit in two cache
//! lines.
//! This is the smallest unsigned integer type that can fit a value
//! (up to 'long long')
//! CAP_BPF allows the following BPF operations:
//! - Creating all types of BPF maps
//! - Advanced verifier features
//!   - Indirect variable access
//!   - Bounded loops
//!   - BPF to BPF function calls
//!   - Scalar precision tracking
//!   - Larger complexity limits
//!   - Dead code elimination
//!   - And potentially other features
//! - Loading BPF Type Format (BTF) data
//! - Retrieve xlated and JITed code of BPF programs
//! - Use bpf_spin_lock() helper
//!
//! CAP_PERFMON relaxes the verifier checks further:
//! - BPF progs can use of pointer-to-integer conversions
//! - speculation attack hardening measures are bypassed
//! - bpf_probe_read to read arbitrary kernel memory is allowed
//! - bpf_trace_printk to print kernel memory is allowed
//!
//! CAP_SYS_ADMIN is required to use bpf_probe_write_user.
//!
//! CAP_SYS_ADMIN is required to iterate system wide loaded
//! programs, maps, links, BTFs and convert their IDs to file descriptors.
//!
//! CAP_PERFMON and CAP_BPF are required to load tracing programs.
//! CAP_NET_ADMIN and CAP_BPF are required to load networking programs.
//! This hash multiplies the input by a large odd number and takes the
//! high bits.  Since multiplication propagates changes to the most
//! significant end only, it is essential that the high bits of the
//! product be used for the hash value.
//!
//! Chuck Lever verified the effectiveness of this technique:
//! http://www.citi.umich.edu/techreports/reports/citi-tr-00-1.pdf
//!
//! Although a random odd number will do, it turns out that the golden
//! ratio phi = (sqrt(5)-1)/2, or its negative, has particularly nice
//! properties.  (See Knuth vol 3, section 6.4, exercise 9.)
//!
//! These are the negative, (1 - phi) = phi**2 = (3 - sqrt(5))/2,
//! which is very slightly easier to multiply by and makes no
//! difference to the hash distribution.
//! ***DANGEROUS*** don't add guard page
//! Must be a compile-time constant, so implement it as a macro
//! Resource type
//! Bits set in the VMA until the stack is in its final location
//! return the first ptr or next element in an RCU protected list
//! Keep unconverted code working
//! used to be O_SYNC, see below
//! Valid hint values for F_{GET,SET}_RW_HINT. 0 is "not set", or can be
//! used to clear any hints previously set.
//! Gives us 8 prio classes with 13-bits of data for each class
//! per-IO O_SYNC
//! File supports atomic writes
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
//! number of env pointers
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
// The "assert_capability" attribute is a bit confusingly named. It does not
// generate a check. Instead, it tells the analysis to *assume* the capability
// is held. This is used for augmenting runtime assertions, that can then help
// with patterns beyond the compiler's static reasoning abilities.
// __guarded_by() - struct member and globals attribute, declares variable
//                  only accessible within active context
// @...: context lock instance pointer(s)
//
// Declares that the struct member or global variable is only accessible within
// the context entered by the given context lock(s). Read operations on the data
// require shared access to at least one of the context locks, while write
// operations require exclusive access to all listed context locks.
//
// .. code-block:: c
//
// 	struct some_state {
// 		spinlock_t lock;
// 		long counter __guarded_by(&lock);
// 	};
//
// 	struct some_state {
// 		spinlock_t lock1, lock2;
// 		long counter __guarded_by(&lock1, &lock2);
// 	};
// context_lock_struct() - declare or define a context lock struct
// @name: struct name
//
// Helper to declare or define a struct type that is also a context lock.
//
// .. code-block:: c
//
// 	context_lock_struct(my_handle) {
// 		int foo;
// 		long bar;
// 	};
//
// 	struct some_state {
// 		...
// 	};
// 	// ... declared elsewhere ...
// 	context_lock_struct(some_state);
//
// Note: The implementation defines several helper functions that can acquire
// and release the context lock.
// enable_context_analysis() - re-enables context analysis
//
// Re-enables context analysis. Must be paired with a prior
// disable_context_analysis().
// __no_context_analysis - function attribute, disables context analysis
//
// Function attribute denoting that context analysis is disabled for the
// whole function. Prefer use of `context_unsafe()` where possible.
// context_unsafe() - disable context checking for contained code
//
// Disables context checking for contained statements or expression.
//
// .. code-block:: c
//
// 	struct some_data {
// 		spinlock_t lock;
// 		int counter __guarded_by(&lock);
// 	};
//
// 	int foo(struct some_data *d)
// 	{
// 		// ...
// 		// other code that is still checked ...
// 		// ...
// 		return context_unsafe(d->counter);
// 	}
// __context_unsafe() - function attribute, disable context checking
// @comment: comment explaining why opt-out is safe
//
// Function attribute denoting that context analysis is disabled for the
// whole function. Forces adding an inline comment as argument.
// token_context_lock() - declare an abstract global context lock instance
// @name: token context lock name
//
// Helper that declares an abstract global context lock instance @name, but not
// backed by a real data structure (linker error if accidentally referenced).
// The type name is `__ctx_lock_@name`.
// token_context_lock_instance() - declare another instance of a global context lock
// @ctx: token context lock previously declared with token_context_lock()
// @name: name of additional global context lock instance
//
// Helper that declares an additional instance @name of the same token context
// lock class @ctx. This is helpful where multiple related token contexts are
// declared, to allow using the same underlying type (`__ctx_lock_@ctx`) as
// function arguments.
// __must_hold() - function attribute, caller must hold exclusive context lock
//
// Function attribute declaring that the caller must hold the given context
// lock instance(s) exclusively.
// __acquires() - function attribute, function acquires context lock exclusively
//
// Function attribute declaring that the function acquires the given context
// lock instance(s) exclusively, but does not release them.
// __cond_acquires() - function attribute, function conditionally
//                     acquires a context lock exclusively
// @ret: abstract value returned by function if context lock acquired
// @x: context lock instance pointer
//
// Function attribute declaring that the function conditionally acquires the
// given context lock instance @x exclusively, but does not release it. The
// function return value @ret denotes when the context lock is acquired.
//
// @ret may be one of: true, false, nonzero, 0, nonnull, NULL.
// __releases() - function attribute, function releases a context lock exclusively
//
// Function attribute declaring that the function releases the given context
// lock instance(s) exclusively. The associated context(s) must be active on
// entry.
// __must_hold_shared() - function attribute, caller must hold shared context lock
//
// Function attribute declaring that the caller must hold the given context
// lock instance(s) with shared access.
// __acquires_shared() - function attribute, function acquires context lock shared
//
// Function attribute declaring that the function acquires the given
// context lock instance(s) with shared access, but does not release them.
// __cond_acquires_shared() - function attribute, function conditionally
//                            acquires a context lock shared
// @ret: abstract value returned by function if context lock acquired
// @x: context lock instance pointer
//
// Function attribute declaring that the function conditionally acquires the
// given context lock instance @x with shared access, but does not release it.
// The function return value @ret denotes when the context lock is acquired.
//
// @ret may be one of: true, false, nonzero, 0, nonnull, NULL.
// __releases_shared() - function attribute, function releases a
//                       context lock shared
//
// Function attribute declaring that the function releases the given context
// lock instance(s) with shared access. The associated context(s) must be
// active on entry.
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
// The second argument is optional (default 0), so we use a variadic macro
// to make the shorthand.
//
// Beware: Do not apply this to functions which may return
// ERR_PTRs. Also, it is probably unwise to apply it to functions
// returning extra information in the low bits (but in that case the
// compiler should see some alignment anyway, when the return value is
// massaged by 'flags = ptr & 3; ptr &= ~3;').
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-assume_005faligned-function-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#assume-aligned
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-cleanup-variable-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#cleanup
// Note the long name.
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-const-function-attribute
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-format-function-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#format
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-malloc-function-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#malloc
// Note: deliberately not named '__nonnull', to avoid clashing with glibc's
// __nonnull() when kernel and userspace headers are combined.
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Attributes.html#index-nonnull
// clang: https://clang.llvm.org/docs/AttributeReference.html#nonnull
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
// Severity used in pragma directives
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
// DECLARE_FLEX_ARRAY() - Declare a flexible array usable in a union
//
// @TYPE: The type of each flexible array element
// @NAME: The name of the flexible array member
//
// In order to have a flexible array member in a union or alone in a
// struct, it needs to be wrapped in an anonymous struct with at least 1
// named member, but that member can be empty.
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
// data_race - mark an expression as containing intentional data races
//
// This data_race() macro is useful for situations in which data races
// should be forgiven.  One example is diagnostic code that accesses
// shared variables but is not a part of the core synchronization design.
// For example, if accesses to a given variable are protected by a lock,
// except for diagnostic code, then the accesses under the lock should
// be plain C-language accesses and those in the diagnostic code should
// use data_race().  This way, KCSAN will complain if buggy lockless
// accesses to that variable are introduced, even if the buggy accesses
// are protected by READ_ONCE() or WRITE_ONCE().
//
// This macro *does not* affect normal code generation, but is a hint
// to tooling that data races here are to be ignored.  If the access must
// be atomic *and* KCSAN should ignore the access, use both data_race()
// and READ_ONCE(), for example, data_race(READ_ONCE(x)).
// &a[0] degrades to a pointer: a different type from an array
// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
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
// objtool annotation to ignore the alternatives and only consider the original
// instruction(s).
// This should be used to refer to an instruction that is considered
// terminating, like a noreturn CALL or UD2 when we know they are not -- eg
// WARN using UD2.
// Annotate a special section entry.  This emables livepatch module generation
// to find and extract individual special section entries as needed.
// reg := -EIO
// reg := -EIO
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
// BUILD_BUG_ON_INVALID() permits the compiler to check the validity of the
// expression but avoids the generation of any code, even if that expression
// has side-effects.
// BUILD_BUG_ON_MSG - break compile if a condition is true & emit supplied
// 		      error message.
// @cond: the condition which the compiler should know is false.
// @msg: build-time error message
//
// See BUILD_BUG_ON for description.
// BUILD_BUG_ON - break compile if a condition is true.
// @condition: the condition which the compiler should know is false.
//
// If you have some code which relies on certain constants being equal, or
// some other compile-time-evaluated condition, you should use BUILD_BUG_ON to
// detect if someone changes it.
// BUILD_BUG - break compile if used.
//
// If you have some code that you expect the compiler to eliminate at
// build time, you should use BUILD_BUG to detect if it is
// unexpectedly used.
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
// __swahw32 - return a word-swapped 32-bit value
// @x: value to wordswap
//
// __swahw32(0x12340000) is 0x00001234
// __swahb32 - return a high and low byte-swapped 32-bit value
// @x: value to byteswap
//
// __swahb32(0x12345678) is 0x34127856
// printk - print a kernel message
// @fmt: format string
//
// This is printk(). It can be called from any context. We want it to work.
//
// If printk indexing is enabled, _printk() is called from printk_index_wrap.
// Otherwise, printk is simply #defined to _printk.
//
// We try to grab the console_lock. If we succeed, it's easy - we log the
// output and call the console drivers.  If we fail to get the semaphore, we
// place the output into the log buffer and return. The current holder of
// the console_sem will notice the new output in console_unlock(); and will
// send it to the consoles before releasing the lock.
//
// One effect of this deferred printing is that code which calls printk() and
// then changes console_loglevel may break. This is because console_loglevel
// is inspected when the actual printing occurs.
//
// See also:
// printf(3)
//
// See the vsnprintf() documentation for format string extensions over C99.
// pr_warn - Print a warning-level message
// @fmt: format string
// @...: arguments for the format string
//
// This macro expands to a printk with KERN_WARNING loglevel. It uses pr_fmt()
// to generate the format string.
// new instruction
// feature + flags
// source len
// replacement len
// replacement
// alternative assembly primitive:
// If @feature is set, patch in @newinstr_yes, otherwise @newinstr_no.
// Alternative instructions for different CPU types or capabilities.
//
// This allows to use optimized instructions even on generic binary
// kernels.
//
// length of oldinstr must be longer or equal the length of newinstr
// It can be padded with nops as needed.
//
// For non barrier like inlines please define new variants
// without volatile and memory clobber.
// Alternative inline assembly with input.
//
// Peculiarities:
// No memory clobber here.
// Argument numbers start with 1.
// Leaving an unused argument 0 to keep API compatibility.
// Like alternative_input, but with a single output argument
// N 32-bit words worth of info
// N 32-bit bug flags
// "pse" Page Size Extensions
// "tsc" Time Stamp Counter
// "apic" Onboard APIC
// "sse"
// "pdpe1gb" GB pages
// "rdtscp" RDTSCP
// "rep_good" REP microcode works well
// "popcnt" POPCNT instruction
// "3dnowprefetch" 3DNow prefetch instructions
// "pti" Kernel Page Table Isolation enabled
// "ibpb" Indirect Branch Prediction Barrier without a guaranteed RSB flush
// "erms" Enhanced REP MOVSB/STOSB instructions
// "smap" Supervisor Mode Access Prevention
// "clflushopt" CLFLUSHOPT instruction
// "clwb" CLWB instruction
// IA32_TSC_DEADLINE and X2APIC MSRs need fencing
// "lass" Linear Address Space Separation
// Fast short REP STOSB
// Non-serializing WRMSR
// INVLPGB and TLBSYNC instructions supported
// "wbnoinvd" WBNOINVD instruction
// "ospke" OS Protection Keys Enable
// Shadow stack
// "la57" 5-level page tables
// "rdpid" RDPID instruction
// "fsrm" Fast Short Rep Mov
// "serialize" SERIALIZE instruction
// LFENCE always serializing / synchronizes RDTSC
// BUG word(s)
// "l1tf" CPU is affected by L1 Terminal Fault
// "div0" AMD DIV0 speculation bug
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
// Concatenate two parameters, but allow them to be expanded beforehand.
// Atomic operations are already serializing on x86
// round_up - round up to next specified power of 2
// @x: the value to round
// @y: multiple to round up to (must be a power of 2)
//
// Rounds @x up to next multiple of @y (which must be a power of 2).
// To perform arbitrary rounding up, use roundup() below.
// abs - return absolute value of an argument
// @x: the value.
//
// If it is unsigned type, @x is converted to signed type first.
// char is treated as if it was signed (regardless of whether it really is)
// but the macro's return type is preserved as char.
//
// NOTE, for signed type if @x is the minimum, the returned result is undefined
// as there is not enough bits to represent it as a positive number.
//
// Return: an absolute value of @x.
// min - return minimum of two values of the same or compatible types
// @x: first value
// @y: second value
// max - return maximum of two values of the same or compatible types
// @x: first value
// @y: second value
// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
// No such device or address
// Bad address
// Text file busy
// No space left on device
// Memory page has hardware error
// Generate a per-CPU add to memory instruction and optimize code
// if one is added or subtracted.
// Add return operation
// this_cpu_read() makes the compiler load the per-CPU variable every time
// it is accessed while this_cpu_read_stable() allows the value to be cached.
// this_cpu_read_stable() is more efficient and can be used if its value
// is guaranteed to be valid across CPUs.  The current users include
// current_task and cpu_current_top_of_stack, both of which are
// actually per-thread variables implemented as per-CPU variables and
// thus stable for the duration of the respective task.
// alpha modules require percpu variables to be defined as
// weak to force the compiler to generate GOT based external
// references for them.  This is necessary because percpu sections
// will be located outside of the usually addressable area.
//
// This definition puts the following two extra restrictions when
// defining percpu variables.
//
// 1. The symbol must be globally unique, even the static ones.
// 2. Static percpu variables cannot be defined inside a function.
//
// Archs which need weak percpu definitions should set
// CONFIG_ARCH_MODULE_NEEDS_WEAK_PER_CPU when necessary.
//
// Normal declaration and definition macros.
// Variant on the per-CPU variable declaration/definition theme used for
// ordinary per-CPU variables.
// Declaration/definition used for per-CPU variables that are frequently
// accessed and should be in a single cacheline.
//
// For use only by architecture and core code.  Only use scalar or pointer
// types to maximize density.
// Declaration/definition used for per-CPU variables that must be cacheline
// aligned under SMP conditions so that, whilst a particular instance of the
// data corresponds to a particular CPU, inefficiencies due to direct access by
// other CPUs are reduced by preventing the data from unnecessarily spanning
// cachelines.
//
// An example of this would be statistical data, where each CPU's set of data
// is updated by that CPU alone, but the data from across all CPUs is collated
// by a CPU processing a read from a proc file.
// Declaration/definition used for per-CPU variables that must be page aligned.
// Declaration/definition used for per-CPU variables that must be read mostly.
// Add an offset to a pointer.  Use RELOC_HIDE() to prevent the compiler
// from making incorrect assumptions about the pointer value.
// Operations for contexts where we do not want to do any checks for
// preemptions.  Unless strictly necessary, always use [__]this_cpu_*()
// instead.
//
// If there is no other protection through preempt disable and/or disabling
// interrupts then one of these RMW operations can show unexpected behavior
// because the execution thread was rescheduled on another processor or an
// interrupt occurred and the same percpu variable was modified from the
// interrupt context.
// Operations for contexts that are safe from preemption/interrupts.  These
// operations verify that preemption is disabled.
// Operations with implied preemption/interrupt protection.  These
// operations can be used without worrying about preemption or interrupt.
// early_idt_handler_array is an array of entry points referenced in the
// early IDT.  For simplicity, it's a real array with one entry point
// every nine bytes.  That leaves room for an optional 'push $0' if the
// vector has no error code (two bytes), a 'push $vector_number' (two
// bytes), and a jump to the common entry code (up to five bytes).
// Load a segment. Fall back on loading the zero segment if something goes
// wrong.  This variant assumes that loading zero fully clears the segment.
// This is always the case on Intel CPUs and, even on 64-bit AMD CPUs, any
// failure to fully clear the cached descriptor is only observable for
// FS and GS.
// Save a segment register away:
// Operation is not supported
// ZONE_MOVABLE allowed
// DOC: Reclaim modifiers
//
// Reclaim modifiers
// Please note that all the following flags are only applicable to sleepable
// allocations (e.g. %GFP_NOWAIT and %GFP_ATOMIC will ignore them).
//
// %__GFP_IO can start physical IO.
//
// %__GFP_FS can call down to the low-level FS. Clearing the flag avoids the
// allocator recursing into the filesystem which might already be holding
// locks.
//
// %__GFP_DIRECT_RECLAIM indicates that the caller may enter direct reclaim.
// This flag can be cleared to avoid unnecessary delays when a fallback
// option is available.
//
// %__GFP_KSWAPD_RECLAIM indicates that the caller wants to wake kswapd when
// the low watermark is reached and have it reclaim pages until the high
// watermark is reached. A caller may wish to clear this flag when fallback
// options are available and the reclaim is likely to disrupt the system. The
// canonical example is THP allocation where a fallback is cheap but
// reclaim/compaction may cause indirect stalls.
//
// %__GFP_RECLAIM is shorthand to allow/forbid both direct and kswapd reclaim.
//
// The default allocator behavior depends on the request size. We have a concept
// of so-called costly allocations (with order > %PAGE_ALLOC_COSTLY_ORDER).
// !costly allocations are too essential to fail so they are implicitly
// non-failing by default (with some exceptions like OOM victims might fail so
// the caller still has to check for failures) while costly requests try to be
// not disruptive and back off even without invoking the OOM killer.
// The following three modifiers might be used to override some of these
// implicit rules. Please note that all of them must be used along with
// %__GFP_DIRECT_RECLAIM flag.
//
// %__GFP_NORETRY: The VM implementation will try only very lightweight
// memory direct reclaim to get some memory under memory pressure (thus
// it can sleep). It will avoid disruptive actions like OOM killer. The
// caller must handle the failure which is quite likely to happen under
// heavy memory pressure. The flag is suitable when failure can easily be
// handled at small cost, such as reduced throughput.
//
// %__GFP_RETRY_MAYFAIL: The VM implementation will retry memory reclaim
// procedures that have previously failed if there is some indication
// that progress has been made elsewhere.  It can wait for other
// tasks to attempt high-level approaches to freeing memory such as
// compaction (which removes fragmentation) and page-out.
// There is still a definite limit to the number of retries, but it is
// a larger limit than with %__GFP_NORETRY.
// Allocations with this flag may fail, but only when there is
// genuinely little unused memory. While these allocations do not
// directly trigger the OOM killer, their failure indicates that
// the system is likely to need to use the OOM killer soon.  The
// caller must handle failure, but can reasonably do so by failing
// a higher-level request, or completing it only in a much less
// efficient manner.
// If the allocation does fail, and the caller is in a position to
// free some non-essential memory, doing so could benefit the system
// as a whole.
//
// %__GFP_NOFAIL: The VM implementation _must_ retry infinitely: the caller
// cannot handle allocation failures. The allocation could block
// indefinitely but will never return with failure. Testing for
// failure is pointless.
// It _must_ be blockable and used together with __GFP_DIRECT_RECLAIM.
// It should _never_ be used in non-sleepable contexts.
// New users should be evaluated carefully (and the flag should be
// used only when there is no reasonable failure policy) but it is
// definitely preferable to use the flag rather than opencode endless
// loop around allocator.
// Allocating pages from the buddy with __GFP_NOFAIL and order > 1 is
// not supported. Please consider using kvmalloc() instead.
// Disable lockdep for GFP context tracking
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
// No static inline type checking - see Subtlety (1) above.
// to_cpumask - convert a NR_CPUS bitmap to a struct cpumask *
// @bitmap: the bitmap
//
// There are a few places where cpumask_var_t isn't appropriate and
// static cpumasks must be used (eg. very early boot), yet we don't
// expose the definition of 'struct cpumask'.
//
// This does the conversion, and can be used as a constant initializer.
// __CPUID_LEAF() - Define a CPUID output and parse info entry
// @_name:	Struct type name of the CPUID leaf/subleaf (e.g. 'leaf_0x7_0'). Such
// 		types are defined at <cpuid/leaf_types.h> and follow the leaf_0xM_N
// 		format, where 0xM is the leaf and N is the subleaf.
// @_count:	Number of storage entries to allocate for this leaf/subleaf.
//
// For a given leaf/subleaf, define an array of CPUID storage entries and an associated
// query info structure.
//
// Use an array of storage entries to accommodate CPUID leaves with multiple subleaves
// having the same output format.  This is common for hierarchical enumeration; e.g.,
// CPUID(0x4), CPUID(0x12), and CPUID(0x8000001d).
// CPUID_LEAF() - Define a 'struct cpuid_leaves' storage entry
// @_leaf:	Leaf number, in compile-time 0xN format
// @_subleaf:	Subleaf number, in compile-time decimal format
//
// Convenience wrapper around __CPUID_LEAF().
// N 32-bit words worth of info
// signal notifications exist
// rescheduling necessary
// re-arm the timer
// The preempt_count offset needed for things like:
//
//  spin_lock_bh()
//
// Which need to disable both preemption (CONFIG_PREEMPT_COUNT) and
// softirqs, such that unlock sequences of:
//
//  spin_unlock();
//  local_bh_enable();
//
// Work as expected.
// disable sas during sighandling
// If !LOCKDEP, the value is meaningless
// Writer mask
// Remapping rwlock architecture specific functions to the corresponding
// queued rwlock functions.
// list_entry_rcu - get the struct for this entry
// @ptr:        the &struct list_head pointer.
// @type:       the type of the struct this is embedded in.
// @member:     the name of the list_head within the struct.
//
// This primitive may safely run concurrently with the _rcu list-mutation
// primitives such as list_add_rcu() as long as it's guarded by rcu_read_lock().
// list_next_or_null_rcu - get the next element from a list
// @head:	the head for the list.
// @ptr:        the list head to take the next element from.
// @type:       the type of the struct this is embedded in.
// @member:     the name of the list_head within the struct.
//
// Note that if the ptr is at the end of the list, NULL is returned.
//
// This primitive may safely run concurrently with the _rcu list-mutation
// primitives such as list_add_rcu() as long as it's guarded by rcu_read_lock().
// return the first or the next element in an RCU protected hlist
// Same as rb_first(), but O(1)
// SEQCOUNT_LOCKNAME()	- Instantiate seqcount_LOCKNAME_t and helpers
// seqprop_LOCKNAME_*()	- Property accessors for seqcount_LOCKNAME_t
//
// @lockname:		"LOCKNAME" part of seqcount_LOCKNAME_t
// @locktype:		LOCKNAME canonical C data type
// @preemptible:	preemptibility of above locktype
// @lockbase:		prefix for associated lock/unlock
// 									 * Re-read the sequence counter since the (possibly			 * preempted) writer made progress.
// PREEMPT_RT relies on the above LOCK+UNLOCK
// __read_seqcount_begin() - begin a seqcount_t read section
// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
//
// Return: count to be passed to read_seqcount_retry()
// raw_read_seqcount_begin() - begin a seqcount_t read section w/o lockdep
// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
//
// Return: count to be passed to read_seqcount_retry()
// read_seqcount_begin() - begin a seqcount_t read critical section
// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
//
// Return: count to be passed to read_seqcount_retry()
// raw_read_seqcount() - read the raw seqcount_t counter value
// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
//
// raw_read_seqcount opens a read critical section of the given
// seqcount_t, without any lockdep checking, and without checking or
// masking the sequence counter LSB. Calling code is responsible for
// handling that.
//
// Return: count to be passed to read_seqcount_retry()
// raw_seqcount_try_begin() - begin a seqcount_t read critical section
//                            w/o lockdep and w/o counter stabilization
// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
// @start: count to be passed to read_seqcount_retry()
//
// Similar to raw_seqcount_begin(), except it enables eliding the critical
// section entirely if odd, instead of doing the speculation knowing it will
// fail.
//
// Useful when counter stabilization is more or less equivalent to taking
// the lock and there is a slowpath that does that.
//
// If true, start will be set to the (even) sequence count read.
//
// Return: true when a read critical section is started.
// read_seqcount_retry() - end a seqcount_t read critical section
// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
// @start: count, from read_seqcount_begin()
//
// read_seqcount_retry closes the read critical section of given
// seqcount_t.  If the critical section was invalid, it must be ignored
// (and typically retried).
//
// Return: true if a read section retry is required, else false
// seqlock_init() - dynamic initializer for seqlock_t
// @sl: Pointer to the seqlock_t instance
// read_seqlock_excl_irqsave() - start a non-interruptible seqlock_t
// 				 locking reader section
// @lock:  Pointer to seqlock_t
// @flags: Stack-allocated storage for saving caller's local interrupt
//         state, to be passed to read_sequnlock_excl_irqrestore().
//
// _irqsave variant of read_seqlock_excl(). Use this only if the seqlock_t
// write side section, *or other read sections*, can be invoked from a
// hardirq context.
// Don't call further
// folio_page - Return a page from a folio.
// @folio: The folio.
// @n: The page number to return.
//
// @n is relative to the start of the folio.  This function does not
// check that the page number lies within @folio; the caller is presumed
// to have a reference to the page.
// Page flags policies wrt compound pages
//
// PF_POISONED_CHECK
//     check if this struct page poisoned/uninitialized
//
// PF_ANY:
//     the page flag is relevant for small, head and tail pages.
//
// PF_HEAD:
//     for compound page all operations related to the page flag applied to
//     head page.
//
// PF_NO_TAIL:
//     modifications of the page flag must be done on small or head pages,
//     checks can be done on tail pages too.
//
// PF_NO_COMPOUND:
//     the page flag is not relevant for compound pages.
//
// PF_SECOND:
//     the page flag is stored in the first tail page.
// Which page is the flag stored in
// Macros to create function definitions for page flags
// On an anonymous folio mapped into a user virtual memory area,
// folio->mapping points to its anon_vma, not to a struct address_space;
// with the FOLIO_MAPPING_ANON bit set to distinguish it.  See rmap.h.
//
// On an anonymous folio in a VM_MERGEABLE area, if CONFIG_KSM is enabled,
// the FOLIO_MAPPING_ANON_KSM bit may be set along with the FOLIO_MAPPING_ANON
// bit; and then folio->mapping points, not to an anon_vma, but to a private
// structure which KSM associates with that merged folio.  See ksm.h.
//
// Please note that, confusingly, "folio_mapping" refers to the inode
// address_space which maps the folio from disk; whereas "folio_mapped"
// refers to user virtual address space into which the folio is mapped.
//
// For slab pages, since slab reuses the bits in struct page to store its
// internal states, the folio->mapping does not exist as such, nor do
// these flags below.  So in order to avoid testing non-existent bits,
// please make sure that folio_test_slab(folio) actually evaluates to
// false before calling the following functions (e.g., folio_test_anon).
// See mm/slab.h.
// local_lock - Acquire a per CPU local lock
// @lock:	The lock variable
// local_lock_irq - Acquire a per CPU local lock and disable interrupts
// @lock:	The lock variable
// local_lock_irqsave - Acquire a per CPU local lock, save and disable
// 			 interrupts
// @lock:	The lock variable
// @flags:	Storage for interrupt flags
// local_unlock - Release a per CPU local lock
// @lock:	The lock variable
// local_unlock_irq - Release a per CPU local lock and enable interrupts
// @lock:	The lock variable
// local_unlock_irqrestore - Release a per CPU local lock and restore
// 			      interrupt flags
// @lock:	The lock variable
// @flags:      Interrupt flags to restore
// local_trylock_init - Runtime initialize a lock instance
// @lock:	The lock variable
// Maximum number of zones on a zonelist
// zone_idx() returns 0 for the ZONE_DMA zone, 1 for the ZONE_NORMAL zone, etc.
// Currently stuck as a macro due to indirect forward reference to
// linux/mmzone.h's __section_mem_map_addr() definition:
// All top-level MITIGATION_PAGE_TABLE_ISOLATION page tables are order-1 pages
// (8k-aligned and 8k in size).  The kernel one is at the beginning 4k and
// the user one is in the last 4k.  To switch between them, you
// just need to flip the 12th bit in their addresses.
// Please ignore the name of this function.  It should be called
// switch_to_kernel_thread().
//
// enter_lazy_tlb() is a hint from the scheduler that we are entering a
// kernel thread or other context without an mm.  Acceptable implementations
// include doing nothing whatsoever, switching to init_mm, or various clever
// lazy tricks to try to minimize TLB flushes.
//
// The scheduler reserves the right to call enter_lazy_tlb() several times
// in a row.  It will notify us that we're going back to a real mm by
// calling switch_mm_irqs_off().
// Keep stack-allocated flush_tlb_info cacheline aligned, but cap the
// alignment to avoid excessive stack usage on large-cacheline systems.
// This is used for both get_user() and __get_user() to expand to
// the proper special function call that has odd calling conventions
// due to returning both a value and an error, and that depends on
// the size of the pointer passed in.
//
// Careful: we have to cast the result to the type of the pointer
// for sign reasons.
//
// The use of _ASM_DX as the register specifier is a bit of a
// simplification, as gcc only cares about it as the starting point
// and not size: for a 64-bit value it will use %ecx:%edx on 32 bits
// (%ecx being the next register in gcc's x86 register sequence), and
// %rdx on 64 bits.
//
// Clang/LLVM cares about the size of the register, but still wants
// the base register for something that ends up being a pair.
// get_user - Get a simple variable from user space.
// @x:   Variable to store result.
// @ptr: Source address, in user space.
//
// Context: User context only. This function may sleep if pagefaults are
//          enabled.
//
// This macro copies a single simple variable from user space to kernel
// space.  It supports simple types like char and int, but not larger
// data types like structures or arrays.
//
// @ptr must have pointer-to-simple-variable type, and the result of
// dereferencing @ptr must be assignable to @x without a cast.
//
// Return: zero on success, or -EFAULT on error.
// On error, the variable @x is set to zero.
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// Resource extended types
// No address assigned yet
// The bottom two bits of the slot determine how the remaining bits in the
// slot are interpreted:
//
// 00 - data pointer
// 10 - internal entry
// x1 - value entry
//
// The internal entry may be a pointer to the next level in the tree, a
// sibling entry, or an indicator that the entry in this slot has been moved
// to another location in the tree and the lookup should be restarted.  While
// NULL fits the 'data pointer' pattern, it means that there is no entry in
// the tree for this index (no matter what level of the tree it is found at).
// This means that storing a NULL entry in the tree is the same as deleting
// the entry from the tree.
// direct disk access hint
// Reserved kernel ranges [-100], [-10000, -40000].
// Special value for dirfd used to
// indicate openat should use the
// current working directory.
// Reserved for per-syscall flags	0xff.
// Do not follow symbolic
// links.
// Allow empty relative
// pathname to operate on dirfd
// directly.
// The 10 bits between the priority class and the priority level are used to
// optionally define I/O hints for any combination of I/O priority class and
// level. Depending on the kernel configuration, I/O scheduler being used and
// the target I/O device being used, hints can influence how I/Os are processed
// without affecting the I/O scheduling ordering defined by the I/O priority
// class and level.
// per-IO, return -EAGAIN if operation would block
// per-IO O_APPEND
// per-IO negation of O_APPEND
// Atomic Write
// buffered IO that drops the cache after reading or writing data
// mask of flags supported by the kernel
// Set the IDR flag and the IDR_FREE tag
// buffer for the variables
// __put_unaligned_t - write an unaligned value to memory.
// @type:	the type of the value to store.
// @val:	the value to store.
// @ptr:	the pointer to store to.
//
// Use memcpy to affect an unaligned type sized store avoiding undefined
// behavior from approaches like type punning that require -fno-strict-aliasing
// in order to be correct. The void* cast silences ubsan warnings.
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
const BITS_PER_LONG: i32 = 64i32;

macro_rules! BIT_MASK {
    ($nr:expr) => {
        UL!() << ($nr) % 64
    };
}

macro_rules! BIT_WORD {
    ($nr:expr) => {
        ($nr) / 64
    };
}

macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

macro_rules! BUGFLAG_TAINT {
    ($taint:expr) => {
        ($taint) << 8i32
    };
}

const E2BIG: i32 = 7i32;

const EAGAIN: i32 = 11i32;

const EBUSY: i32 = 16i32;

const EEXIST: i32 = 17i32;

const EINVAL: i32 = 22i32;

const ENOENT: i32 = 2i32;

const ENOMEM: i32 = 12i32;

const EOPNOTSUPP: i32 = 95i32;

/// DOC: Useful GFP flag combinations
///
/// Useful GFP flag combinations
///
/// Useful GFP flag combinations that are commonly used. It is recommended
/// that subsystems start with one of these combinations and then set/clear
/// %__GFP_FOO flags as necessary.
///
/// %GFP_ATOMIC users can not sleep and need the allocation to succeed. A lower
/// watermark is applied to allow access to "atomic reserves".
/// The current implementation doesn't support NMI, nor contexts that disable
/// preemption under PREEMPT_RT. This includes raw_spin_lock() and plain
/// preempt_disable() - see "Memory allocation" in
/// Documentation/core-api/real-time/differences.rst for more info.
///
/// %GFP_KERNEL is typical for kernel-internal allocations. The caller requires
/// %ZONE_NORMAL or a lower zone for direct access but can direct reclaim.
///
/// %GFP_KERNEL_ACCOUNT is the same as GFP_KERNEL, except the allocation is
/// accounted to the active cgroup context.
///
/// %GFP_NOWAIT is for kernel allocations that should not stall for direct
/// reclaim, start physical IO or use any filesystem callback.  It is very
/// likely to fail to allocate memory, even for very small allocations.
/// The same restrictions on calling contexts apply as for %GFP_ATOMIC.
///
/// %GFP_NOIO will use direct reclaim to discard clean pages or slab pages
/// that do not require the starting of any physical IO.
/// Please try to avoid using this flag directly and instead use
/// memalloc_noio_{save,restore} to mark the whole scope which cannot
/// perform any IO with a short explanation why. All allocation requests
/// will inherit GFP_NOIO implicitly.
///
/// %GFP_NOFS will use direct reclaim but will not use any filesystem interfaces.
/// Please try to avoid using this flag directly and instead use
/// memalloc_nofs_{save,restore} to mark the whole scope which cannot/shouldn't
/// recurse into the FS layer with a short explanation why. All allocation
/// requests will inherit GFP_NOFS implicitly.
///
/// %GFP_USER is for userspace allocations that also need to be directly
/// accessibly by the kernel or hardware. It is typically used by hardware
/// for buffers that are mapped to userspace (e.g. graphics) that hardware
/// still must DMA to. cpuset limits are enforced for these allocations.
///
/// %GFP_DMA exists for historical reasons and should be avoided where possible.
/// The flags indicates that the caller requires that the lowest zone be
/// used (%ZONE_DMA or 16M on x86-64). Ideally, this would be removed but
/// it would require careful auditing as some users really require it and
/// others use the flag to avoid lowmem reserves in %ZONE_DMA and treat the
/// lowest zone as a type of emergency reserve.
///
/// %GFP_DMA32 is similar to %GFP_DMA except that the caller requires a 32-bit
/// address. Note that kmalloc(..., GFP_DMA32) does not return DMA32 memory
/// because the DMA32 kmalloc cache array is not implemented.
/// (Reason: there is no such user in kernel).
///
/// %GFP_HIGHUSER is for userspace allocations that may be mapped to userspace,
/// do not need to be directly accessible by the kernel but that cannot
/// move once in use. An example may be a hardware allocation that maps
/// data directly into userspace but has no addressing limitations.
///
/// %GFP_HIGHUSER_MOVABLE is for userspace allocations that the kernel does not
/// need direct access to but can use kmap() when access is required. They
/// are expected to be movable via page reclaim or page migration. Typically,
/// pages on the LRU would also be allocated with %GFP_HIGHUSER_MOVABLE.
///
/// %GFP_TRANSHUGE and %GFP_TRANSHUGE_LIGHT are used for THP allocations. They
/// are compound allocations that will generally fail quickly if memory is not
/// available and will not wake kswapd/kcompactd on failure. The _LIGHT
/// version does not attempt reclaim/compaction at all and is by default used
/// in page fault path, while the non-light is used by khugepaged.
macro_rules! GFP_ATOMIC {
    () => {
        (BIT!(___GFP_HIGH_BIT as i32) as u32)
            | (BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32) as u32)
    };
}

macro_rules! GFP_KERNEL {
    () => {
        ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32)
            | BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
            | (BIT!(___GFP_IO_BIT as i32) as u32) | (BIT!(___GFP_FS_BIT as i32) as u32)
    };
}

const HASH_DEFAULT_SIZE: u64 = 64u64;

const HASH_MIN_SIZE: u32 = 4u32;

macro_rules! INIT_RHT_NULLS_HEAD {
    ($ptr:expr) => {
        $ptr = core::ptr::null_mut::<rhash_lock_head>();
    };
}

/// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
/// 0 otherwise.  Note that CONFIG_FOO=y results in "#define CONFIG_FOO 1" in
/// autoconf.h, while CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1".
macro_rules! IS_ENABLED__2 {
    () => {
        __or!()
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

/// IS_ERR_VALUE - Detect an error pointer.
/// @x: The pointer to check.
///
/// Like IS_ERR(), but does not generate a compiler warning if result is unused.
macro_rules! IS_ERR_VALUE {
    ($x:expr) => {
        unlikely!(((($x) as *mut ()) as u64) >= (4095i32.wrapping_neg() as u64))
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

const JHASH_INITVAL: u32 = 0xdeadbeefu32;

/// Maximum size for which we actually use a slab cache
macro_rules! KMALLOC_MAX_CACHE_SIZE {
    () => {
        1u64 << 12i32.wrapping_add(1i32)
    };
}

const KMALLOC_MIN_SIZE: i32 = 1i32 << 3i32;

const KMALLOC_SHIFT_LOW: i32 = 3i32;

const PAGE_SHIFT: i32 = 12i32;

macro_rules! PAGE_SIZE {
    () => {
        _AC!() << 12i32
    };
}

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

/// We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
macro_rules! PREEMPT_NEED_RESCHED {
    () => {
        !((1i64.wrapping_neg() as u64) >> 1i32)
    };
}

/// RCU_INITIALIZER() - statically initialize an RCU-protected global variable
/// @v: The value to statically initialize with.
macro_rules! RCU_INITIALIZER {
    ($v:expr) => {
        $v
    };
}

macro_rules! RCU_LOCKDEP_WARN {
    ($c:expr) => {
        loop {
            let __v: bool = if 0i32 != 0i32 {
                $c
            } else {
                false
            };
            if !__v {
                break;
            }
        }
    };
}

macro_rules! RCU_LOCKDEP_WARN__2 {
    ($c:expr) => {
        while 0i32 != 0i32 && $c {}
    };
}

macro_rules! RELOC_HIDE {
    ($ptr:expr, $off:expr) => {
        (($ptr) as u64).wrapping_add(($off) as u64) as *mut ()
    };
}

const RHT_ELASTICITY: u32 = 16u32;

/// NULLS_MARKER() expects a hash value with the low
/// bits mostly likely to be significant, and it discards
/// the msb.
/// We give it an address, in which the bottom bit is
/// always 0, and the msb might be significant.
/// So we shift the address down one bit to align with
/// expectations and avoid losing a significant bit.
///
/// We never store the NULLS_MARKER in the hash table
/// itself as we need the lsb for locking.
/// Instead we store a NULL
macro_rules! RHT_NULLS_MARKER {
    ($ptr:expr) => {
        (1 | ((((($ptr) as u64) as i64) >> 1i32 << 1i32) as u64)) as *mut ()
    };
}

const SINGLE_DEPTH_NESTING: i32 = 1i32;

const SIZE_MAX: u64 = !(0i32 as u64);

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! X86_EFLAGS_IF {
    () => {
        _BITUL!(9i32)
    };
}

macro_rules! _AC {
    () => {
        __AC!()
    };
}

macro_rules! _AC__2 {
    () => {
        __AC__2!()
    };
}

const _BITOPS_LONG_SHIFT: i32 = 6i32;

macro_rules! _BITUL {
    ($x:expr) => {
        _UL!() << $x
    };
}

macro_rules! _UL {
    () => {
        _AC!()
    };
}

macro_rules! __AC__2 {
    () => {
        0xdead000000000000u64
    };
}

macro_rules! __AC {
    () => {
        1u64
    };
}

/// Caller can reclaim
macro_rules! __GFP_DIRECT_RECLAIM {
    () => {
        BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32
    };
}

/// Physical address zone modifiers (see linux/mmzone.h - low four bits)
///
/// Do not put any conditional on these. If necessary modify the definitions
/// without the underscores and use them consistently. The definitions here may
/// be used in bit comparisons.
macro_rules! __GFP_DMA {
    () => {
        BIT!(___GFP_DMA_BIT as i32) as u32
    };
}

macro_rules! __GFP_NOFAIL {
    () => {
        BIT!(___GFP_NOFAIL_BIT as i32) as u32
    };
}

/// DOC: Action modifiers
///
/// Action modifiers
///
/// %__GFP_NOWARN suppresses allocation failure reports.
///
/// %__GFP_COMP address compound page metadata.
///
/// %__GFP_ZERO returns a zeroed page on success.
///
/// %__GFP_ZEROTAGS zeroes memory tags at allocation time. Setting memory tags at
/// the same time as zeroing memory (e.g., with __GFP_ZERO) has minimal
/// additional performance impact. However, __GFP_ZEROTAGS also zeroes the tags
/// even if memory is not getting zeroed at allocation time (e.g.,
/// with init_on_free).
///
/// %__GFP_SKIP_KASAN makes KASAN skip unpoisoning on page allocation.
/// Used for userspace and vmalloc pages; the latter are unpoisoned by
/// kasan_unpoison_vmalloc instead. If passed to vmalloc, kasan_unpoison_vmalloc
/// is skipped too. For userspace pages, results in poisoning being skipped as
/// well, see should_skip_kasan_poison for details. Only effective in HW_TAGS mode.
macro_rules! __GFP_NOWARN {
    () => {
        BIT!(___GFP_NOWARN_BIT as i32) as u32
    };
}

/// DOC: Page mobility and placement hints
///
/// Page mobility and placement hints
///
/// These flags provide hints about how mobile the page is. Pages with similar
/// mobility are placed within the same pageblocks to minimise problems due
/// to external fragmentation.
///
/// %__GFP_MOVABLE (also a zone modifier) indicates that the page can be
/// moved by page migration during memory compaction or can be reclaimed.
///
/// %__GFP_RECLAIMABLE is used for slab allocations that specify
/// SLAB_RECLAIM_ACCOUNT and whose pages can be freed via shrinkers.
///
/// %__GFP_WRITE indicates the caller intends to dirty the page. Where possible,
/// these pages will be spread between local zones to avoid all the dirty
/// pages being in one zone (fair zone allocation policy).
///
/// %__GFP_HARDWALL enforces the cpuset memory allocation policy.
///
/// %__GFP_THISNODE forces the allocation to be satisfied from the requested
/// node with no fallbacks or placement policy enforcements.
///
/// %__GFP_ACCOUNT causes the allocation to be accounted to the active
/// cgroup context.
macro_rules! __GFP_RECLAIMABLE {
    () => {
        BIT!(___GFP_RECLAIMABLE_BIT as i32) as u32
    };
}

macro_rules! __READ_ONCE {
    ($x:expr) => {
        unsafe { core::ptr::read_volatile(core::ptr::addr_of!($x) as *const i32) }
    };
}

macro_rules! __WRITE_ONCE__13 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut rhlist_head,
                ($val) as *mut rhlist_head,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__2 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut list_head,
                $val,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__6 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut rhash_head,
                $val,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__15 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut rhlist_head,
                $val,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__7 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut rhash_lock_head,
                $val,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__4 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut i32, $val)
        };
    };
}

macro_rules! __WRITE_ONCE__8 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut bucket_table,
                $val,
            )
        };
    };
}

macro_rules! ____is_defined {
    () => {
        0i32
    };
}

macro_rules! ____or {
    () => {
        1i32
    };
}

macro_rules! ___is_defined {
    () => {
        ____is_defined!()
    };
}

macro_rules! ___or {
    () => {
        ____or!()
    };
}

/// __acquire() - function to acquire context lock exclusively
/// @x: context lock instance pointer
///
/// No-op function that acquires the given context lock instance @x exclusively.
macro_rules! __acquire__2 {
    ($x:expr) => {
        __acquire_ctx_lock__11(($x) as *const __context_bitlock);
    };
}

/// __acquire_shared() - function to acquire context lock shared
/// @x: context lock instance pointer
///
/// No-op function that acquires the given context lock instance @x with shared
/// access.
macro_rules! __acquire_shared__2 {
    ($x:expr) => {
        __acquire_shared_ctx_lock__6($x);
    };
}

macro_rules! __bitlock {
    ($bitnum:expr, $addr:expr) => {
        $addr.wrapping_offset(($bitnum) as isize) as *mut __context_bitlock
    };
}

macro_rules! __cmp_once__4 {
    ($type:ty, $x:expr, $y:expr) => {
        {
            let mut __v: i32;
            let __UNIQUE_ID_x__1: $type = $x;
            let __UNIQUE_ID_y__1: $type = ($y) as $type;
            __v = if (__UNIQUE_ID_x__1 as i32) > (__UNIQUE_ID_y__1 as i32) {
                __UNIQUE_ID_x__1 as i32
            } else {
                __UNIQUE_ID_y__1 as i32
            };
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
    ($ptr:expr) => {
        {
            let mut __v: u32;
            let __get_unaligned_ctrl_type: Option<&u32> = None;
            let mut __get_unaligned_val: u32 = 0u32;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (($ptr) as *mut ()) as *const u8,
                    core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
                    (core::mem::size_of::<u32>() as u64) as usize,
                )
            };
            __v = __get_unaligned_val;
            __v
        }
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

macro_rules! __is_nonneg {
    ($ux:expr) => {
        statically_true!((($ux) as i64) >= 0)
    };
}

/// __jhash_final - final mixing of 3 32-bit values (a,b,c) into c
macro_rules! __jhash_final {
    ($a:expr, $b:expr, $c:expr) => {
        $c ^= $b;
        $c = $c.wrapping_sub(rol32($b, 14u32));
        $a ^= $c;
        $a = $a.wrapping_sub(rol32($c, 11u32));
        $b ^= $a;
        $b = $b.wrapping_sub(rol32($a, 25u32));
        $c ^= $b;
        $c = $c.wrapping_sub(rol32($b, 16u32));
        $a ^= $c;
        $a = $a.wrapping_sub(rol32($c, 4u32));
        $b ^= $a;
        $b = $b.wrapping_sub(rol32($a, 14u32));
        $c ^= $b;
        $c = $c.wrapping_sub(rol32($b, 24u32));
    };
}

/// __jhash_mix - mix 3 32-bit values reversibly.
macro_rules! __jhash_mix {
    ($a:expr, $b:expr, $c:expr) => {
        $a = $a.wrapping_sub($c);
        $a ^= rol32($c, 4u32);
        $c = $c.wrapping_add($b);
        $b = $b.wrapping_sub($a);
        $b ^= rol32($a, 6u32);
        $a = $a.wrapping_add($c);
        $c = $c.wrapping_sub($b);
        $c ^= rol32($b, 8u32);
        $b = $b.wrapping_add($a);
        $a = $a.wrapping_sub($c);
        $a ^= rol32($c, 16u32);
        $c = $c.wrapping_add($b);
        $b = $b.wrapping_sub($a);
        $b ^= rol32($a, 19u32);
        $a = $a.wrapping_add($c);
        $c = $c.wrapping_sub($b);
        $c ^= rol32($b, 4u32);
        $b = $b.wrapping_add($a);
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__11 {
    () => {
        ((const { core::mem::size_of::<*mut rhash_lock_head>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut rhash_lock_head>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut rhash_lock_head>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut rhash_lock_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__2 {
    () => {
        ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__6 {
    () => {
        ((const { core::mem::size_of::<*mut mnt_idmap>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut mnt_idmap>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut mnt_idmap>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut mnt_idmap>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__7 {
    () => {
        ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__23 {
    () => {
        ((const {
            core::mem::size_of::<Option<unsafe extern "C" fn(*mut callback_head)>>()
        }) as u64) == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const {
                core::mem::size_of::<Option<unsafe extern "C" fn(*mut callback_head)>>()
            }) as u64) == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const {
                core::mem::size_of::<Option<unsafe extern "C" fn(*mut callback_head)>>()
            }) as u64) == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const {
                core::mem::size_of::<Option<unsafe extern "C" fn(*mut callback_head)>>()
            }) as u64) == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__8 {
    () => {
        ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__13 {
    () => {
        ((const { core::mem::size_of::<*mut rhlist_head>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut rhlist_head>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut rhlist_head>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut rhlist_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__3 {
    () => {
        ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<u64>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<u64>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<u64>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__16 {
    () => {
        ((const { core::mem::size_of::<*mut nested_table>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut nested_table>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut nested_table>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut nested_table>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

macro_rules! __or {
    () => {
        ___or!()
    };
}

/// __release() - function to release context lock exclusively
/// @x: context lock instance pointer
///
/// No-op function that releases the given context lock instance @x.
macro_rules! __release__2 {
    ($x:expr) => {
        __release_ctx_lock__11(($x) as *const __context_bitlock);
    };
}

/// __release_shared() - function to release context lock shared
/// @x: context lock instance pointer
///
/// No-op function that releases the given context lock instance @x with shared
/// access.
macro_rules! __release_shared__2 {
    ($x:expr) => {
        __release_shared_ctx_lock__6($x);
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

macro_rules! __types_ok {
    ($ux:expr, $uy:expr) => {
        __sign_use__2!($ux) & __sign_use__2!($uy)
    };
}

/// __verify_pcpu_ptr() verifies @ptr is a percpu pointer without evaluating
/// @ptr and is invoked once before a percpu area is accessed by all
/// accessors and operations.  This is performed in the generic part of
/// percpu and arch overrides don't need to worry about it; however, if an
/// arch wants to implement an arch-specific percpu accessor or operation,
/// it may use __verify_pcpu_ptr() to verify the parameters.
///
/// + 0 is required in order to convert the pointer type from a
/// potential array type to a pointer to a single item of the array.
macro_rules! __verify_pcpu_ptr {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<*mut task_struct>()
            as *const ();
        __vpp_verify;
    };
}

macro_rules! absolute_pointer {
    ($val:expr) => {
        RELOC_HIDE!(($val) as *mut (), 0i32)
    };
}

macro_rules! alloc_tag_record {
    () => {};
}

macro_rules! alloc_tag_restore {
    () => {};
}

/// check_add_overflow() - Calculate addition with overflow checking
/// @a: first addend
/// @b: second addend
/// @d: pointer to store sum
///
/// Returns true on wrap-around, false otherwise.
///
/// *@d holds the results of the attempted addition, regardless of whether
/// wrap-around occurred.
macro_rules! check_add_overflow {
    ($a:expr, $b:expr, $d:expr) => {
        __must_check_overflow(
            {
                let __t: i128 = (($a) as i128) + (($b) as i128);
                unsafe {
                    *$d = __t as u64;
                }
                ((__t as u64) as i128) != __t
            },
        )
    };
}

/// check_mul_overflow() - Calculate multiplication with overflow checking
/// @a: first factor
/// @b: second factor
/// @d: pointer to store product
///
/// Returns true on wrap-around, false otherwise.
///
/// *@d holds the results of the attempted multiplication, regardless of whether
/// wrap-around occurred.
macro_rules! check_mul_overflow {
    ($a:expr, $b:expr, $d:expr) => {
        __must_check_overflow(
            {
                let __t: i128 = ($a) as i128;
                let __t2: i128 = ($b) as i128;
                let __t3: i128 = __t.wrapping_mul(__t2);
                unsafe {
                    *$d = __t3 as u64;
                }
                __t.checked_mul(__t2).is_none() || ((__t3 as u64) as i128) != __t3
            },
        )
    };
}

macro_rules! cond_resched {
    () => {
        let mut __v: i32;
        __might_resched(
            c"/home/takashi/c-corpus/linux/lib/rhashtable.c".as_ptr() as *const u8,
            345i32,
            0u32,
        );
        __v = _cond_resched();
    };
}

macro_rules! cond_resched__2 {
    () => {
        let mut __v: i32;
        __might_resched(
            c"/home/takashi/c-corpus/linux/lib/rhashtable.c".as_ptr() as *const u8,
            1315i32,
            0u32,
        );
        __v = _cond_resched();
    };
}

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of__8 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__32!($type) as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of__4 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__7!() as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__27!($type) as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of__20 {
    ($ptr:expr) => {
        {
            let mut __v: *mut rhashtable_walker;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__26!() as isize)) as *mut ())
                    as *mut rhashtable_walker
            };
            __v
        }
    };
}

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of__25 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__13!($type) as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

/// disable_context_analysis() - disables context analysis
///
/// Disables context analysis. Must be paired with a later
/// enable_context_analysis().
macro_rules! disable_context_analysis {
    () => {};
}

macro_rules! get_unaligned {
    ($ptr:expr) => {
        __get_unaligned_t__3!($ptr)
    };
}

/// ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
/// @n: parameter
///
/// constant-capable log of base 2 calculation
/// - this can be used to initialise global variables from constant data, hence
/// the massive ternary operator construction
///
/// selects the appropriately-sized optimised version depending on sizeof(n)
macro_rules! ilog2__4 {
    ($n:expr) => {
        if 1i32 != 0i32 {
            if ($n) < 2 { 0i32 } else { 63i32.wrapping_sub($n.leading_zeros() as i32) }
        } else if (core::mem::size_of::<u64>() as u64) <= 4 {
            __ilog2_u32(($n) as u32)
        } else {
            __ilog2_u64($n)
        }
    };
}

/// ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
/// @n: parameter
///
/// constant-capable log of base 2 calculation
/// - this can be used to initialise global variables from constant data, hence
/// the massive ternary operator construction
///
/// selects the appropriately-sized optimised version depending on sizeof(n)
macro_rules! ilog2__2 {
    ($n:expr) => {
        if unsafe { __slate_intrinsic_1c5364fcd9da51fe($n) } {
            if ($n) < 2 {
                0i32
            } else {
                63i32.wrapping_sub((($n) as u64).leading_zeros() as i32)
            }
        } else if (core::mem::size_of::<u32>() as u64) <= 4 {
            __ilog2_u32($n)
        } else {
            __ilog2_u64(($n) as u64)
        }
    };
}

/// ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
/// @n: parameter
///
/// constant-capable log of base 2 calculation
/// - this can be used to initialise global variables from constant data, hence
/// the massive ternary operator construction
///
/// selects the appropriately-sized optimised version depending on sizeof(n)
macro_rules! ilog2__5 {
    ($n:expr) => {
        if unsafe { __slate_intrinsic_a39e427d3b6c2df4($n) } {
            if ($n) < 2 {
                0i32
            } else {
                63i32.wrapping_sub((($n) as u64).leading_zeros() as i32)
            }
        } else if (core::mem::size_of::<i32>() as u64) <= 4 {
            __ilog2_u32(($n) as u32)
        } else {
            __ilog2_u64(($n) as u64)
        }
    };
}

/// ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
/// @n: parameter
///
/// constant-capable log of base 2 calculation
/// - this can be used to initialise global variables from constant data, hence
/// the massive ternary operator construction
///
/// selects the appropriately-sized optimised version depending on sizeof(n)
macro_rules! ilog2__3 {
    ($n:expr) => {
        if unsafe { __slate_intrinsic_f217c4720f04f6db($n) } {
            if ($n) < 2 { 0i32 } else { 63i32.wrapping_sub($n.leading_zeros() as i32) }
        } else if (core::mem::size_of::<u64>() as u64) <= 4 {
            __ilog2_u32(($n) as u32)
        } else {
            __ilog2_u64($n)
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

macro_rules! kcsan_check_atomic_read {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access($ptr, $size, 1i32 << 2i32);
    };
}

macro_rules! kcsan_check_atomic_read_write {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access($ptr, $size, 1i32 << 2i32 | 1i32 << 0i32 | 1i32 << 1i32);
    };
}

macro_rules! kcsan_check_atomic_write {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access(
            absolute_pointer!($ptr) as *const (),
            $size,
            1i32 << 2i32 | 1i32 << 0i32,
        );
    };
}

macro_rules! kcsan_mb {
    () => {};
}

macro_rules! kcsan_release {
    () => {};
}

macro_rules! kcsan_rmb {
    () => {};
}

macro_rules! kmalloc_index {
    ($s:expr) => {
        __kmalloc_index($s, 1i32 != 0i32)
    };
}

/// Subtract two ktime_t variables. rem = lhs -rhs:
macro_rules! ktime_sub {
    ($lhs:expr, $rhs:expr) => {
        $lhs.wrapping_sub($rhs)
    };
}

macro_rules! likely__4 {
    ($x:expr) => {
        !(!(($x) != None)) as i64
    };
}

macro_rules! likely__2 {
    ($x:expr) => {
        !(!(($x) != 0)) as i64
    };
}

macro_rules! likely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__7 {
    ($ptr:expr) => {
        container_of__20!($ptr)
    };
}

/// list_entry_is_head - test if the entry points to the head of the list
/// @pos:	the type * to cursor
/// @head:	the head for your list.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry_is_head {
    ($pos:expr, $head:expr, $member:ident) => {
        list_is_head(
            unsafe { core::ptr::addr_of_mut!((*$pos).$member) as *const list_head },
            ($head) as *const list_head,
        )
    };
}

/// list_first_entry - get the first element from a list
/// @ptr:	the list head to take the element from.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
///
/// Note, that list is expected to be not empty.
macro_rules! list_first_entry {
    ($ptr:expr) => {
        unsafe { list_entry__7!((*$ptr).next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__5 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__7!((*$pos).$member.next) }
    };
}

macro_rules! local_irq_restore {
    ($flags:expr) => {
        raw_local_irq_restore!($flags);
    };
}

macro_rules! local_irq_save {
    ($flags:expr) => {
        raw_local_irq_save!($flags);
    };
}

macro_rules! lock_acquire {
    () => {};
}

macro_rules! lock_acquire_exclusive {
    () => {
        lock_acquire!();
    };
}

macro_rules! lock_map_acquire {
    () => {
        lock_acquire_exclusive!();
    };
}

macro_rules! lock_map_release {
    () => {
        lock_release!();
    };
}

macro_rules! lock_release {
    () => {};
}

macro_rules! lockdep_init_map {
    ($name:expr, $key:expr) => {
        $name;
        $key;
    };
}

/// max_t - return maximum of two values, using the specified type
/// @type: data type to use
/// @x: first value
/// @y: second value
macro_rules! max_t {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once__4!($type, $x, $y)
    };
}

/// mutex_init_with_key - initialize a mutex with a given lockdep key
/// @mutex: the mutex to be initialized
/// @key: the lockdep key to be associated with the mutex
///
/// Initialize the mutex to the unlocked state.
///
/// It is not allowed to initialize an already locked mutex.
macro_rules! mutex_init_with_key {
    ($mutex:expr, $key:expr) => {
        __mutex_init($mutex, c"&ht->mutex".as_ptr() as *const u8, $key);
    };
}

macro_rules! offsetof__13 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, run_irq_work) as u64
    };
}

macro_rules! offsetof__7 {
    () => {
        32u64
    };
}

macro_rules! offsetof__26 {
    () => {
        core::mem::offset_of!(rhashtable_walker, list) as u64
    };
}

macro_rules! offsetof__27 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, rhead) as u64
    };
}

macro_rules! offsetof__32 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, run_work) as u64
    };
}

macro_rules! preempt_count_add {
    ($val:expr) => {
        __preempt_count_add($val);
    };
}

macro_rules! preempt_count_dec_and_test {
    () => {
        __preempt_count_dec_and_test()
    };
}

macro_rules! preempt_count_inc {
    () => {
        preempt_count_add!(1i32);
    };
}

macro_rules! raw_check_bogus_irq_restore {
    () => {};
}

macro_rules! raw_local_irq_restore {
    ($flags:expr) => {
        typecheck!(u64);
        raw_check_bogus_irq_restore!();
        arch_local_irq_restore($flags);
    };
}

macro_rules! raw_local_irq_save {
    ($flags:expr) => {
        typecheck!(u64);
        $flags = arch_local_irq_save();
    };
}

macro_rules! raw_local_save_flags {
    ($flags:expr) => {
        typecheck!(u64);
        $flags = arch_local_save_flags();
    };
}

macro_rules! raw_spin_lock {
    ($lock:expr) => {
        unsafe { _raw_spin_lock($lock) };
    };
}

macro_rules! raw_spin_unlock {
    ($lock:expr) => {
        unsafe { _raw_spin_unlock($lock) };
    };
}

macro_rules! rcu_lock_acquire {
    () => {};
}

macro_rules! rcu_lock_release {
    () => {};
}

/// rounddown_pow_of_two - round the given value down to nearest power of two
/// @n: parameter
///
/// round the given value down to the nearest power of two
/// - the result is undefined when n == 0
/// - this can be used to initialise global variables from constant data
macro_rules! rounddown_pow_of_two {
    ($n:expr) => {
        if unsafe { __slate_intrinsic_1c5364fcd9da51fe($n) } {
            1u64 << ilog2__2!($n)
        } else {
            __rounddown_pow_of_two(($n) as u64)
        }
    };
}

/// roundup_pow_of_two - round the given value up to nearest power of two
/// @n: parameter
///
/// round the given value up to the nearest power of two
/// - the result is undefined when n == 0
/// - this can be used to initialise global variables from constant data
macro_rules! roundup_pow_of_two__4 {
    ($n:expr) => {
        if unsafe { __slate_intrinsic_b52e897e44daaa8($n) } {
            if (($n) as i32) == 1 {
                1u64
            } else {
                1u64 << ilog2__5!((($n) as i32).wrapping_sub(1)).wrapping_add(1)
            }
        } else {
            __roundup_pow_of_two(($n) as u64)
        }
    };
}

/// roundup_pow_of_two - round the given value up to nearest power of two
/// @n: parameter
///
/// round the given value up to the nearest power of two
/// - the result is undefined when n == 0
/// - this can be used to initialise global variables from constant data
macro_rules! roundup_pow_of_two {
    ($n:expr) => {
        if unsafe { __slate_intrinsic_1c5364fcd9da51fe($n) } {
            if ($n) == 1 {
                1u64
            } else {
                1u64 << ilog2__2!($n.wrapping_sub(1)).wrapping_add(1)
            }
        } else {
            __roundup_pow_of_two(($n) as u64)
        }
    };
}

/// roundup_pow_of_two - round the given value up to nearest power of two
/// @n: parameter
///
/// round the given value up to the nearest power of two
/// - the result is undefined when n == 0
/// - this can be used to initialise global variables from constant data
macro_rules! roundup_pow_of_two__2 {
    ($n:expr) => {
        if unsafe { __slate_intrinsic_a39e427d3b6c2df4($n) } {
            if ($n) == 1 {
                1u64
            } else {
                1u64 << ilog2__5!($n.wrapping_sub(1)).wrapping_add(1)
            }
        } else {
            __roundup_pow_of_two(($n) as u64)
        }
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

/// Check at compile time that something is of a particular type.
/// Always evaluates to 1 so you may use it easily in comparisons.
macro_rules! typecheck {
    ($type:ty) => {
        let mut __v: i32;
        let mut __dummy: $type = 0;
        let mut __dummy2: $type = 0;
        core::ptr::addr_of_mut!(__dummy) == core::ptr::addr_of_mut!(__dummy2);
        __v = 1;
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
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut __preempt_count: u64;
    static mut __SCK__preempt_schedule: static_call_key;
    static mut __SCK__cond_resched: static_call_key;
    static mut RCU: *const __ctx_lock_RCU;
    static mut sighand_cachep: *mut kmem_cache;
    static mut system_percpu_wq: *mut workqueue_struct;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __cmpxchg_wrong_size();
    fn __cond_resched() -> i32;
    fn __bad_size_call_parameter();
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memcmp(arg0: *const (), arg1: *const (), arg2: u64) -> i32;
    fn __compiletime_assert_18();
    fn __compiletime_assert_19();
    fn __compiletime_assert_20();
    fn __compiletime_assert_23();
    fn get_random_u32() -> u32;
    fn __compiletime_assert_59();
    fn lockdep_is_held(arg0: *const ()) -> i32;
    fn _raw_spin_lock(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock(arg0: *mut raw_spinlock);
    fn __SCT__cond_resched() -> i32;
    fn call_rcu(
        arg0: *mut callback_head,
        arg1: Option<unsafe extern "C" fn(*mut callback_head)>,
    );
    fn __rcu_read_lock();
    fn __rcu_read_unlock();
    fn rcu_is_watching() -> bool;
    fn __compiletime_assert_107();
    fn mutex_init_generic(arg0: *mut mutex);
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_unlock(arg0: *mut mutex);
    fn queue_work_on(
        arg0: i32,
        arg1: *mut workqueue_struct,
        arg2: *mut work_struct,
    ) -> bool;
    fn cancel_work_sync(arg0: *mut work_struct) -> bool;
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_344();
    fn irq_work_queue(arg0: *mut irq_work) -> bool;
    fn irq_work_sync(arg0: *mut irq_work);
    fn kfree(arg0: *const ());
    fn __compiletime_assert_356();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kvmalloc_node_noprof(arg0: u64, arg1: u64, arg2: u32, arg3: i32) -> *mut ();
    fn kvfree(arg0: *const ());
    fn kvfree_atomic(arg0: *const ());
    fn __compiletime_assert_419();
    #[link_name = "memcpy"]
    fn __builtin_memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn __compiletime_assert_485();
    fn __compiletime_assert_487();
    fn __compiletime_assert_488();
    fn __compiletime_assert_489();
    fn __compiletime_assert_490();
    fn __compiletime_assert_491();
    fn __compiletime_assert_492();
    fn __compiletime_assert_493();
    fn __compiletime_assert_537();
    fn __compiletime_assert_539();
    fn __compiletime_assert_541();
    fn __compiletime_assert_542();
    fn __compiletime_assert_543();
    fn __compiletime_assert_544();
    fn __compiletime_assert_545();
    fn __compiletime_assert_546();
    fn __compiletime_assert_547();
    fn __compiletime_assert_548();
    fn __compiletime_assert_550();
    fn __compiletime_assert_552();
    fn __compiletime_assert_553();
    fn __compiletime_assert_554();
    fn __compiletime_assert_555();
    fn __compiletime_assert_556();
    fn __compiletime_assert_557();
    fn __compiletime_assert_559();
    fn __compiletime_assert_560();
    fn __compiletime_assert_561();
    fn __compiletime_assert_563();
    fn __compiletime_assert_565();
    fn __compiletime_assert_567();
    fn __compiletime_assert_570();
    fn __compiletime_assert_572();
    fn __compiletime_assert_574();
    fn __compiletime_assert_576();
    fn __compiletime_assert_581();
    fn __compiletime_assert_583();
    fn __compiletime_assert_585();
    fn __compiletime_assert_587();
    fn __compiletime_assert_590();
    fn __compiletime_assert_592();
    fn __compiletime_assert_594();
    fn __compiletime_assert_596();
    fn __compiletime_assert_598();
    fn __compiletime_assert_604();
    fn __compiletime_assert_607();
    fn __compiletime_assert_612();
    fn __compiletime_assert_616();
    fn __compiletime_assert_618();
    fn __compiletime_assert_620();
    fn __compiletime_assert_622();
    fn __compiletime_assert_624();
    fn __compiletime_assert_628();
    fn __compiletime_assert_630();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_a39e427d3b6c2df4(arg0: i32) -> bool;
    #[link_name = "llvm.is.constant.i16"]
    fn __slate_intrinsic_b52e897e44daaa8(arg0: u16) -> bool;
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_e1c548fa55baa574(arg0: i64) -> bool;
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_f217c4720f04f6db(arg0: u64) -> bool;
}

// The type of an index into the pagecache.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_types_h_188 {
    counter: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_types_h_195 {
    counter: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct list_head {
    next: *mut list_head,
    prev: *mut list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hlist_head {
    first: *mut hlist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hlist_node {
    next: *mut hlist_node,
    pprev: *mut *mut hlist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct callback_head {
    next: *mut callback_head,
    func: Option<unsafe extern "C" fn(*mut callback_head)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcuwait {
    task: *mut task_struct,
}

fn kasan_check_read(p: *const (), size: u32) -> bool {
    true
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
// kcsan_check_read_write - check regular read-write access for races
//
// @ptr: address of access
// @size: size of access
// ASSERT_EXCLUSIVE_WRITER - assert no concurrent writes to @var
//
// Assert that there are no concurrent writes to @var; other readers are
// allowed. This assertion can be used to specify properties of concurrent code,
// where violation cannot be detected as a normal data race.
//
// For example, if we only have a single writer, but multiple concurrent
// readers, to avoid data races, all these accesses must be marked; even
// concurrent marked writes racing with the single writer are bugs.
// Unfortunately, due to being marked, they are no longer data races. For cases
// like these, we can use the macro as follows:
//
// .. code-block:: c
//
// 	void writer(void) {
// 		spin_lock(&update_foo_lock);
// 		ASSERT_EXCLUSIVE_WRITER(shared_foo);
// 		WRITE_ONCE(shared_foo, ...);
// 		spin_unlock(&update_foo_lock);
// 	}
// 	void reader(void) {
// 		// update_foo_lock does not need to be held!
// 		... = READ_ONCE(shared_foo);
// 	}
//
// Note: ASSERT_EXCLUSIVE_WRITER_SCOPED(), if applicable, performs more thorough
// checking if a clear scope where no concurrent writes are expected exists.
//
// @var: variable to assert on
// ASSERT_EXCLUSIVE_ACCESS - assert no concurrent accesses to @var
//
// Assert that there are no concurrent accesses to @var (no readers nor
// writers). This assertion can be used to specify properties of concurrent
// code, where violation cannot be detected as a normal data race.
//
// For example, where exclusive access is expected after determining no other
// users of an object are left, but the object is not actually freed. We can
// check that this property actually holds as follows:
//
// .. code-block:: c
//
// 	if (refcount_dec_and_test(&obj->refcnt)) {
// 		ASSERT_EXCLUSIVE_ACCESS(*obj);
// 		do_some_cleanup(obj);
// 		release_for_reuse(obj);
// 	}
//
// Note:
//
// 1. ASSERT_EXCLUSIVE_ACCESS_SCOPED(), if applicable, performs more thorough
//    checking if a clear scope where no concurrent accesses are expected exists.
//
// 2. For cases where the object is freed, `KASAN <kasan.html>`_ is a better
//    fit to detect use-after-free bugs.
//
// @var: variable to assert on
// ASSERT_EXCLUSIVE_BITS - assert no concurrent writes to subset of bits in @var
//
// Bit-granular variant of ASSERT_EXCLUSIVE_WRITER().
//
// Assert that there are no concurrent writes to a subset of bits in @var;
// concurrent readers are permitted. This assertion captures more detailed
// bit-level properties, compared to the other (word granularity) assertions.
// Only the bits set in @mask are checked for concurrent modifications, while
// ignoring the remaining bits, i.e. concurrent writes (or reads) to ~mask bits
// are ignored.
//
// Use this for variables, where some bits must not be modified concurrently,
// yet other bits are expected to be modified concurrently.
//
// For example, variables where, after initialization, some bits are read-only,
// but other bits may still be modified concurrently. A reader may wish to
// assert that this is true as follows:
//
// .. code-block:: c
//
// 	ASSERT_EXCLUSIVE_BITS(flags, READ_ONLY_MASK);
// 	foo = (READ_ONCE(flags) & READ_ONLY_MASK) >> READ_ONLY_SHIFT;
//
// Note: The access that immediately follows ASSERT_EXCLUSIVE_BITS() is assumed
// to access the masked bits only, and KCSAN optimistically assumes it is
// therefore safe, even in the presence of data races, and marking it with
// READ_ONCE() is optional from KCSAN's point-of-view. We caution, however, that
// it may still be advisable to do so, since we cannot reason about all compiler
// optimizations when it comes to bit manipulations (on the reader and writer
// side). If you are sure nothing can go wrong, we can write the above simply
// as:
//
// .. code-block:: c
//
// 	ASSERT_EXCLUSIVE_BITS(flags, READ_ONLY_MASK);
// 	foo = (flags & READ_ONLY_MASK) >> READ_ONLY_SHIFT;
//
// Another example, where this may be used, is when certain bits of @var may
// only be modified when holding the appropriate lock, but other bits may still
// be modified concurrently. Writers, where other bits may change concurrently,
// could use the assertion as follows:
//
// .. code-block:: c
//
// 	spin_lock(&foo_lock);
// 	ASSERT_EXCLUSIVE_BITS(flags, FOO_MASK);
// 	old_flags = flags;
// 	new_flags = (old_flags & ~FOO_MASK) | (new_foo << FOO_SHIFT);
// 	if (cmpxchg(&flags, old_flags, new_flags) != old_flags) { ... }
// 	spin_unlock(&foo_lock);
//
// @var: variable to assert on
// @mask: only check for modifications to bits set in @mask
#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_static_call_types_h_65 {
    r#type: u64,
    mods: *mut static_call_mod,
    sites: *mut static_call_site,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_call_mod {}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_call_site {
    addr: i32,
    key: i32,
}

// __ADDRESSABLE() is used to ensure the key symbol doesn't get stripped from
// the symbol table so that objtool can reference it when it generates the
// .static_call_sites section.
#[repr(C)]
#[derive(Clone, Copy)]
struct static_call_key {
    func: *mut (),
    __slate_anon_1: __SlateRecord_static_call_types_h_65,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_qspinlock_types_h_15 {
    val: __SlateRecord_types_h_188,
    __slate_anon_1: __SlateRecord_qspinlock_types_h_24,
    __slate_anon_2: __SlateRecord_qspinlock_types_h_28,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_qspinlock_types_h_24 {
    locked: u8,
    pending: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_qspinlock_types_h_28 {
    locked_pending: u16,
    tail: u16,
}

#[inline(always)]
fn __must_check_overflow(overflow: bool) -> bool {
    unlikely!(overflow) != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_qrwlock_types_h_14 {
    cnts: __SlateRecord_types_h_188,
    __slate_anon_1: __SlateRecord_qrwlock_types_h_16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_qrwlock_types_h_16 {
    wlocked: u8,
    __lstate: [u8; 3],
}

// check_sub_overflow() - Calculate subtraction with overflow checking
// @a: minuend; value to subtract from
// @b: subtrahend; value to subtract from @a
// @d: pointer to store difference
//
// Returns true on wrap-around, false otherwise.
//
// *@d holds the results of the attempted subtraction, regardless of whether
// wrap-around occurred.
#[inline(always)]
fn size_mul(factor1: u64, factor2: u64) -> u64 {
    let mut bytes: u64 = 0;
    if check_mul_overflow!(factor1, factor2, core::ptr::addr_of_mut!(bytes)) {
        return SIZE_MAX;
    }
    bytes
}

#[inline(always)]
fn size_add(addend1: u64, addend2: u64) -> u64 {
    let mut bytes: u64 = 0;
    if check_add_overflow!(addend1, addend2, core::ptr::addr_of_mut!(bytes)) {
        return SIZE_MAX;
    }
    bytes
}

// flex_array_size() - Calculate size of a flexible array member
//                     within an enclosing structure.
// @p: Pointer to the structure.
// @member: Name of the flexible array member.
// @count: Number of elements in the array.
//
// Calculates size of a flexible array of @count number of @member
// elements, at the end of structure @p.
//
// Return: number of bytes needed or SIZE_MAX on overflow.
// struct_size() - Calculate size of structure with trailing flexible array.
// @p: Pointer to the structure.
// @member: Name of the array member.
// @count: Number of elements in the array.
//
// Calculates size of memory needed for structure of @p followed by an
// array of @count number of @member elements.
//
// Return: number of bytes needed or SIZE_MAX on overflow.
#[repr(C)]
#[derive(Clone, Copy)]
struct qspinlock {
    __slate_anon_0: __SlateRecord_qspinlock_types_h_15,
}

// Bitfields in the atomic value:
//
// When NR_CPUS < 16K
//  0- 7: locked byte
//  8-15: pending byte
// 16-17: tail index
// 18-31: tail cpu (+1)
//
// When NR_CPUS >= 16K
//  0- 7: locked byte
//     8: pending
//  9-10: tail index
// 11-31: tail cpu (+1)
#[repr(C)]
#[derive(Clone, Copy)]
struct qrwlock {
    __slate_anon_0: __SlateRecord_qrwlock_types_h_14,
    wait_lock: qspinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct module {}

#[repr(C)]
#[derive(Clone, Copy)]
struct lock_class_key {}

impl lock_class_key {
    const ZERO: Self = Self {};
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct lockdep_map {}

#[inline(always)]
fn __acquire_ctx_lock__1(var: &raw_spinlock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__1(var: &raw_spinlock) {}

#[inline(always)]
fn __release_ctx_lock__1(var: &raw_spinlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

impl __SlateRecord_smp_types_h_60 {
    const ZERO: Self = Self {
        u_flags: 0u32,
    };
}

#[inline(always)]
fn __release_shared_ctx_lock__1(var: &raw_spinlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct raw_spinlock {
    raw_lock: qspinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ratelimit_state {
    lock: raw_spinlock,
    interval: i32,
    burst: i32,
    rs_n_left: __SlateRecord_types_h_188,
    missed: __SlateRecord_types_h_188,
    flags: u32,
    begin: u64,
}

#[inline(always)]
fn arch_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    // Note for KASAN: we deliberately don't use READ_ONCE_NOCHECK() here,
    // it's non-inlined function that increases binary size and stack usage.
    unsafe { __READ_ONCE!((*v).counter) }
}

#[inline(always)]
fn arch_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    unsafe {
        __WRITE_ONCE__4!((*v).counter, i);
    }
}

#[inline(always)]
fn arch_atomic_inc(v: *mut __SlateRecord_types_h_188) {
    unsafe {
        core::arch::asm!(
            "lock incl ({0:r})",
            in(reg) core::ptr::addr_of_mut!((*v).counter),
            options(nostack, att_syntax),
        );
    }
}

#[inline(always)]
fn raw_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    arch_atomic_read(v)
}

#[inline(always)]
fn raw_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    arch_atomic_set(v, i);
}

#[inline(always)]
fn raw_atomic_inc(v: *mut __SlateRecord_types_h_188) {
    arch_atomic_inc(v);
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
                    "8: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 8b - ., 3; .popsection\n# {0}",
                    const 8i32,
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
                    "9: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 9b - ., 4; .popsection\n# {0}",
                    const 9i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
}

#[inline(always)]
fn instrument_atomic_read(v: *const (), size: u64) {
    kasan_check_read(v, size as u32);
    kcsan_check_atomic_read!(v, size);
    instrument_atomic_check_alignment(v, size);
}

#[inline(always)]
fn instrument_atomic_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_atomic_write!(v, size);
    instrument_atomic_check_alignment(v, size);
}

#[inline(always)]
fn instrument_atomic_read_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_atomic_read_write!(v, size);
    instrument_atomic_check_alignment(v, size);
}

// instrument_get_user() - add instrumentation to get_user()-like macros
// @to: destination variable, may not be address-taken
//
// get_user() and friends are fragile, so it may depend on the implementation
// whether the instrumentation happens before or after the data is copied from
// the userspace.
#[inline(always)]
fn atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_read(v)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

#[inline(always)]
fn atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    instrument_atomic_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_set(v, i);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

#[inline(always)]
fn atomic_inc(v: *mut __SlateRecord_types_h_188) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_inc(v);
}

#[inline(always)]
fn const_test_bit(nr: u64, addr: *const u64) -> bool {
    let p: *const u64 = (addr as *const u64).wrapping_offset(BIT_WORD!(nr) as isize);
    let mask: u64 = BIT_MASK!(nr);
    let val: u64 = unsafe { *p };
    val & mask != 0
}

#[inline(always)]
fn arch_clear_bit(nr: i64, addr: *mut u64) {
    if unsafe { __slate_intrinsic_e1c548fa55baa574(nr) } {
        unsafe {
            core::arch::asm!(
                "lock andb {1:l},({0:r})",
                in(reg) (((addr as *mut ()) as *const u8)
                    .wrapping_offset((nr >> 3i32) as isize) as *mut ()) as *mut u8,
                in(reg) !(1i32 << (nr & 7i64)),
                options(nostack, att_syntax),
            );
        }
    } else {
        unsafe {
            core::arch::asm!(
                "lock  btrq  {1:r},({0:r})",
                in(reg) addr as *mut i64,
                in(reg) nr,
                options(nostack, att_syntax),
            );
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

#[inline(always)]
fn arch_clear_bit_unlock(nr: i64, addr: *mut u64) {
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    arch_clear_bit(nr, addr);
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_restart_block_h_29 {
    futex: __SlateRecord_restart_block_h_31,
    nanosleep: __SlateRecord_restart_block_h_40,
    poll: __SlateRecord_restart_block_h_50,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_restart_block_h_31 {
    uaddr: *mut u32,
    val: u32,
    flags: u32,
    bitset: u32,
    time: i64,
    uaddr2: *mut u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_restart_block_h_40 {
    clockid: i32,
    r#type: u32,
    __slate_anon_2: __SlateRecord_restart_block_h_43,
    expires: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_restart_block_h_43 {
    rmtp: *mut __kernel_timespec,
    compat_rmtp: *mut old_timespec32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_restart_block_h_50 {
    ufds: *mut pollfd,
    nfds: i32,
    has_timeout: i32,
    end_time: timespec64,
}

#[inline(always)]
fn arch_test_and_set_bit(nr: i64, addr: *mut u64) -> bool {
    let mut __v0: bool;
    let mut c: bool = false;
    {
        let __t0: u8;
        unsafe {
            core::arch::asm!(
                "lock  btsq  {2:r}, ({0:r})\nsetc {1}",
                in(reg) addr,
                lateout(reg_byte) __t0,
                in(reg) nr,
                options(nostack, att_syntax),
            );
        }
        c = __t0 != 0;
    }
    __v0 = c;
    __v0
}

#[inline(always)]
fn arch_test_and_set_bit_lock(nr: i64, addr: *mut u64) -> bool {
    arch_test_and_set_bit(nr, addr)
}

#[inline(always)]
fn constant_test_bit(nr: i64, addr: *const u64) -> bool {
    1u64 << (nr & (BITS_PER_LONG.wrapping_sub(1) as i64))
        & unsafe {
            core::ptr::read_volatile(
                addr.wrapping_offset((nr >> _BITOPS_LONG_SHIFT) as isize),
            )
        } != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

#[inline(always)]
fn variable_test_bit(nr: i64, addr: *const u64) -> bool {
    let mut oldbit: bool = false;
    {
        let __t0: u8;
        unsafe {
            core::arch::asm!(
                " btq  {2:r},({1:r})\nsetc {0}",
                lateout(reg_byte) __t0,
                in(reg) addr as *mut u64,
                in(reg) nr,
                options(nostack, att_syntax),
            );
        }
        oldbit = __t0 != 0;
    }
    oldbit
}

#[inline(always)]
fn arch_test_bit(nr: u64, addr: *const u64) -> bool {
    (if unsafe { __slate_intrinsic_f217c4720f04f6db(nr) } {
        constant_test_bit(nr as i64, addr) as i32
    } else {
        variable_test_bit(nr as i64, addr) as i32
    }) != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mutex_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct compat_robust_list_head {}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

// __ffs - find first set bit in word
// @word: The word to search
//
// Undefined if no bit exists, so code should check against 0 first.
// ffz - find first zero bit in word
// @word: The word to search
//
// Undefined if no zero exists, so code should check against ~0UL first.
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

#[inline(always)]
fn fls64(x: u64) -> i32 {
    let mut bitpos: i32 = -1;
    if unsafe { __slate_intrinsic_f217c4720f04f6db(x) } {
        return if x != 0 { 64i32.wrapping_sub(x.leading_zeros() as i32) } else { 0 };
    }
    // AMD64 says BSRQ won't clobber the dest reg if x==0; Intel64 says the
    // dest reg is undefined if x==0, but their CPU architect says its
    // value is written to set it to the same as before.
    unsafe {
        core::arch::asm!(
            "bsrq {1:r},{0:r}",
            inlateout(reg) bitpos => bitpos,
            in(reg) x,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    bitpos.wrapping_add(1)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {}

#[inline(always)]
fn _test_bit(nr: u64, addr: *const u64) -> bool {
    instrument_atomic_read(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_bit(nr, addr)
}

fn clear_bit_unlock(nr: i64, addr: *mut u64) {
    kcsan_release!();
    instrument_atomic_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_clear_bit_unlock(nr, addr);
}

fn test_and_set_bit_lock(nr: i64, addr: *mut u64) -> bool {
    instrument_atomic_read_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_and_set_bit_lock(nr, addr)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

// The following macros are non-atomic versions of their non-underscored
// counterparts.
// Check that the bitops prototypes are sane
fn rol32(word: u32, shift: u32) -> u32 {
    word << (shift & 31) | word >> (shift.wrapping_neg() & 31)
}

fn fls_long(l: u64) -> u32 {
    if ((const { core::mem::size_of::<u64>() }) as u64) == 4 {
        return fls(l as u32) as u32;
    }
    fls64(l) as u32
}

#[inline(always)]
fn __ilog2_u32(n: u32) -> i32 {
    fls(n).wrapping_sub(1)
}

#[inline(always)]
fn __ilog2_u64(n: u64) -> i32 {
    fls64(n).wrapping_sub(1)
}

fn __roundup_pow_of_two(n: u64) -> u64 {
    1u64 << fls_long(n.wrapping_sub(1))
}

fn __rounddown_pow_of_two(n: u64) -> u64 {
    1u64 << fls_long(n).wrapping_sub(1)
}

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
fn __might_resched(file: *const u8, line: i32, offsets: u32) {}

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

impl llist_node {
    const ZERO: Self = Self {
        next: core::ptr::null_mut(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __call_single_node {
    llist: llist_node,
    __slate_anon_1: __SlateRecord_smp_types_h_60,
    src: u16,
    dst: u16,
}

impl __call_single_node {
    const ZERO: Self = Self {
        llist: llist_node::ZERO,
        __slate_anon_1: __SlateRecord_smp_types_h_60::ZERO,
        src: 0u16,
        dst: 0u16,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_work {
    node: __call_single_node,
    func: Option<unsafe extern "C" fn(*mut irq_work)>,
    irqwait: rcuwait,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

#[inline(always)]
fn ERR_PTR(error: i64) -> *mut () {
    error as *mut ()
}

#[inline(always)]
fn PTR_ERR(ptr: *const ()) -> i64 {
    ptr as i64
}

#[inline(always)]
fn IS_ERR_OR_NULL(ptr: *const ()) -> bool {
    unlikely!(ptr.is_null()) != 0 || IS_ERR_VALUE!(ptr as u64) != 0
}

#[inline(always)]
fn ERR_CAST(ptr: *const ()) -> *mut () {
    // cast away the const
    ptr as *mut ()
}

#[inline(always)]
fn native_save_fl() -> u64 {
    let mut flags: u64 = 0;
    // "=rm" is safe here, because "pop" adjusts the stack before
    // it evaluates its effective address -- this is part of the
    // documented behavior of the "pop" instruction.
    unsafe {
        core::arch::asm!(
            "# __raw_save_flags\n\tpushf ; pop {0:r}",
            lateout(reg) flags,
            options(nostack, att_syntax),
        );
    } // no input
    flags
}

#[inline(always)]
fn native_irq_disable() {
    unsafe {
        core::arch::asm!("cli", options(nostack, att_syntax));
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_siginfo_h_39 {
    _pid: i32,
    _uid: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_siginfo_h_45 {
    _tid: i32,
    _overrun: i32,
    _sigval: sigval,
    _sys_private: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_siginfo_h_53 {
    _pid: i32,
    _uid: u32,
    _sigval: sigval,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_siginfo_h_60 {
    _pid: i32,
    _uid: u32,
    _status: i32,
    _utime: i64,
    _stime: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_siginfo_h_69 {
    _addr: *mut (),
    __slate_anon_1: __SlateRecord_siginfo_h_74,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_siginfo_h_74 {
    _trapno: i32,
    _addr_lsb: i16,
    _addr_bnd: __SlateRecord_siginfo_h_83,
    _addr_pkey: __SlateRecord_siginfo_h_89,
    _perf: __SlateRecord_siginfo_h_94,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_siginfo_h_83 {
    _dummy_bnd: [u8; 8],
    _lower: *mut (),
    _upper: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_siginfo_h_89 {
    _dummy_pkey: [u8; 8],
    _pkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_siginfo_h_94 {
    _data: u64,
    _type: u32,
    _flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_siginfo_h_103 {
    _band: i64,
    _fd: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_siginfo_h_109 {
    _call_addr: *mut (),
    _syscall: i32,
    _arch: u32,
}

#[inline(always)]
fn native_irq_enable() {
    unsafe {
        core::arch::asm!("sti", options(nostack, att_syntax));
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_signal_types_h_13 {
    si_signo: i32,
    si_errno: i32,
    si_code: i32,
    _sifields: __sifields,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ucounts {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits95U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pgtable_64_types_h_21 {
    pte: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pgtable_64_types_h_22 {
    pmd: u64,
}

// was written to (raised by CPU)
// on 4KB pages
// On 2MB or 1GB pages
// Protection Keys, bit 1/4
// Saved Dirty bit (leaf)
// The hardware requires shadow stack to be Write=0,Dirty=1. However,
// there are valid cases where the kernel might create read-only PTEs that
// are dirty (e.g., fork(), mprotect(), userfaultfd, soft-dirty tracking). In
// this case, the _PAGE_SAVED_DIRTY bit is used instead of the HW-dirty bit,
// to avoid creating a wrong "shadow stack" PTEs. Such PTEs have
// (Write=0,SavedDirty=1,Dirty=0) set.
// 4th level page in 5-level paging case
// 3rd level page
// PMD_SHIFT determines the size of the area a middle-level
// page table can map
// entries per page directory level
// We borrow bit 3 to remember PG_anon_exclusive.
// Extracts the PFN from a (pte|pmd|pud|pgd)val_t of a 4KB page
// Extracts the flags from a (pte|pmd|pud|pgd)val_t
// This includes the protection key value.
#[repr(C)]
#[derive(Clone, Copy)]
struct pgprot {
    pgprot: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pgtable_types_h_295 {
    pgd: u64,
}

// No need to mask any bits for !PAE
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pgtable_types_h_368 {
    pud: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cpumask {
    bits: [u64; 1],
}

// cpumask_bits - get the bits in a cpumask
// @maskp: the struct cpumask *
//
// You should only assume nr_cpu_ids bits of this mask are valid.  This is
// a macro so it's const-correct.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_nodemask_types_h_17 {
    bits: [u64; 1],
}

fn INIT_LIST_HEAD(list: *mut list_head) {
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_18() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__2!((*list).next, list);
    }
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_19() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__2!((*list).prev, list);
    }
}

fn __list_add_valid(
    new: *mut list_head,
    prev: *mut list_head,
    next: *mut list_head,
) -> bool {
    true
}

fn __list_del_entry_valid(entry: *mut list_head) -> bool {
    true
}

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

#[inline(always)]
fn __list_add(new: *mut list_head, prev: *mut list_head, next: *mut list_head) {
    if !__list_add_valid(new, prev, next) {
        return;
    }
    unsafe {
        (*next).prev = new;
        (*new).next = next;
        (*new).prev = prev;
    }
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_20() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__2!((*prev).next, new);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[inline(always)]
fn list_add(new: *mut list_head, head: *mut list_head) {
    __list_add(new, head, unsafe { (*head).next });
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_rseq_types_h_38 {
    all: u64,
    __slate_anon_1: __SlateRecord_rseq_types_h_40,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_rseq_types_h_40 {
    __slate_anon_0: __SlateRecord_rseq_types_h_41,
    has_rseq: u8,
    __pad: u8,
    __slate_anon_3: __SlateRecord_rseq_types_h_52,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_rseq_types_h_41 {
    events: u32,
    __slate_anon_1: __SlateRecord_rseq_types_h_43,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_rseq_types_h_43 {
    sched_switch: u8,
    ids_changed: u8,
    user_irq: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_rseq_types_h_52 {
    error: u16,
    __slate_anon_1: __SlateRecord_rseq_types_h_54,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_rseq_types_h_54 {
    fatal: u8,
    slowpath: u8,
}

fn __list_del(prev: *mut list_head, next: *mut list_head) {
    unsafe {
        (*next).prev = prev;
    }
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_23() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__2!((*prev).next, next);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_rseq_types_h_74 {
    cpu_cid: u64,
    __slate_anon_1: __SlateRecord_rseq_types_h_76,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_rseq_types_h_76 {
    cpu_id: u32,
    mm_cid: u32,
}

fn __list_del_entry(entry: *mut list_head) {
    if !__list_del_entry_valid(entry) {
        return;
    }
    unsafe { __list_del((*entry).prev, (*entry).next) };
}

fn list_del(entry: *mut list_head) {
    __list_del_entry(entry);
    unsafe {
        (*entry).next = (((0x100i32 as *mut ()) as *const u8)
            .wrapping_offset(_AC__2!() as isize) as *mut ()) as *mut list_head;
        (*entry).prev = (((0x122i32 as *mut ()) as *const u8)
            .wrapping_offset(_AC__2!() as isize) as *mut ()) as *mut list_head;
    }
}

fn list_is_head(list: *const list_head, head: *const list_head) -> i32 {
    (list == head) as i32
}

// list_for_each	-	iterate over a list
// @pos:	the &struct list_head to use as a loop cursor.
// @head:	the head for your list.
// list_for_each_entry	-	iterate over list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
#[inline(always)]
fn arch_local_save_flags() -> u64 {
    native_save_fl()
}

#[inline(always)]
fn arch_local_irq_disable() {
    native_irq_disable();
}

#[inline(always)]
fn arch_local_irq_enable() {
    native_irq_enable();
}

#[inline(always)]
fn arch_local_irq_save() -> u64 {
    let flags: u64 = arch_local_save_flags();
    arch_local_irq_disable();
    flags
}

#[inline(always)]
fn arch_irqs_disabled_flags(flags: u64) -> i32 {
    (flags & X86_EFLAGS_IF!() == 0) as i32
}

#[inline(always)]
fn arch_local_irq_restore(flags: u64) {
    if arch_irqs_disabled_flags(flags) == 0 {
        arch_local_irq_enable();
    }
}

#[inline(always)]
fn get_current() -> *mut task_struct {
    if IS_ENABLED!() != 0 {
        let mut __v0: *mut task_struct;
        if true {
            unsafe { __compiletime_assert_59() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = core::ptr::null_mut::<task_struct>();
        return __v0;
    }
    let mut __v1: *mut task_struct;
    let mut pscr_ret__: *mut task_struct = core::ptr::null_mut();
    __verify_pcpu_ptr!();
    match (const { core::mem::size_of::<*mut task_struct>() }) as u64 {
        1 => {
            let mut __v2: *mut task_struct;
            let mut pfo_val__: u8 = 0;
            {
                let __t0: u32;
                unsafe {
                    core::arch::asm!(
                        "movb %gs:{1}(%rip), {0:l}",
                        lateout(reg) __t0,
                        sym current_task,
                        options(pure, nomem, nostack, att_syntax),
                    );
                }
                pfo_val__ = __t0 as u8;
            }
            __v2 = (pfo_val__ as u64) as *mut task_struct;
            pscr_ret__ = __v2;
        }
        2 => {
            let mut __v4: *mut task_struct;
            let mut pfo_val__: u16 = 0;
            unsafe {
                core::arch::asm!(
                    "movw %gs:{1}(%rip), {0:x}",
                    lateout(reg) pfo_val__,
                    sym current_task,
                    options(pure, nomem, nostack, att_syntax),
                );
            }
            __v4 = (pfo_val__ as u64) as *mut task_struct;
            pscr_ret__ = __v4;
        }
        4 => {
            let mut __v5: *mut task_struct;
            let mut pfo_val__: u32 = 0;
            unsafe {
                core::arch::asm!(
                    "movl %gs:{1}(%rip), {0:e}",
                    lateout(reg) pfo_val__,
                    sym current_task,
                    options(pure, nomem, nostack, att_syntax),
                );
            }
            __v5 = (pfo_val__ as u64) as *mut task_struct;
            pscr_ret__ = __v5;
        }
        8 => {
            let mut __v6: *mut task_struct;
            let mut pfo_val__: u64 = 0;
            unsafe {
                core::arch::asm!(
                    "movq %gs:{1}(%rip), {0:r}",
                    lateout(reg) pfo_val__,
                    sym current_task,
                    options(pure, nomem, nostack, att_syntax),
                );
            }
            __v6 = (pfo_val__ as u64) as *mut task_struct;
            pscr_ret__ = __v6;
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    __v1 = pscr_ret__;
    __v1
}

#[repr(C)]
#[derive(Clone, Copy)]
struct range {
    start: u64,
    end: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[inline(always)]
fn native_pause() {
    unsafe {
        core::arch::asm!("pause", options(nostack, att_syntax));
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct audit_context {}

#[repr(C)]
#[derive(Clone, Copy)]
struct bio_list {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_plug {}

#[repr(C)]
#[derive(Clone, Copy)]
struct bpf_net_context {}

#[repr(C)]
#[derive(Clone, Copy)]
struct capture_control {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cfs_rq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_struct {}

#[inline(always)]
fn cpu_relax() {
    native_pause();
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_task {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mempolicy {}

#[repr(C)]
#[derive(Clone, Copy)]
struct nameidata {}

#[repr(C)]
#[derive(Clone, Copy)]
struct nsproxy {}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event_context {}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_ctx_data {}

#[repr(C)]
#[derive(Clone, Copy)]
struct pipe_inode_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcu_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct reclaim_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct thread_struct {
    tls_array: [desc_struct; 3],
    sp: u64,
    es: u16,
    ds: u16,
    fsindex: u16,
    gsindex: u16,
    fsbase: u64,
    gsbase: u64,
    ptrace_bps: [*mut perf_event; 4],
    virtual_dr6: u64,
    ptrace_dr7: u64,
    cr2: u64,
    trap_nr: u64,
    error_code: u64,
    io_bitmap: *mut io_bitmap,
    iopl_emul: u64,
    __slate_bits_0: __slate_bits::__SlateBits114U0,
    pkru: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seq_file {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __kernel_timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct timespec64 {
    tv_sec: i64,
    tv_nsec: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

#[repr(C)]
#[derive(Clone, Copy)]
struct restart_block {
    arch_data: u64,
    r#fn: Option<unsafe extern "C" fn(*mut restart_block) -> i64>,
    __slate_anon_2: __SlateRecord_restart_block_h_29,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct thread_info {
    flags: u64,
    syscall_work: u64,
    status: u32,
    cpu: u32,
}

#[inline(always)]
fn preempt_count() -> i32 {
    let mut __v0: u64;
    let mut pfo_val__: u64 = 0;
    unsafe {
        core::arch::asm!(
            "movq %gs:{1}(%rip), {0:r}",
            lateout(reg) pfo_val__,
            sym __preempt_count,
            options(pure, readonly, nostack, att_syntax),
        );
    }
    __v0 = (pfo_val__ as u64) as u64;
    (__v0 & !PREEMPT_NEED_RESCHED!()) as i32
}

#[inline(always)]
fn __preempt_count_add(val: i32) {
    let pao_ID__: i32 = if (unsafe { __slate_intrinsic_a39e427d3b6c2df4(val) })
        && (val == 1 || val == -1i32) {
        val
    } else {
        0
    };
    if false {
        let mut pao_tmp__: u64 = 0;
        pao_tmp__ = val as u64;
        pao_tmp__;
    }
    if pao_ID__ == 1 {
        unsafe {
            core::arch::asm!(
                "incq %gs:{0}(%rip)",
                sym __preempt_count,
                options(nostack, att_syntax),
            );
        }
    } else {
        if pao_ID__ == -1 {
            unsafe {
                core::arch::asm!(
                    "decq %gs:{0}(%rip)",
                    sym __preempt_count,
                    options(nostack, att_syntax),
                );
            }
        } else {
            let pto_val__: u64 = val as u64;
            if false {
                let mut pto_tmp__: u64 = 0;
                pto_tmp__ = val as u64;
                pto_tmp__;
            }
            unsafe {
                core::arch::asm!(
                    "addq {1:r}, %gs:{0}(%rip)",
                    sym __preempt_count,
                    in(reg) pto_val__,
                    options(nostack, att_syntax),
                );
            }
        }
    }
}

#[inline(always)]
fn __preempt_count_dec_and_test() -> bool {
    let mut __v0: bool;
    let mut c: bool = false;
    {
        let __t0: u8;
        unsafe {
            core::arch::asm!(
                "decq %gs:{0}(%rip)\nsete {1}",
                sym __preempt_count,
                lateout(reg_byte) __t0,
                options(nostack, att_syntax),
            );
        }
        c = __t0 != 0;
    }
    __v0 = c;
    __v0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct optimistic_spin_queue {
    tail: __SlateRecord_types_h_188,
}

#[inline(always)]
fn __acquire_ctx_lock__2(var: &spinlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq_flags {}

#[inline(always)]
fn __acquire_shared_ctx_lock__2(var: &spinlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
}

#[inline(always)]
fn __release_ctx_lock__2(var: &spinlock) {}

#[inline(always)]
fn __release_shared_ctx_lock__2(var: &spinlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

#[inline(always)]
fn __acquire_ctx_lock__3(var: &rwlock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__3(var: &rwlock) {}

#[inline(always)]
fn __release_ctx_lock__3(var: &rwlock) {}

#[inline(always)]
fn __release_shared_ctx_lock__3(var: &rwlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct files_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_restriction {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct css_set {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwlock {
    raw_lock: qrwlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

#[inline(always)]
fn __acquire_ctx_lock__4(var: &mutex) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__4(var: &mutex) {}

#[inline(always)]
fn __release_ctx_lock__4(var: &mutex) {}

#[inline(always)]
fn __release_shared_ctx_lock__4(var: &mutex) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mutex {
    owner: __SlateRecord_types_h_195,
    wait_lock: raw_spinlock,
    osq: optimistic_spin_queue,
    first_waiter: *mut mutex_waiter,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache {}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_sched_data {
    robust_list: *mut robust_list_head,
    compat_robust_list: *mut compat_robust_list_head,
    pi_state_list: list_head,
    pi_state_cache: *mut futex_pi_state,
    exit_mutex: mutex,
    state: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_mm_phash {
    lock: mutex,
    hash: *mut futex_private_hash,
    hash_new: *mut futex_private_hash,
    batches: u64,
    rcu: callback_head,
    atomic: __SlateRecord_types_h_195,
    r#ref: *mut u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_unlock_cs_range {
    start_ip: u64,
    len: u32,
    pop_size32: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwsem_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_unlock_cs_ranges {
    cs_ranges: [futex_unlock_cs_range; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_mm_data {
    phash: futex_mm_phash,
    unlock: futex_unlock_cs_ranges,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sysv_sem {
    undo_list: *mut sem_undo_list,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sysv_shm {
    shm_clist: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct plist_node {
    prio: i32,
    prio_list: list_head,
    node_list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rb_node {
    __rb_parent_color: u64,
    rb_right: *mut rb_node,
    rb_left: *mut rb_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rb_node_linked {
    node: rb_node,
    prev: *mut rb_node_linked,
    next: *mut rb_node_linked,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rb_root {
    rb_node: *mut rb_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rb_root_cached {
    rb_root: rb_root,
    rb_leftmost: *mut rb_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct timerqueue_head {
    rb_root: rb_root_cached,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct timerqueue_linked_node {
    node: rb_node_linked,
    expires: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer {
    node: timerqueue_linked_node,
    base: *mut hrtimer_clock_base,
    is_queued: bool,
    is_rel: bool,
    is_soft: bool,
    is_hard: bool,
    is_lazy: bool,
    _softexpires: i64,
    function: Option<unsafe extern "C" fn(*mut hrtimer) -> u32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe_xol_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct timer_list {
    entry: hlist_node,
    expires: u64,
    function: Option<unsafe extern "C" fn(*mut timer_list)>,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_uprobes_h_31 {
    insn: [u8; 16],
    ixol: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_uprobes_h_38 {
    branch: __SlateRecord_uprobes_h_39,
    defparam: __SlateRecord_uprobes_h_44,
    push: __SlateRecord_uprobes_h_48,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uprobes_h_39 {
    offs: i32,
    ilen: u8,
    opc1: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uprobes_h_44 {
    fixups: u8,
    ilen: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uprobes_h_48 {
    reg_offset: u8,
    ilen: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp {
    mode: i32,
    filter_count: __SlateRecord_types_h_188,
    filter: *mut seccomp_filter,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct refcount_struct {
    refs: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rlimit {
    rlim_cur: u64,
    rlim_max: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_uprobes_h_136 {
    __slate_anon_0: __SlateRecord_uprobes_h_137,
    __slate_anon_1: __SlateRecord_uprobes_h_142,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uprobes_h_137 {
    autask: arch_uprobe_task,
    vaddr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uprobes_h_142 {
    dup_xol_work: callback_head,
    dup_xol_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_signal_h_23 {
    sig: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

#[repr(C)]
#[derive(Clone, Copy)]
union sigval {
    sival_int: i32,
    sival_ptr: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
union __sifields {
    _kill: __SlateRecord_siginfo_h_39,
    _timer: __SlateRecord_siginfo_h_45,
    _rt: __SlateRecord_siginfo_h_53,
    _sigchld: __SlateRecord_siginfo_h_60,
    _sigfault: __SlateRecord_siginfo_h_69,
    _sigpoll: __SlateRecord_siginfo_h_103,
    _sigsys: __SlateRecord_siginfo_h_109,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernel_siginfo {
    __slate_anon_0: __SlateRecord_signal_types_h_13,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ldt_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct vdso_image {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sigpending {
    list: list_head,
    signal: __SlateRecord_signal_h_23,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sigaction {
    sa_handler: Option<unsafe extern "C" fn(i32)>,
    sa_flags: u64,
    sa_restorer: Option<unsafe extern "C" fn()>,
    sa_mask: __SlateRecord_signal_h_23,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_89 {
    __slate_anon_0: __SlateRecord_mm_types_h_90,
    __slate_anon_1: __SlateRecord_mm_types_h_118,
    __slate_anon_2: __SlateRecord_mm_types_h_129,
    __slate_anon_3: __SlateRecord_mm_types_h_132,
    callback_head: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_90 {
    __slate_anon_0: __SlateRecord_mm_types_h_96,
    mapping: *mut address_space,
    __slate_anon_2: __SlateRecord_mm_types_h_105,
    private: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_96 {
    lru: list_head,
    buddy_list: list_head,
    pcp_list: list_head,
    pcp_llist: llist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_105 {
    __folio_index: u64,
    share: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_118 {
    pp_magic: u64,
    pp: *mut page_pool,
    _pp_mapping_pad: u64,
    dma_addr: u64,
    pp_ref_count: __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct page_pool {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_129 {
    compound_info: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_132 {
    _unused_pgmap_compound_info: *mut (),
    zone_device_data: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_155 {
    page_type: u32,
    _mapcount: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct k_sigaction {
    sa: sigaction,
}

// Always evaluate the 'subclass' argument to avoid that the compiler
// warns about set-but-not-used variables when building with
// CONFIG_DEBUG_LOCK_ALLOC=n and with W=1.
#[inline(always)]
fn spinlock_check(lock: *mut spinlock) -> *mut raw_spinlock {
    unsafe { core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock) }
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_406 {
    __slate_anon_0: __SlateRecord_mm_types_h_407,
    page: page,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_407 {
    flags: __SlateRecord_mm_types_h_39,
    __slate_anon_1: __SlateRecord_mm_types_h_410,
    mapping: *mut address_space,
    __slate_anon_3: __SlateRecord_mm_types_h_425,
    __slate_anon_4: __SlateRecord_mm_types_h_429,
    _mapcount: __SlateRecord_types_h_188,
    _refcount: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_410 {
    lru: list_head,
    __slate_anon_1: __SlateRecord_mm_types_h_414,
    pgmap: *mut dev_pagemap,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_414 {
    __filler: *mut (),
    mlock_count: u32,
}

#[inline(always)]
fn spin_lock(lock: *mut spinlock) {
    unsafe {
        raw_spin_lock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_425 {
    index: u64,
    share: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_429 {
    private: *mut (),
    swap: __SlateRecord_mm_types_h_286,
    migrate_info: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_451 {
    __slate_anon_0: __SlateRecord_mm_types_h_452,
    __page_1: page,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_452 {
    _flags_1: u64,
    _head_1: u64,
    __slate_anon_2: __SlateRecord_mm_types_h_455,
    _mapcount_1: __SlateRecord_types_h_188,
    _refcount_1: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_455 {
    __slate_anon_0: __SlateRecord_mm_types_h_456,
    _usable_1: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_456 {
    _large_mapcount: __SlateRecord_types_h_188,
    _nr_pages_mapped: __SlateRecord_types_h_188,
    _entire_mapcount: __SlateRecord_types_h_188,
    _pincount: __SlateRecord_types_h_188,
    _mm_id_mapcount: [i32; 2],
    __slate_anon_5: __SlateRecord_mm_types_h_465,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_465 {
    _mm_id: [u32; 2],
    _mm_ids: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_483 {
    __slate_anon_0: __SlateRecord_mm_types_h_484,
    __page_2: page,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_484 {
    _flags_2: u64,
    _head_2: u64,
    _deferred_list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_497 {
    __slate_anon_0: __SlateRecord_mm_types_h_498,
    __page_3: page,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_498 {
    _flags_3: u64,
    _head_3: u64,
    _hugetlb_subpool: *mut (),
    _hugetlb_cgroup: *mut (),
    _hugetlb_cgroup_rsvd: *mut (),
    _hugetlb_hwpoison: *mut (),
}

#[inline(always)]
fn spin_unlock(lock: *mut spinlock) {
    unsafe {
        raw_spin_unlock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct syscall_user_dispatch {
    selector: *mut u8,
    offset: u64,
    len: u64,
    on_dispatch: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct arch_tlbflush_unmap_batch {
    cpumask: cpumask,
    unmapped_pages: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct page_frag {
    page: *mut page,
    offset: u32,
    size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_830 {
    remap: __SlateRecord_mm_types_h_831,
    simple_ioremap: __SlateRecord_mm_types_h_837,
    map_kernel: __SlateRecord_mm_types_h_841,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_831 {
    start: u64,
    start_pfn: u64,
    size: u64,
    pgprot: pgprot,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_837 {
    start_phys_addr: u64,
    size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_841 {
    start: u64,
    pages: *mut *mut page,
    nr_pages: u64,
    pgoff: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tlbflush_unmap_batch {
    arch: arch_tlbflush_unmap_batch,
    flush_required: bool,
    writable: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_io_accounting {
    rchar: u64,
    wchar: u64,
    syscr: u64,
    syscw: u64,
    read_bytes: u64,
    write_bytes: u64,
    cancelled_write_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_cputimer_base {
    nextevt: u64,
    tqhead: timerqueue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_926 {
    __slate_anon_0: __SlateRecord_mm_types_h_927,
    vm_freeptr: __SlateRecord_mm_types_h_701,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_927 {
    vm_start: u64,
    vm_end: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_947 {
    vm_flags: u64,
    flags: __SlateRecord_mm_types_h_869,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct anon_vma {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_1062 {
    rb: rb_node,
    rb_subtree_last: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_cputimers {
    bases: [posix_cputimer_base; 3],
    timers_active: u32,
    expiry_active: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kioctx_table {}

#[repr(C)]
#[derive(Clone, Copy)]
struct iommu_mm_data {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_1176 {
    __slate_anon_0: __SlateRecord_mm_types_h_1181,
    mm_mt: maple_tree,
    mmap_base: u64,
    mmap_legacy_base: u64,
    mmap_compat_base: u64,
    mmap_compat_legacy_base: u64,
    task_size: u64,
    pgd: *mut __SlateRecord_pgtable_types_h_295,
    membarrier_state: __SlateRecord_types_h_188,
    mm_users: __SlateRecord_types_h_188,
    mm_cid: mm_mm_cid,
    sched_cache_grp: *mut sched_cache_group,
    pgtables_bytes: __SlateRecord_types_h_195,
    map_count: i32,
    page_table_lock: spinlock,
    mmap_lock: rw_semaphore,
    mmlist: list_head,
    vma_writer_wait: rcuwait,
    mm_lock_seq: seqcount,
    futex: futex_mm_data,
    hiwater_rss: u64,
    hiwater_vm: u64,
    total_vm: u64,
    locked_vm: u64,
    pinned_vm: __SlateRecord_types_h_195,
    data_vm: u64,
    exec_vm: u64,
    stack_vm: u64,
    __slate_anon_28: __SlateRecord_mm_types_h_1289,
    write_protect_seq: seqcount,
    arg_lock: spinlock,
    start_code: u64,
    end_code: u64,
    start_data: u64,
    end_data: u64,
    start_brk: u64,
    brk: u64,
    start_stack: u64,
    arg_start: u64,
    arg_end: u64,
    env_start: u64,
    env_end: u64,
    saved_auxv: [u64; 56],
    rss_stat: [percpu_counter; 4],
    binfmt: *mut linux_binfmt,
    context: __SlateRecord_mmu_h_25,
    flags: __SlateRecord_mm_types_h_1169,
    ioctx_lock: spinlock,
    ioctx_table: *mut kioctx_table,
    exe_file: *mut file,
    notifier_subscriptions: *mut mmu_notifier_subscriptions,
    tlb_flush_pending: __SlateRecord_types_h_188,
    tlb_flush_batched: __SlateRecord_types_h_188,
    uprobes_state: uprobes_state,
    hugetlb_usage: __SlateRecord_types_h_195,
    async_put_work: work_struct,
    iommu_mm: *mut iommu_mm_data,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_1181 {
    mm_count: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_types_h_1289 {
    def_flags: u64,
    def_vma_flags: __SlateRecord_mm_types_h_869,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct linux_binfmt {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mmu_notifier_subscriptions {}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_cputimers_work {
    work: callback_head,
    mutex: mutex,
    scheduled: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct work_struct {
    data: __SlateRecord_types_h_195,
    entry: list_head,
    func: Option<unsafe extern "C" fn(*mut work_struct)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq_event {
    __slate_anon_0: __SlateRecord_rseq_types_h_38,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq_ids {
    __slate_anon_0: __SlateRecord_rseq_types_h_74,
    node_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq_data {
    usrptr: *mut rseq,
    len: u32,
    sig: u32,
    event: rseq_event,
    ids: rseq_ids,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_mm_cid {
    active: u32,
    cid: u32,
    node: hlist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mnt_idmap {}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct mm_cid_pcpu {
    cid: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct mm_mm_cid {
    pcpu: *mut mm_cid_pcpu,
    mode: u32,
    max_cids: u32,
    irq_work: irq_work,
    work: work_struct,
    lock: raw_spinlock,
    mutex: mutex,
    user_list: hlist_head,
    nr_cpus_allowed: u32,
    users: u32,
    pcpu_thrs: u32,
    update_deferred: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

#[repr(C)]
#[derive(Clone, Copy)]
struct seqcount {
    sequence: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seqcount_spinlock {
    seqcount: seqcount,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_key_h_117 {
    __slate_anon_0: __SlateRecord_key_h_118,
    x: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_key_h_118 {
    desc_len: u16,
    desc: [u8; 6],
}

#[inline(always)]
fn __acquire_ctx_lock__5(var: &seqlock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__5(var: &seqlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_key_h_198 {
    graveyard_link: list_head,
    serial_node: rb_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_user {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_key_h_208 {
    expiry: i64,
    revoked_at: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_key_h_246 {
    index_key: keyring_index_key,
    __slate_anon_1: __SlateRecord_key_h_248,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_key_h_248 {
    hash: u64,
    len_desc: u64,
    r#type: *mut key_type,
    domain_tag: *mut key_tag,
    description: *mut u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_key_h_261 {
    payload: key_payload,
    __slate_anon_1: __SlateRecord_key_h_263,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_key_h_263 {
    name_link: list_head,
    keys: assoc_array,
}

#[inline(always)]
fn __release_ctx_lock__5(var: &seqlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
    rcu: callback_head,
}

#[inline(always)]
fn __release_shared_ctx_lock__5(var: &seqlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct seqlock {
    seqcount: seqcount_spinlock,
    lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uidgid_types_h_7 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uidgid_types_h_11 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct unwind_cache {
    unwind_completed: u64,
    nr_entries: u32,
    entries: [u64; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
union unwind_task_id {
    __slate_anon_0: __SlateRecord_unwind_deferred_types_h_28,
    id: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct unwind_task_info {
    unwind_mask: __SlateRecord_types_h_195,
    cache: *mut unwind_cache,
    work: callback_head,
    id: unwind_task_id,
}

// get_task_state():
// set_current_state() includes a barrier so that the write of current->__state
// is correctly serialised wrt the caller's subsequent test of whether to
// actually sleep:
//
//   for (;;) {
// 	set_current_state(TASK_UNINTERRUPTIBLE);
// 	if (CONDITION)
// 	   break;
//
// 	schedule();
//   }
//   __set_current_state(TASK_RUNNING);
//
// If the caller does not need such serialisation (because, for instance, the
// CONDITION test and condition change and wakeup are under the same lock) then
// use __set_current_state().
//
// The above is typically ordered against the wakeup, which does:
//
//   CONDITION = 1;
//   wake_up_state(p, TASK_UNINTERRUPTIBLE);
//
// where wake_up_state()/try_to_wake_up() executes a full memory barrier before
// accessing p->__state.
//
// Wakeup will do: if (@state & p->__state) p->__state = TASK_RUNNING, that is,
// once it observes the TASK_UNINTERRUPTIBLE store the waking CPU can issue a
// TASK_RUNNING store which can collide with __set_current_state(TASK_RUNNING).
//
// However, with slightly different timing the wakeup TASK_RUNNING store can
// also collide with the TASK_UNINTERRUPTIBLE store. Losing that store is not
// a problem either because that will result in one extra go around the loop
// and our @cond test will save the day.
//
// Also see the comments of try_to_wake_up().
// set_special_state() should be used for those states when the blocking task
// can not use the regular condition based wait-loop. In that case we must
// serialize against wakeups such that any possible in-flight TASK_RUNNING
// stores will not collide with our state change.
// may shadow
#[repr(C)]
#[derive(Clone, Copy)]
struct prev_cputime {
    utime: u64,
    stime: u64,
    lock: raw_spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_info {
    pcount: u64,
    run_delay: u64,
    max_run_delay: u64,
    min_run_delay: u64,
    last_arrival: u64,
    last_queued: u64,
    max_run_delay_ts: timespec64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pidfs_attr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct load_weight {
    weight: u64,
    inv_weight: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct sched_avg {
    last_update_time: u64,
    load_sum: u64,
    runnable_sum: u64,
    util_sum: u32,
    period_contrib: u32,
    load_avg: u64,
    runnable_avg: u64,
    util_avg: u64,
    util_est: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct sched_statistics {
    wait_start: u64,
    wait_max: u64,
    wait_count: u64,
    wait_sum: u64,
    iowait_count: u64,
    iowait_sum: u64,
    sleep_start: u64,
    sleep_max: u64,
    sum_sleep_runtime: i64,
    block_start: u64,
    block_max: u64,
    sum_block_runtime: i64,
    exec_max: i64,
    slice_max: u64,
    nr_failed_migrations_affine: u64,
    nr_failed_migrations_running: u64,
    nr_failed_migrations_hot: u64,
    nr_forced_migrations: u64,
    nr_wakeups: u64,
    nr_wakeups_sync: u64,
    nr_wakeups_migrate: u64,
    nr_wakeups_local: u64,
    nr_wakeups_remote: u64,
    nr_wakeups_affine: u64,
    nr_wakeups_affine_attempts: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_entity {
    load: load_weight,
    h_load: load_weight,
    run_node: rb_node,
    deadline: u64,
    min_vruntime: u64,
    min_slice: u64,
    max_slice: u64,
    group_node: list_head,
    on_rq: u8,
    sched_delayed: u8,
    rel_deadline: u8,
    custom_slice: u8,
    exec_start: u64,
    sum_exec_runtime: u64,
    prev_sum_exec_runtime: u64,
    vruntime: u64,
    vlag: i64,
    vprot: u64,
    slice: u64,
    nr_migrations: u64,
    depth: i32,
    parent: *mut sched_entity,
    cfs_rq: *mut cfs_rq,
    my_q: *mut cfs_rq,
    runnable_weight: u64,
    avg: sched_avg,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_rt_entity {
    run_list: list_head,
    timeout: u64,
    watchdog_stamp: u64,
    time_slice: u32,
    on_rq: u16,
    on_list: u16,
    back: *mut sched_rt_entity,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_dl_entity {
    rb_node: rb_node,
    dl_runtime: u64,
    dl_deadline: u64,
    dl_period: u64,
    dl_bw: u64,
    dl_density: u64,
    runtime: i64,
    deadline: u64,
    flags: u32,
    __slate_bits_0: __slate_bits::__SlateBits262U0,
    dl_timer: hrtimer,
    inactive_timer: hrtimer,
    rq: *mut rq,
    server_pick_task: Option<unsafe extern "C" fn(*mut sched_dl_entity, *mut rq_flags) -> *mut task_struct>,
    pi_se: *mut sched_dl_entity,
}

#[repr(C)]
#[derive(Clone, Copy)]
union rcu_special {
    b: __SlateRecord_sched_h_791,
    s: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct taskstats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

// Number of contexts where an event can trigger:
//      task, softirq, hardirq, nmi.
#[repr(C)]
#[derive(Clone, Copy)]
struct wake_q_node {
    next: *mut wake_q_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmap_ctrl {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_ipi_mask {
    __slate_anon_0: __SlateRecord_sched_h_826,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_struct {
    thread_info: thread_info,
    __state: u32,
    saved_state: u32,
    stack: *mut (),
    usage: refcount_struct,
    flags: u32,
    ptrace: u32,
    on_cpu: u8,
    on_rq: u8,
    is_blocked: u8,
    __pad: u8,
    wake_entry: __call_single_node,
    wakee_flips: u32,
    wakee_flip_decay_ts: u64,
    last_wakee: *mut task_struct,
    recent_used_cpu: i32,
    wake_cpu: i32,
    prio: i32,
    static_prio: i32,
    normal_prio: i32,
    rt_priority: u32,
    se: sched_entity,
    rt: sched_rt_entity,
    dl: sched_dl_entity,
    dl_server: *mut sched_dl_entity,
    sched_class: *const sched_class,
    sched_task_group: *mut task_group,
    stats: sched_statistics,
    btrace_seq: u32,
    policy: u32,
    max_allowed_capacity: u64,
    nr_cpus_allowed: i32,
    cpus_ptr: *const cpumask,
    user_cpus_ptr: *mut cpumask,
    cpus_mask: cpumask,
    migration_pending: *mut (),
    migration_disabled: u16,
    migration_flags: u16,
    rcu_read_lock_nesting: i32,
    rcu_read_unlock_special: rcu_special,
    rcu_node_entry: list_head,
    rcu_blocked_node: *mut rcu_node,
    rcu_tasks_nvcsw: u64,
    rcu_tasks_holdout: u8,
    rcu_tasks_idx: u8,
    rcu_tasks_idle_cpu: i32,
    rcu_tasks_holdout_list: list_head,
    rcu_tasks_exit_cpu: i32,
    rcu_tasks_exit_list: list_head,
    trc_reader_nesting: i32,
    trc_reader_scp: *mut srcu_ctr,
    sched_info: sched_info,
    tasks: list_head,
    pushable_tasks: plist_node,
    pushable_dl_tasks: rb_node,
    mm: *mut mm_struct,
    active_mm: *mut mm_struct,
    exec_state: *mut task_exec_state,
    exit_state: i32,
    exit_code: i32,
    exit_signal: i32,
    pdeath_signal: i32,
    jobctl: u64,
    personality: u32,
    __slate_bits_0: __slate_bits::__SlateBits64U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits64U1,
    atomic_flags: u64,
    restart_block: restart_block,
    pid: i32,
    tgid: i32,
    stack_canary: u64,
    real_parent: *mut task_struct,
    parent: *mut task_struct,
    children: list_head,
    sibling: list_head,
    group_leader: *mut task_struct,
    ptraced: list_head,
    ptrace_entry: list_head,
    thread_pid: *mut pid,
    pid_links: [hlist_node; 4],
    thread_node: list_head,
    vfork_done: *mut completion,
    set_child_tid: *mut i32,
    clear_child_tid: *mut i32,
    worker_private: *mut (),
    utime: u64,
    stime: u64,
    gtime: u64,
    prev_cputime: prev_cputime,
    nvcsw: u64,
    nivcsw: u64,
    start_time: u64,
    start_boottime: u64,
    min_flt: u64,
    maj_flt: u64,
    posix_cputimers: posix_cputimers,
    posix_cputimers_work: posix_cputimers_work,
    ptracer_cred: *const cred,
    real_cred: *const cred,
    cred: *const cred,
    cached_requested_key: *mut key,
    comm: [u8; 16],
    nameidata: *mut nameidata,
    sysvsem: sysv_sem,
    sysvshm: sysv_shm,
    real_fs: *mut fs_struct,
    fs: *mut fs_struct,
    files: *mut files_struct,
    io_uring: *mut io_uring_task,
    io_uring_restrict: *mut io_restriction,
    nsproxy: *mut nsproxy,
    signal: *mut signal_struct,
    sighand: *mut sighand_struct,
    blocked: __SlateRecord_signal_h_23,
    real_blocked: __SlateRecord_signal_h_23,
    saved_sigmask: __SlateRecord_signal_h_23,
    pending: sigpending,
    sas_ss_sp: u64,
    sas_ss_size: u64,
    sas_ss_flags: u32,
    task_works: *mut callback_head,
    audit_context: *mut audit_context,
    loginuid: __SlateRecord_uidgid_types_h_7,
    sessionid: u32,
    seccomp: seccomp,
    syscall_dispatch: syscall_user_dispatch,
    parent_exec_id: u64,
    self_exec_id: u64,
    alloc_lock: spinlock,
    pi_lock: raw_spinlock,
    wake_q: wake_q_node,
    pi_waiters: rb_root_cached,
    pi_top_task: *mut task_struct,
    pi_blocked_on: *mut rt_mutex_waiter,
    blocked_on: *mut mutex,
    blocked_lock: raw_spinlock,
    blocked_donor: *mut task_struct,
    journal_info: *mut (),
    bio_list: *mut bio_list,
    plug: *mut blk_plug,
    reclaim_state: *mut reclaim_state,
    io_context: *mut io_context,
    capture_control: *mut capture_control,
    ptrace_message: u64,
    last_siginfo: *mut kernel_siginfo,
    ioac: task_io_accounting,
    acct_rss_mem1: u64,
    acct_vm_mem1: u64,
    acct_timexpd: u64,
    mems_allowed: __SlateRecord_nodemask_types_h_17,
    mems_allowed_seq: seqcount_spinlock,
    cpuset_mem_spread_rotor: i32,
    cgroups: *mut css_set,
    cg_list: list_head,
    futex: futex_sched_data,
    perf_recursion: [u8; 4],
    perf_event_ctxp: *mut perf_event_context,
    perf_event_mutex: mutex,
    perf_event_list: list_head,
    perf_ctx_data: *mut perf_ctx_data,
    ipi_mask: task_ipi_mask,
    mempolicy: *mut mempolicy,
    il_prev: i16,
    il_weight: u8,
    pref_node_fork: i16,
    cache_work: callback_head,
    sched_cache_grp: *mut sched_cache_group,
    preferred_llc: i32,
    pref_llc_queued: i32,
    rseq: rseq_data,
    mm_cid: sched_mm_cid,
    tlb_ubc: tlbflush_unmap_batch,
    splice_pipe: *mut pipe_inode_info,
    task_frag: page_frag,
    delays: *mut task_delay_info,
    nr_dirtied: i32,
    nr_dirtied_pause: i32,
    dirty_paused_when: u64,
    timer_slack_ns: u64,
    default_timer_slack_ns: u64,
    trace_recursion: u64,
    throttle_disk: *mut gendisk,
    utask: *mut uprobe_task,
    kmap_ctrl: kmap_ctrl,
    rcu: callback_head,
    rcu_users: refcount_struct,
    pagefault_disabled: i32,
    oom_reaper_list: *mut task_struct,
    oom_reaper_timer: timer_list,
    stack_vm_area: *mut vm_struct,
    stack_refcount: refcount_struct,
    security: *mut (),
    bpf_net_context: *mut bpf_net_context,
    mce_vaddr: *mut (),
    mce_kflags: u64,
    mce_addr: u64,
    __slate_bits_2: __slate_bits::__SlateBits64U2,
    mce_kill_me: callback_head,
    mce_count: i32,
    kretprobe_instances: llist_head,
    rethooks: llist_head,
    l1d_flush_kill: callback_head,
    unwind_info: unwind_task_info,
    thread: thread_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct iov_iter {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_vmalloc_h_53 {
    next: *mut vm_struct,
    llnode: llist_node,
}

// I am an IDLE thread
// Allocating memory to free memory. See memalloc_noreclaim_save()
// Kernel thread cloned from userspace thread
// All allocations inherit GFP_NOFS. See memalloc_nfs_save()
// All allocations inherit GFP_NOIO. See memalloc_noio_save()
// I am a kernel thread
// Userland is not allowed to meddle with cpus_mask
// Allocations constrained to zones which allow long term pinning.
// See memalloc_pin_save()
// Per-process atomic flags.
// May not gain new privileges.
// Spread page cache over cpuset
// Speculative Store Bypass disabled
// Speculative Store Bypass force disabled
// Indirect branch speculation restricted
// Indirect branch speculation permanently restricted
// Speculative Store Bypass clear on execve()
#[inline(always)]
fn _cond_resched() -> i32 {
    let mut __v0: Option<unsafe extern "C" fn() -> i32>;
    __v0 = unsafe {
        core::mem::transmute::<*const (), Option<unsafe extern "C" fn() -> i32>>(
            __SCT__cond_resched as *const (),
        )
    };
    unsafe { __v0.unwrap()() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__cond_resched_88: *mut () = core::ptr::addr_of_mut!(__SCK__cond_resched)
    as *mut ();

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_cache_time {
    runtime: u64,
    epoch: u64,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct sched_cache_group {
    pcpu_sched: *mut sched_cache_time,
    lock: raw_spinlock,
    epoch: u64,
    nr_running_avg: u64,
    next_scan: u64,
    footprint: u64,
    cpu: i32,
    refcnt: refcount_struct,
    rcu: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_memremap_h_143 {
    range: range,
    __slate_anon_1: __SlateRecord_memremap_h_145,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_memremap_h_145 {
    __empty_ranges: __SlateRecord_memremap_h_145_2,
    ranges: [range; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_memremap_h_145_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_h_754 {
    vma: *mut vm_area_struct,
    gfp_mask: u32,
    pgoff: u64,
    address: u64,
    real_address: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mm_h_768 {
    orig_pte: __SlateRecord_pgtable_64_types_h_21,
    orig_pmd: __SlateRecord_pgtable_64_types_h_22,
}

#[inline(always)]
fn __acquire_ctx_lock__6(var: &__ctx_lock_RCU) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__6(var: *const __ctx_lock_RCU) {}

#[inline(always)]
fn __release_ctx_lock__6(var: &__ctx_lock_RCU) {}

#[inline(always)]
fn __release_shared_ctx_lock__6(var: *const __ctx_lock_RCU) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __ctx_lock_RCU {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcu_gp_seq {
    norm: u64,
    exp: u64,
}

fn rcu_read_lock_held() -> i32 {
    1
}

fn rcu_read_lock_any_held() -> i32 {
    let __v0: bool = if preempt_count() == 0 {
        let mut __v1: i32;
        let mut _flags: u64 = 0;
        raw_local_save_flags!(_flags);
        let mut __v3: i32;
        typecheck!(u64);
        __v3 = arch_irqs_disabled_flags(_flags);
        __v1 = __v3;
        __v1 == 0
    } else {
        false
    };
    !__v0 as i32
}

// Dependency order vs. p above.
// Dependency order vs. p above.
// rcu_assign_pointer() - assign to RCU-protected pointer
// @p: pointer to assign to
// @v: value to assign (publish)
//
// Assigns the specified value to the specified RCU-protected
// pointer, ensuring that any concurrent RCU readers will see
// any prior initialization.
//
// Inserts memory barriers on architectures that require them
// (which is most of them), and also prevents the compiler from
// reordering the code that initializes the structure after the pointer
// assignment.  More importantly, this call documents which pointers
// will be dereferenced by RCU read-side code.
//
// In some special cases, you may use RCU_INIT_POINTER() instead
// of rcu_assign_pointer().  RCU_INIT_POINTER() is a bit faster due
// to the fact that it does not constrain either the CPU or the compiler.
// That said, using RCU_INIT_POINTER() when you should have used
// rcu_assign_pointer() is a very bad thing that results in
// impossible-to-diagnose memory corruption.  So please be careful.
// See the RCU_INIT_POINTER() comment header for details.
//
// Note that rcu_assign_pointer() evaluates each of its arguments only
// once, appearances notwithstanding.  One of the "extra" evaluations
// is in typeof() and the other visible only to sparse (__CHECKER__),
// neither of which actually execute the argument.  As with most cpp
// macros, this execute-arguments-only-once property is important, so
// please be careful when making changes to rcu_assign_pointer() and the
// other macros that it invokes.
// rcu_replace_pointer() - replace an RCU pointer, returning its old value
// @rcu_ptr: RCU pointer, whose old value is returned
// @ptr: regular pointer
// @c: the lockdep conditions under which the dereference will take place
//
// Perform a replacement, where @rcu_ptr is an RCU-annotated
// pointer and @c is the lockdep argument that is passed to the
// rcu_dereference_protected() call used to read that pointer.  The old
// value of @rcu_ptr is returned, and @rcu_ptr is set to @ptr.
// rcu_access_pointer() - fetch RCU pointer with no dereferencing
// @p: The pointer to read
//
// Return the value of the specified RCU-protected pointer, but omit the
// lockdep checks for being in an RCU read-side critical section.  This is
// useful when the value of this pointer is accessed, but the pointer is
// not dereferenced, for example, when testing an RCU-protected pointer
// against NULL.  Within an RCU read-side critical section, there is little
// reason to use rcu_access_pointer().  Although rcu_access_pointer() may
// also be used in cases where update-side locks prevent the value of the
// pointer from changing, you should instead use rcu_dereference_protected()
// for this use case.  It is also permissible to use rcu_access_pointer()
// within lockless updaters to obtain the old value for an atomic operation,
// for example, for cmpxchg().
//
// It is usually best to test the rcu_access_pointer() return value
// directly in order to avoid accidental dereferences being introduced
// by later inattentive changes.  In other words, assigning the
// rcu_access_pointer() return value to a local variable results in an
// accident waiting to happen.
//
// It is also permissible to use rcu_access_pointer() when read-side
// access to the pointer was removed at least one grace period ago, as is
// the case in the context of the RCU callback that is freeing up the data,
// or after a synchronize_rcu() returns.  This can be useful when tearing
// down multi-linked structures after a grace period has elapsed.  However,
// rcu_dereference_protected() is normally preferred for this use case.
// rcu_dereference_check() - rcu_dereference with debug checking
// @p: The pointer to read, prior to dereferencing
// @c: The conditions under which the dereference will take place
//
// Do an rcu_dereference(), but check that the conditions under which the
// dereference will take place are correct.  Typically the conditions
// indicate the various locking conditions that should be held at that
// point.  The check should return true if the conditions are satisfied.
// An implicit check for being in an RCU read-side critical section
// (rcu_read_lock()) is included.
//
// For example:
//
// 	bar = rcu_dereference_check(foo->bar, lockdep_is_held(&foo->lock));
//
// could be used to indicate to lockdep that foo->bar may only be dereferenced
// if either rcu_read_lock() is held, or that the lock required to replace
// the bar struct at foo->bar is held.
//
// Note that the list of conditions may also include indications of when a lock
// need not be held, for example during initialisation or destruction of the
// target struct:
//
// 	bar = rcu_dereference_check(foo->bar, lockdep_is_held(&foo->lock) ||
// 					      atomic_read(&foo->usage) == 0);
//
// Inserts memory barriers on architectures that require them
// (currently only the Alpha), prevents the compiler from refetching
// (and from merging fetches), and, more importantly, documents exactly
// which pointers are protected by RCU and checks that the pointer is
// annotated as __rcu.
// rcu_dereference_all_check() - rcu_dereference_all with debug checking
// @p: The pointer to read, prior to dereferencing
// @c: The conditions under which the dereference will take place
//
// This is similar to rcu_dereference_check(), but allows protection
// by all forms of vanilla RCU readers, including preemption disabled,
// bh-disabled, and interrupt-disabled regions of code.  Note that "vanilla
// RCU" excludes SRCU and the various Tasks RCU flavors.  Please note
// that this macro should not be backported to any Linux-kernel version
// preceding v5.0 due to changes in synchronize_rcu() semantics prior
// to that version.
// rcu_dereference_protected() - fetch RCU pointer when updates prevented
// @p: The pointer to read, prior to dereferencing
// @c: The conditions under which the dereference will take place
//
// Return the value of the specified RCU-protected pointer, but omit
// the READ_ONCE().  This is useful in cases where update-side locks
// prevent the value of the pointer from changing.  Please note that this
// primitive does *not* prevent the compiler from repeating this reference
// or combining it with other references, so it should not be used without
// protection of appropriate locks.
//
// This function is only for update-side use.  Using this function
// when protected only by rcu_read_lock() will result in infrequent
// but very ugly failures.
// rcu_dereference() - fetch RCU-protected pointer for dereferencing
// @p: The pointer to read, prior to dereferencing
//
// This is a simple wrapper around rcu_dereference_check().
// rcu_dereference_all() - fetch RCU-all-protected pointer for dereferencing
// @p: The pointer to read, prior to dereferencing
//
// Makes rcu_dereference_check() do the dirty work.
#[inline(always)]
fn rcu_read_lock() {
    unsafe { __rcu_read_lock() };
    unsafe {
        __acquire_shared__2!(RCU);
    }
    rcu_lock_acquire!();
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
}

fn rcu_read_unlock() {
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
    rcu_lock_release!(); // Keep acq info for rls diags.
    unsafe {
        __release_shared__2!(RCU);
    }
    unsafe { __rcu_read_unlock() };
}

// RCU_INIT_POINTER() - initialize an RCU protected pointer
// @p: The pointer to be initialized.
// @v: The value to initialized the pointer to.
//
// Initialize an RCU-protected pointer in special cases where readers
// do not need ordering constraints on the CPU or the compiler.  These
// special cases are:
//
// 1.	This use of RCU_INIT_POINTER() is NULLing out the pointer *or*
// 2.	The caller has taken whatever steps are required to prevent
// 	RCU readers from concurrently accessing this pointer *or*
// 3.	The referenced data structure has already been exposed to
// 	readers either at compile time or via rcu_assign_pointer() *and*
//
// 	a.	You have not made *any* reader-visible changes to
// 		this structure since then *or*
// 	b.	It is OK for readers accessing this structure from its
// 		new location to see the old state of the structure.  (For
// 		example, the changes were to statistical counters or to
// 		other state where exact synchronization is not required.)
//
// Failure to follow these rules governing use of RCU_INIT_POINTER() will
// result in impossible-to-diagnose memory corruption.  As in the structures
// will look OK in crash dumps, but any concurrent RCU readers might
// see pre-initialized values of the referenced data structure.  So
// please be very careful how you use RCU_INIT_POINTER()!!!
//
// If you are creating an RCU-protected linked structure that is accessed
// by a single external-to-structure RCU-protected pointer, then you may
// use RCU_INIT_POINTER() to initialize the internal RCU-protected
// pointers, but you must use rcu_assign_pointer() to initialize the
// external-to-structure pointer *after* you have completely initialized
// the reader-accessible portions of the linked structure.
//
// Note that unlike rcu_assign_pointer(), RCU_INIT_POINTER() provides no
// ordering guarantees for either the CPU or the compiler.
fn rcu_head_init(rhp: *mut callback_head) {
    unsafe {
        (*rhp).func = core::mem::transmute::<usize, Option<unsafe extern "C" fn(*mut callback_head)>>(
            !0i64 as usize,
        );
    }
}

fn rcu_head_after_call_rcu(
    rhp: *mut callback_head,
    f: Option<unsafe extern "C" fn(*mut callback_head)>,
) -> bool {
    let mut __v0: Option<unsafe extern "C" fn(*mut callback_head)>;
    if !(__native_word__23!()
        || ((const {
            core::mem::size_of::<Option<unsafe extern "C" fn(*mut callback_head)>>()
        }) as u64) == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_107() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*rhp).func)
                as *const Option<unsafe extern "C" fn(*mut callback_head)>,
        )
    };
    let func: Option<unsafe extern "C" fn(*mut callback_head)> = __v0;
    if func == f {
        return true;
    }
    let __ret_warn_on: i32 = (func
        != unsafe {
            core::mem::transmute::<usize, Option<unsafe extern "C" fn(*mut callback_head)>>(
                !0i64 as usize,
            )
        }) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "108: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 108b - ., 3; .popsection\n# {0}",
                const 108i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_rcu_head_after_call_rcu_1,
                sym __slate_asm_string_rcu_head_after_call_rcu_2,
                const 1208i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "109: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 109b - ., 4; .popsection\n# {0}",
                const 109i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    false
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kref {
    refcount: refcount_struct,
}

// 256 bytes including ->parent
// 256 bytes
// 240 bytes
#[repr(C)]
#[derive(Clone, Copy)]
struct maple_tree {
    __slate_anon_0: __SlateRecord_maple_tree_h_261,
    ma_flags: u32,
    ma_root: *mut (),
}

#[inline(always)]
fn __acquire_ctx_lock__7(var: &rw_semaphore) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__7(var: &rw_semaphore) {}

#[inline(always)]
fn __release_ctx_lock__7(var: &rw_semaphore) {}

#[inline(always)]
fn __release_shared_ctx_lock__7(var: &rw_semaphore) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rw_semaphore {
    count: __SlateRecord_types_h_195,
    owner: __SlateRecord_types_h_195,
    osq: optimistic_spin_queue,
    wait_lock: raw_spinlock,
    first_waiter: *mut rwsem_waiter,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct swait_queue_head {
    lock: raw_spinlock,
    task_list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct completion {
    done: u32,
    wait: swait_queue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct codetag {
    flags: u32,
    lineno: u32,
    modname: *const u8,
    function: *const u8,
    filename: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct alloc_tag_counters {
    bytes: u64,
    calls: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

#[repr(C)]
#[derive(Clone, Copy)]
struct alloc_tag {
    ct: codetag,
    counters: *mut alloc_tag_counters,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct export_operations {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fsnotify_sb_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kstatfs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mount {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mtd_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct super_dev {}

#[repr(C)]
#[derive(Clone, Copy)]
struct writeback_control {}

#[repr(C)]
#[derive(Clone, Copy)]
struct xattr_handler {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fserror_event {}

fn mem_alloc_profiling_enabled() -> bool {
    false
}

#[repr(C)]
#[derive(Clone, Copy)]
struct old_timespec32 {
    tv_sec: i32,
    tv_nsec: i32,
}

// Add a ktime_t variable and a scalar nanosecond value.
// res = kt + nsval:
// Subtract a scalar nanosecod from a ktime_t variable
// res = kt - nsval:
// Map the ktime_t to timespec conversion to ns_to_timespec function
fn ktime_to_ns(kt: i64) -> i64 {
    kt
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_lockref_h_26 {
    lock_count: u64,
    __slate_anon_1: __SlateRecord_lockref_h_30,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_lockref_h_30 {
    lock: spinlock,
    count: i32,
}

fn __mutex_init(lock: *mut mutex, name: *const u8, key: *mut lock_class_key) {
    unsafe { mutex_init_generic(lock) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct delayed_work {
    work: work_struct,
    timer: timer_list,
    wq: *mut workqueue_struct,
    cpu: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_dcache_h_50 {
    __slate_anon_0: __SlateRecord_dcache_h_51,
    hash_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_dcache_h_51 {
    hash: u32,
    len: u32,
}

fn __init_work(work: *mut work_struct, onstack: i32) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct completion_list {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_dcache_h_99 {
    __d_name: qstr,
    d_name: qstr,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_dcache_h_126 {
    d_alias: hlist_node,
    d_in_lookup_hash: hlist_bl_node,
    d_rcu: callback_head,
    waiters: *mut completion_list,
}

fn queue_work(wq: *mut workqueue_struct, work: *mut work_struct) -> bool {
    unsafe { queue_work_on(WORK_CPU_UNBOUND as i32, wq, work) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

fn schedule_work(work: *mut work_struct) -> bool {
    queue_work(unsafe { system_percpu_wq }, work)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcu_segcblist {
    head: *mut callback_head,
    tails: [*mut *mut callback_head; 4],
    gp_seq: [rcu_gp_seq; 4],
    len: i64,
    seglen: [i64; 4],
    flags: u8,
}

#[inline(always)]
fn __acquire_ctx_lock__8(var: &srcu_struct) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

#[inline(always)]
fn __acquire_shared_ctx_lock__8(var: &srcu_struct) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct poll_table_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_info_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fsnotify_mark_connector {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_parameter_spec {}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_kattr {}

#[inline(always)]
fn __release_ctx_lock__8(var: &srcu_struct) {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_fs_h_272 {
    ia_uid: __SlateRecord_uidgid_types_h_7,
    ia_vfsuid: __SlateRecord_mnt_idmapping_h_15,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_fs_h_276 {
    ia_gid: __SlateRecord_uidgid_types_h_11,
    ia_vfsgid: __SlateRecord_mnt_idmapping_h_19,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct readahead_control {}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_page_queue {}

#[inline(always)]
fn __release_shared_ctx_lock__8(var: &srcu_struct) {}

// Values for SRCU Tree srcu_data ->srcu_reader_flavor, but also used by rcutorture.
// srcu_read_lock().
// srcu_read_lock_nmisafe().
// 					0x4		// SRCU-lite is no longer with us.
// srcu_read_lock_fast(), also NMI-safe.
// srcu_read_lock_fast_updown().
#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

#[repr(C)]
#[derive(Clone, Copy)]
struct srcu_ctr {
    srcu_locks: __SlateRecord_types_h_195,
    srcu_unlocks: __SlateRecord_types_h_195,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct srcu_data {
    srcu_ctrs: [srcu_ctr; 2],
    srcu_reader_flavor: i32,
    __slate_pad_2: [u8; 28],
    lock: raw_spinlock,
    srcu_cblist: rcu_segcblist,
    srcu_gp_seq_needed: u64,
    srcu_gp_seq_needed_exp: u64,
    srcu_cblist_invoking: bool,
    delay_work: timer_list,
    work: work_struct,
    srcu_barrier_head: callback_head,
    srcu_ec_head: callback_head,
    srcu_ec_state: i32,
    mynode: *mut srcu_node,
    grpmask: u64,
    cpu: i32,
    ssp: *mut srcu_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_fs_h_790 {
    i_nlink: u32,
    __i_nlink: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_fs_h_834 {
    i_dentry: hlist_head,
    i_rcu: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_fs_h_846 {
    i_fop: *const file_operations,
    free_inode: Option<unsafe extern "C" fn(*mut inode)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_lock_context {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_fs_h_852 {
    i_devices: list_head,
    i_linklen: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_fs_h_856 {
    i_pipe: *mut pipe_inode_info,
    i_cdev: *mut cdev,
    i_link: *mut u8,
    i_dir_seq: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdev {}

#[repr(C)]
#[derive(Clone, Copy)]
struct srcu_node {
    lock: raw_spinlock,
    srcu_have_cbs: [u64; 4],
    srcu_data_have_cbs: [u64; 4],
    srcu_gp_seq_needed_exp: u64,
    srcu_parent: *mut srcu_node,
    grplo: i32,
    grphi: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct srcu_usage {
    node: *mut srcu_node,
    level: [*mut srcu_node; 3],
    srcu_size_state: i32,
    srcu_cb_mutex: mutex,
    lock: raw_spinlock,
    srcu_gp_mutex: mutex,
    srcu_gp_seq: u64,
    srcu_gp_seq_needed: u64,
    srcu_gp_seq_needed_exp: u64,
    srcu_gp_start: u64,
    srcu_last_gp_end: u64,
    srcu_size_jiffies: u64,
    srcu_n_lock_retries: u64,
    srcu_n_exp_nodelay: u64,
    sda_is_static: bool,
    srcu_barrier_seq: u64,
    srcu_barrier_mutex: mutex,
    srcu_barrier_completion: completion,
    srcu_barrier_cpu_cnt: __SlateRecord_types_h_188,
    reschedule_jiffies: u64,
    reschedule_count: u64,
    work: delayed_work,
    irq_work: irq_work,
    srcu_ssp: *mut srcu_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_fs_h_1267 {
    f_path: path,
    __f_path: path,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_fs_h_1271 {
    f_pos_lock: mutex,
    f_pipe: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_fs_h_1287 {
    f_task_work: callback_head,
    f_llist: llist_node,
    f_ra: file_ra_state,
    f_freeptr: __SlateRecord_mm_types_h_701,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_lock {}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_lease {}

#[repr(C)]
#[derive(Clone, Copy)]
struct srcu_struct {
    srcu_ctrp: *mut srcu_ctr,
    sda: *mut srcu_data,
    srcu_reader_flavor: u8,
    dep_map: lockdep_map,
    srcu_sup: *mut srcu_usage,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_cmd {}

#[repr(C)]
#[derive(Clone, Copy)]
struct arch_uprobe {
    __slate_anon_0: __SlateRecord_uprobes_h_31,
    ops: *const uprobe_xol_ops,
    __slate_anon_2: __SlateRecord_uprobes_h_38,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct arch_uprobe_task {
    saved_scratch_register: u64,
    saved_trap_nr: u32,
    saved_tf: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hprobe {
    state: u32,
    srcu_scp: *mut srcu_ctr,
    uprobe: *mut uprobe,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_rhashtable_c_197_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_rhashtable_c_197_12 {}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_HIGH_BIT: u32 = 5;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOWARN_BIT: u32 = 13;

const ___GFP_NOFAIL_BIT: u32 = 15;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const WORK_OFFQ_POOL_SHIFT: u32 = 21;

const WORK_OFFQ_POOL_BITS: u32 = 31;

const WORK_CPU_UNBOUND: u32 = 64;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const RHT_LOOKUP_NORMAL: u32 = 0;

const RHT_LOOKUP_LIKELY: u32 = 1;

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits262U0 {
        #[bits(1)]
        pub dl_throttled: u32,
        #[bits(1)]
        pub dl_yielded: u32,
        #[bits(1)]
        pub dl_non_contending: u32,
        #[bits(1)]
        pub dl_overrun: u32,
        #[bits(1)]
        pub dl_server: u32,
        #[bits(1)]
        pub dl_server_active: u32,
        #[bits(1)]
        pub dl_defer: u32,
        #[bits(1)]
        pub dl_defer_armed: u32,
        #[bits(1)]
        pub dl_defer_running: u32,
        #[bits(1)]
        pub dl_defer_idle: u32,
        #[bits(1)]
        pub dl_bw_attached: u32,
        #[bits(5, access = na)]
        pub __slate_pad_11: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits64U0 {
        #[bits(1)]
        pub sched_reset_on_fork: u32,
        #[bits(1)]
        pub sched_contributes_to_load: u32,
        #[bits(1)]
        pub sched_migrated: u32,
        #[bits(1)]
        pub sched_task_hot: u32,
        #[bits(4, access = na)]
        pub __slate_pad_4: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits64U1 {
        #[bits(1)]
        pub sched_remote_wakeup: u32,
        #[bits(1)]
        pub sched_rt_mutex: u32,
        #[bits(1)]
        pub in_execve: u32,
        #[bits(1)]
        pub in_iowait: u32,
        #[bits(1)]
        pub restore_sigmask: u32,
        #[bits(1)]
        pub no_cgroup_migration: u32,
        #[bits(1)]
        pub frozen: u32,
        #[bits(1)]
        pub use_memdelay: u32,
        #[bits(1)]
        pub in_eventfd: u32,
        #[bits(1)]
        pub pasid_activated: u32,
        #[bits(1)]
        pub reported_split_lock: u32,
        #[bits(1)]
        pub in_thrashing: u32,
        #[bits(1)]
        pub in_nf_duplicate: u32,
        #[bits(3, access = na)]
        pub __slate_pad_13: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits265U0 {
        #[bits(1)]
        pub is_child_subreaper: u32,
        #[bits(1)]
        pub has_child_subreaper: u32,
        #[bits(1)]
        pub autoreap: u32,
        #[bits(1)]
        pub timer_create_restore_ids: u32,
        #[bits(4, access = na)]
        pub __slate_pad_4: u8,
    }
    #[bitfields::bitfield(u64, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits64U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits95U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits114U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits470U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits387U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits95U0 {
    const fn __get_base1(&self) -> u16 {
        bitint::load_bits(&self.bytes, 0, 8) as u16
    }
    const fn __set_base1(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 0, 8, value as u128)
    }
    const fn __get_type(&self) -> u16 {
        bitint::load_bits(&self.bytes, 8, 4) as u16
    }
    const fn __set_type(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 8, 4, value as u128)
    }
    const fn __get_s(&self) -> u16 {
        bitint::load_bits(&self.bytes, 12, 1) as u16
    }
    const fn __set_s(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 12, 1, value as u128)
    }
    const fn __get_dpl(&self) -> u16 {
        bitint::load_bits(&self.bytes, 13, 2) as u16
    }
    const fn __set_dpl(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 13, 2, value as u128)
    }
    const fn __get_p(&self) -> u16 {
        bitint::load_bits(&self.bytes, 15, 1) as u16
    }
    const fn __set_p(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 15, 1, value as u128)
    }
    const fn __get_limit1(&self) -> u16 {
        bitint::load_bits(&self.bytes, 16, 4) as u16
    }
    const fn __set_limit1(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 16, 4, value as u128)
    }
    const fn __get_avl(&self) -> u16 {
        bitint::load_bits(&self.bytes, 20, 1) as u16
    }
    const fn __set_avl(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 20, 1, value as u128)
    }
    const fn __get_l(&self) -> u16 {
        bitint::load_bits(&self.bytes, 21, 1) as u16
    }
    const fn __set_l(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 21, 1, value as u128)
    }
    const fn __get_d(&self) -> u16 {
        bitint::load_bits(&self.bytes, 22, 1) as u16
    }
    const fn __set_d(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 22, 1, value as u128)
    }
    const fn __get_g(&self) -> u16 {
        bitint::load_bits(&self.bytes, 23, 1) as u16
    }
    const fn __set_g(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 23, 1, value as u128)
    }
    const fn __get_base2(&self) -> u16 {
        bitint::load_bits(&self.bytes, 24, 8) as u16
    }
    const fn __set_base2(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 24, 8, value as u128)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe_task {
    state: u32,
    depth: u32,
    return_instances: *mut return_instance,
    ri_pool: *mut return_instance,
    ri_timer: timer_list,
    ri_seqcount: seqcount,
    __slate_anon_6: __SlateRecord_uprobes_h_136,
    active_uprobe: *mut uprobe,
    xol_vaddr: u64,
    signal_denied: bool,
    auprobe: *mut arch_uprobe,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct return_consumer {
    cookie: u64,
    id: u64,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct return_instance {
    hprobe: hprobe,
    func: u64,
    stack: u64,
    orig_ret_vaddr: u64,
    chained: bool,
    cons_cnt: i32,
    next: *mut return_instance,
    rcu: callback_head,
    consumer: return_consumer,
    extra_consumers: *mut return_consumer,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobes_state {
    xol_area: *mut xol_area,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct percpu_counter {
    lock: raw_spinlock,
    count: i64,
    list: list_head,
    counters: *mut i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mmu_h_25 {
    ctx_id: u64,
    tlb_gen: __SlateRecord_types_h_195,
    next_trim_cpumask: u64,
    ldt_usr_sem: rw_semaphore,
    ldt: *mut ldt_struct,
    flags: u64,
    lock: mutex,
    vdso: *mut (),
    vdso_image: *const vdso_image,
    perf_rdpmc_allowed: __SlateRecord_types_h_188,
    pkey_allocation_map: u16,
    execute_only_pkey: i16,
    global_asid: u16,
    asid_transition: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_39 {
    f: u64,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct page {
    flags: __SlateRecord_mm_types_h_39,
    __slate_anon_1: __SlateRecord_mm_types_h_89,
    __slate_anon_2: __SlateRecord_mm_types_h_155,
    _refcount: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_286 {
    val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct folio {
    __slate_anon_0: __SlateRecord_mm_types_h_406,
    __slate_anon_1: __SlateRecord_mm_types_h_451,
    __slate_anon_2: __SlateRecord_mm_types_h_483,
    __slate_anon_3: __SlateRecord_mm_types_h_497,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_701 {
    v: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_userfaultfd_ctx {}

#[repr(C)]
#[derive(Clone, Copy)]
struct pfnmap_track_ctx {
    kref: kref,
    pfn: u64,
    size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mmap_action {
    __slate_anon_0: __SlateRecord_mm_types_h_830,
    r#type: u32,
    error_override: i32,
    __slate_bits_0: __slate_bits::__SlateBits387U0,
}

// Opaque type representing current VMA (vm_area_struct) flag state. Must be
// accessed via vma_flags_xxx() helper functions.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_869 {
    __vma_flags: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_area_desc {
    mm: *mut mm_struct,
    file: *mut file,
    start: u64,
    end: u64,
    pgoff: u64,
    vm_file: *mut file,
    vma_flags: __SlateRecord_mm_types_h_869,
    page_prot: pgprot,
    vm_ops: *const vm_operations_struct,
    private_data: *mut (),
    action: mmap_action,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct vm_area_struct {
    __slate_anon_0: __SlateRecord_mm_types_h_926,
    vm_mm: *mut mm_struct,
    vm_page_prot: pgprot,
    __slate_anon_3: __SlateRecord_mm_types_h_947,
    vm_lock_seq: u32,
    __vm_anon_pgoff_lo: u32,
    anon_vma_chain: list_head,
    anon_vma: *mut anon_vma,
    vm_ops: *const vm_operations_struct,
    vm_pgoff: u64,
    vm_file: *mut file,
    vm_private_data: *mut (),
    swap_readahead_info: __SlateRecord_types_h_195,
    vm_policy: *mut mempolicy,
    __slate_pad_14: [u8; 8],
    vm_refcnt: refcount_struct,
    __vm_anon_pgoff_hi: u32,
    shared: __SlateRecord_mm_types_h_1062,
    vm_userfaultfd_ctx: vm_userfaultfd_ctx,
    pfnmap_track_ctx: *mut pfnmap_track_ctx,
}

// Opaque type representing current mm_struct flag state. Must be accessed via
// mm_flags_xxx() helper functions.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_1169 {
    __mm_flags: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mm_struct {
    __slate_anon_0: __SlateRecord_mm_types_h_1176,
    flexible_array: [u8; 0],
}

// Clear the access bit
// Clear the dirty bit
// MMF_HAS_PINNED: Whether this mm has pinned any pages.  This can be either
// replaced in the future by mm.pinned_vm when it becomes stable, or grow into
// a counter on its own. We're aggresive on this bit for now: even if the
// pinned pages were unpinned later on, we'll still keep this bit set for the
// lifecycle of this mm, just for simplicity.
// FOLL_PIN has run, never cleared
#[inline(always)]
fn __acquire_ctx_lock__9(var: &local_lock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__9(var: &local_lock) {}

#[inline(always)]
fn __release_ctx_lock__9(var: &local_lock) {}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_rhashtable_insert_slow: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rhashtable_next_key: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rhashtable_walk_enter: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rhashtable_walk_exit: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rhashtable_walk_start_check: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rhashtable_walk_next: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rhashtable_walk_peek: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rhashtable_walk_stop: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___rhashtable_init_noprof: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___rhltable_init_noprof: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rhashtable_free_and_destroy: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rhashtable_destroy: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___rht_bucket_nested: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rht_bucket_nested: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rht_bucket_nested_insert: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous",
    sym rhashtable_insert_slow,
    sym rhashtable_next_key,
    sym rhashtable_walk_enter,
    sym rhashtable_walk_exit,
    sym rhashtable_walk_start_check,
    sym rhashtable_walk_next,
    sym rhashtable_walk_peek,
    sym rhashtable_walk_stop,
    sym __rhashtable_init_noprof,
    sym __rhltable_init_noprof,
    sym rhashtable_free_and_destroy,
    sym rhashtable_destroy,
    sym __rht_bucket_nested,
    sym rht_bucket_nested,
    sym rht_bucket_nested_insert,
    options(att_syntax),
);

#[inline(always)]
fn __release_shared_ctx_lock__9(var: &local_lock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct local_lock {}

#[inline(always)]
fn __acquire_ctx_lock__10(var: &local_trylock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__10(var: &local_trylock) {}

#[inline(always)]
fn __release_ctx_lock__10(var: &local_trylock) {}

#[inline(always)]
fn __release_shared_ctx_lock__10(var: &local_trylock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct local_trylock {
    acquired: u8,
}

fn gfpflags_allow_blocking(gfp_flags: u32) -> bool {
    gfp_flags & __GFP_DIRECT_RECLAIM!() != 0
}

// GFP_ZONE_BAD is a bitmap for all combinations of __GFP_DMA, __GFP_DMA32
// __GFP_HIGHMEM and __GFP_MOVABLE that are not permitted. One flag per
// entry starting with bit 0. Bit is set if the combination is not
// allowed.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_capability_h_24 {
    val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array {
    root: *mut assoc_array_ptr,
    nr_leaves_on_tree: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_tag {
    rcu: callback_head,
    usage: refcount_struct,
    removed: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct keyring_index_key {
    hash: u64,
    __slate_anon_1: __SlateRecord_key_h_117,
    r#type: *mut key_type,
    domain_tag: *mut key_tag,
    description: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union key_payload {
    rcu_data0: *mut (),
    data: [*mut (); 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_restriction {
    check: Option<unsafe extern "C" fn(*mut key, *const key_type, *const key_payload, *mut key) -> i32>,
    key: *mut key,
    keytype: *mut key_type,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key {
    usage: refcount_struct,
    serial: i32,
    __slate_anon_2: __SlateRecord_key_h_198,
    sem: rw_semaphore,
    user: *mut key_user,
    security: *mut (),
    __slate_anon_6: __SlateRecord_key_h_208,
    last_used_at: i64,
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    perm: u32,
    quotalen: u16,
    datalen: u16,
    state: i16,
    flags: u64,
    __slate_anon_15: __SlateRecord_key_h_246,
    __slate_anon_16: __SlateRecord_key_h_261,
    restrict_link: *mut key_restriction,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_struct {
    __count: refcount_struct,
    epoll_watches: percpu_counter,
    unix_inflight: u64,
    pipe_bufs: __SlateRecord_types_h_195,
    uidhash_node: hlist_node,
    uid: __SlateRecord_uidgid_types_h_7,
    locked_vm: __SlateRecord_types_h_195,
    ratelimit: ratelimit_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct group_info {
    usage: refcount_struct,
    ngroups: i32,
    gid: [__SlateRecord_uidgid_types_h_11; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cred {
    usage: __SlateRecord_types_h_195,
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    suid: __SlateRecord_uidgid_types_h_7,
    sgid: __SlateRecord_uidgid_types_h_11,
    euid: __SlateRecord_uidgid_types_h_7,
    egid: __SlateRecord_uidgid_types_h_11,
    fsuid: __SlateRecord_uidgid_types_h_7,
    fsgid: __SlateRecord_uidgid_types_h_11,
    securebits: u32,
    cap_inheritable: __SlateRecord_capability_h_24,
    cap_permitted: __SlateRecord_capability_h_24,
    cap_effective: __SlateRecord_capability_h_24,
    cap_bset: __SlateRecord_capability_h_24,
    cap_ambient: __SlateRecord_capability_h_24,
    jit_keyring: u8,
    session_keyring: *mut key,
    process_keyring: *mut key,
    thread_keyring: *mut key,
    request_key_auth: *mut key,
    security: *mut (),
    user: *mut user_struct,
    user_ns: *mut user_namespace,
    ucounts: *mut ucounts,
    group_info: *mut group_info,
    __slate_anon_25: __SlateRecord_cred_h_147,
}

// current_cred - Access the current task's subjective credentials
//
// Access the subjective credentials of the current task.  RCU-safe,
// since nobody else can modify it.
#[repr(C)]
#[derive(Clone, Copy)]
struct rhash_head {
    next: *mut rhash_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhlist_head {
    rhead: rhash_head,
    next: *mut rhlist_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhashtable_compare_arg {
    ht: *mut rhashtable,
    key: *const (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhashtable_params {
    nelem_hint: u16,
    key_len: u16,
    key_offset: u16,
    head_offset: u16,
    max_size: u32,
    min_size: u16,
    insecure_elasticity: bool,
    automatic_shrinking: bool,
    hashfn: Option<unsafe extern "C" fn(*const (), u32, u32) -> u32>,
    obj_hashfn: Option<unsafe extern "C" fn(*const (), u32, u32) -> u32>,
    obj_cmpfn: Option<unsafe extern "C" fn(*mut rhashtable_compare_arg, *const ()) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhashtable {
    tbl: *mut bucket_table,
    key_len: u32,
    max_elems: u32,
    p: rhashtable_params,
    rhlist: bool,
    run_work: work_struct,
    run_irq_work: irq_work,
    mutex: mutex,
    lock: spinlock,
    nelems: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhltable {
    ht: rhashtable,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhashtable_walker {
    list: list_head,
    tbl: *mut bucket_table,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhashtable_iter {
    ht: *mut rhashtable,
    p: *mut rhash_head,
    list: *mut rhlist_head,
    walker: rhashtable_walker,
    slot: u32,
    skip: u32,
    end_of_table: bool,
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.__rhashtable_init_noprof")]
extern "C" fn __rhashtable_init_noprof(
    ht: *mut rhashtable,
    params: *const rhashtable_params,
    key: *mut lock_class_key,
) -> i32 {
    let mut __slate_compound_0: spinlock = unsafe { core::mem::zeroed() };
    let mut __slate_compound_3: __SlateRecord_types_h_195 = unsafe {
        core::mem::zeroed()
    };
    let mut tbl: *mut bucket_table = core::ptr::null_mut();
    let mut size: u64 = 0;
    if (unsafe { (*params).key_len }) == 0 && (unsafe { (*params).obj_hashfn }) == None
        || (unsafe { (*params).obj_hashfn }) != None
            && (unsafe { (*params).obj_cmpfn }) == None {
        return EINVAL.wrapping_neg();
    }
    unsafe { memset(ht as *mut (), 0i32, core::mem::size_of::<rhashtable>() as u64) };
    unsafe {
        mutex_init_with_key!(core::ptr::addr_of_mut!((*ht).mutex), key);
    }
    spinlock_check(unsafe { core::ptr::addr_of_mut!((*ht).lock) });
    unsafe {
        *core::ptr::addr_of_mut!((*ht).lock) = *{
            __slate_compound_0 = spinlock {
                __slate_anon_0: {
                    let mut __t0: __SlateRecord_spinlock_types_h_18 = core::mem::zeroed();
                    __t0.rlock = raw_spinlock {
                        raw_lock: qspinlock {
                            __slate_anon_0: {
                                let mut __t1: __SlateRecord_qspinlock_types_h_15 = core::mem::zeroed();
                                __t1.val = __SlateRecord_types_h_188 {
                                    counter: 0,
                                };
                                __t1
                            },
                        },
                    };
                    __t0
                },
            };
            core::ptr::addr_of_mut!(__slate_compound_0)
        };
    }
    unsafe {
        memcpy(
            core::ptr::addr_of_mut!((*ht).p) as *mut (),
            params as *const (),
            core::mem::size_of::<rhashtable_params>() as u64,
        )
    };
    alloc_tag_record!();
    if (unsafe { (*params).min_size }) != 0 {
        unsafe {
            (*ht).p.min_size = roundup_pow_of_two__4!((*params).min_size) as u16;
        }
    }
    // Cap total entries at 2^31 to avoid nelems overflow.
    unsafe {
        (*ht).max_elems = 1u32 << 31i32;
    }
    if (unsafe { (*params).max_size }) != 0 {
        unsafe {
            (*ht).p.max_size = rounddown_pow_of_two!((*params).max_size) as u32;
        }
        if (unsafe { (*ht).p.max_size }) < (unsafe { (*ht).max_elems }) / 2 {
            unsafe {
                (*ht).max_elems = (*ht).p.max_size.wrapping_mul(2);
            }
        }
    }
    unsafe {
        (*ht).p.min_size = max_t!(u16, (*ht).p.min_size, HASH_MIN_SIZE) as u16;
    }
    size = rounded_hashtable_size(
        unsafe { core::ptr::addr_of_mut!((*ht).p) as *const rhashtable_params },
    );
    unsafe {
        (*ht).key_len = (*ht).p.key_len as u32;
    }
    if (unsafe { (*params).hashfn }) == None {
        unsafe {
            (*ht).p.hashfn = Some(jhash);
        }
        if (unsafe { (*ht).key_len as u64 })
            & (core::mem::size_of::<u32>() as u64).wrapping_sub(1) == 0 {
            unsafe {
                (*ht).key_len = (((*ht).key_len as u64)
                    / (core::mem::size_of::<u32>() as u64)) as u32;
                (*ht).p.hashfn = Some(rhashtable_jhash2);
            }
        }
    }
    // This is api initialization and thus we need to guarantee the
    // initial rhashtable allocation. Upon failure, retry with the
    // smallest possible size with __GFP_NOFAIL semantics.
    tbl = bucket_table_alloc(ht, size, GFP_KERNEL!());
    if unlikely!(::slate_support::opaque_is_null(tbl)) != 0 {
        size = unsafe { max_t!(u16, (*ht).p.min_size, HASH_MIN_SIZE) as u64 };
        tbl = bucket_table_alloc(ht, size, GFP_KERNEL!() | __GFP_NOFAIL!());
    }
    atomic_set(unsafe { core::ptr::addr_of_mut!((*ht).nelems) }, 0i32);
    disable_context_analysis!();
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_612() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__8!((*ht).tbl, RCU_INITIALIZER!(tbl));
    }
    __init_work(unsafe { core::ptr::addr_of_mut!((*ht).run_work) }, 0i32);
    unsafe {
        (*core::ptr::addr_of_mut!((*ht).run_work)).data = *{
            __slate_compound_3 = __SlateRecord_types_h_195 {
                counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32)).wrapping_sub(1)
                    << (WORK_OFFQ_POOL_SHIFT as i32)) as i64,
            };
            core::ptr::addr_of_mut!(__slate_compound_3)
        };
    }
    INIT_LIST_HEAD(
        unsafe {
            core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*ht).run_work)).entry)
        },
    );
    unsafe {
        (*core::ptr::addr_of_mut!((*ht).run_work)).func = Some(rht_deferred_worker);
    }
    init_irq_work(
        unsafe { core::ptr::addr_of_mut!((*ht).run_irq_work) },
        Some(rht_deferred_irq_work),
    );
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct upid {
    nr: i32,
    ns: *mut pid_namespace,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pid {
    count: refcount_struct,
    level: u32,
    lock: spinlock,
    __slate_anon_3: __SlateRecord_pid_h_62,
    tasks: [hlist_head; 4],
    inodes: hlist_head,
    wait_pidfd: wait_queue_head,
    rcu: callback_head,
    numbers: [upid; 0],
}

fn hrtimer_get_expires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer).node.expires }
}

fn hrtimer_get_softexpires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer)._softexpires }
}

fn hrtimer_start_expires(timer: *mut hrtimer, mode: u32) {
    let mut soft: i64 = 0;
    let mut hard: i64 = 0;
    let mut delta: u64 = 0;
    soft = hrtimer_get_softexpires(timer as *const hrtimer);
    hard = hrtimer_get_expires(timer as *const hrtimer);
    delta = ktime_to_ns(ktime_sub!(hard, soft)) as u64;
    unsafe { hrtimer_start_range_ns(timer, soft, delta, mode) };
}

fn hrtimer_restart(timer: *mut hrtimer) {
    hrtimer_start_expires(timer, HRTIMER_MODE_ABS);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sighand_struct {
    siglock: spinlock,
    count: refcount_struct,
    signalfd_wqh: wait_queue_head,
    action: [k_sigaction; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pacct_struct {
    ac_flag: i32,
    ac_exitcode: i64,
    ac_mem: u64,
    ac_utime: u64,
    ac_stime: u64,
    ac_minflt: u64,
    ac_majflt: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cpu_itimer {
    expires: u64,
    incr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_cputime_atomic {
    utime: __SlateRecord_types_h_195,
    stime: __SlateRecord_types_h_195,
    sum_exec_runtime: __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct thread_group_cputimer {
    cputime_atomic: task_cputime_atomic,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct core_thread {
    task: *mut task_struct,
    next: *mut core_thread,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct core_state {
    nr_threads: __SlateRecord_types_h_188,
    dumper: core_thread,
    startup: completion,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct signal_struct {
    sigcnt: refcount_struct,
    live: __SlateRecord_types_h_188,
    nr_threads: i32,
    quick_threads: i32,
    thread_head: list_head,
    wait_chldexit: wait_queue_head,
    curr_target: *mut task_struct,
    shared_pending: sigpending,
    multiprocess: hlist_head,
    group_exit_code: i32,
    notify_count: i32,
    group_exec_task: *mut task_struct,
    group_stop_count: i32,
    flags: u32,
    core_state: *mut core_state,
    __slate_bits_0: __slate_bits::__SlateBits265U0,
    next_posix_timer_id: __SlateRecord_types_h_188,
    posix_timers: hlist_head,
    ignored_posix_timers: hlist_head,
    real_timer: hrtimer,
    it_real_incr: i64,
    it: [cpu_itimer; 2],
    cputimer: thread_group_cputimer,
    posix_cputimers: posix_cputimers,
    pids: [*mut pid; 4],
    tty_old_pgrp: *mut pid,
    leader: i32,
    tty: *mut tty_struct,
    stats_lock: seqlock,
    utime: u64,
    stime: u64,
    cutime: u64,
    cstime: u64,
    gtime: u64,
    cgtime: u64,
    prev_cputime: prev_cputime,
    nvcsw: u64,
    nivcsw: u64,
    cnvcsw: u64,
    cnivcsw: u64,
    min_flt: u64,
    maj_flt: u64,
    cmin_flt: u64,
    cmaj_flt: u64,
    inblock: u64,
    oublock: u64,
    cinblock: u64,
    coublock: u64,
    maxrss: u64,
    cmaxrss: u64,
    ioac: task_io_accounting,
    sum_sched_runtime: u64,
    rlim: [rlimit; 16],
    pacct: pacct_struct,
    stats: *mut taskstats,
    audit_tty: u32,
    tty_audit_buf: *mut tty_audit_buf,
    cgroup_threadgroup_rwsem: rw_semaphore,
    oom_flag_origin: bool,
    oom_score_adj: i16,
    oom_score_adj_min: i16,
    oom_mm: *mut mm_struct,
    cred_guard_mutex: mutex,
    exec_update_lock: rw_semaphore,
}

// group exit in progress
fn task_rlimit(task: *const task_struct, limit: u32) -> u64 {
    let mut __v0: u64;
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_344() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*(*(*task).signal).rlim
                .as_mut_ptr()
                .wrapping_offset(limit as isize)).rlim_cur) as *const u64,
        )
    };
    __v0
}

fn rlimit(limit: u32) -> u64 {
    task_rlimit(get_current() as *const task_struct, limit)
}

fn init_irq_work(
    work: *mut irq_work,
    func: Option<unsafe extern "C" fn(*mut irq_work)>,
) {
    let mut __slate_compound_0: irq_work = unsafe { core::mem::zeroed() };
    unsafe {
        *work = *{
            __slate_compound_0 = irq_work {
                node: __call_single_node {
                    __slate_anon_1: __SlateRecord_smp_types_h_60 {
                        u_flags: 0,
                    },
                    ..__call_single_node::ZERO
                },
                func: func,
                irqwait: rcuwait {
                    task: core::ptr::null_mut::<task_struct>(),
                },
            };
            core::ptr::addr_of_mut!(__slate_compound_0)
        };
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct percpu_ref_data {
    count: __SlateRecord_types_h_195,
    release: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    confirm_switch: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    __slate_bits_0: __slate_bits::__SlateBits470U0,
    rcu: callback_head,
    r#ref: *mut percpu_ref,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct percpu_ref {
    percpu_count_ptr: u64,
    data: *mut percpu_ref_data,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_slab_h_532 {}

// no-op
// kmem_cache_alloc and friends return pointers aligned to ARCH_SLAB_MINALIGN.
// kmalloc and friends return pointers aligned to both ARCH_KMALLOC_MINALIGN
// and ARCH_SLAB_MINALIGN, but here we only assume the former alignment.
// SLUB directly allocates requests fitting in to an order-1 page
// (PAGE_SIZE*2).  Larger requests are passed to the page allocator.
// Define gfp bits that should not be set for KMALLOC_NORMAL.
#[inline(always)]
fn kmalloc_type(flags: u32, token: __SlateRecord_slab_h_532) -> u32 {
    // The most common case is KMALLOC_NORMAL, so test for it
    // with a single branch for all the relevant flags.
    if likely!(
        flags
            & ((BIT!(___GFP_RECLAIMABLE_BIT as i32) as u32)
                | if IS_ENABLED__2!() != 0 {
                    BIT!(___GFP_DMA_BIT as i32) as u32
                } else {
                    0
                }
                | if IS_ENABLED!() != 0 {
                    BIT!(___GFP_ACCOUNT_BIT as i32) as u32
                } else {
                    0
                }) == 0
    ) != 0 {
        return KMALLOC_NORMAL;
    }
    // At least one of the flags has to be set. Their priorities in
    // decreasing order are:
    //  1) __GFP_DMA
    //  2) __GFP_RECLAIMABLE
    //  3) __GFP_ACCOUNT
    if IS_ENABLED__2!() != 0 && flags & __GFP_DMA!() != 0 {
        return KMALLOC_DMA;
    }
    if IS_ENABLED!() == 0 || flags & __GFP_RECLAIMABLE!() != 0 {
        return KMALLOC_RECLAIM;
    } else {
        return KMALLOC_CGROUP;
    }
}

#[inline(always)]
fn __kmalloc_index(size: u64, size_is_constant: bool) -> u32 {
    if size == 0 {
        return 0;
    }
    if size <= (KMALLOC_MIN_SIZE as u64) {
        return KMALLOC_SHIFT_LOW as u32;
    }
    if KMALLOC_MIN_SIZE <= 32 && size > 64 && size <= 96 {
        return 1;
    }
    if KMALLOC_MIN_SIZE <= 64 && size > 128 && size <= 192 {
        return 2;
    }
    if size <= 8 {
        return 3;
    }
    if size <= 16 {
        return 4;
    }
    if size <= 32 {
        return 5;
    }
    if size <= 64 {
        return 6;
    }
    if size <= 128 {
        return 7;
    }
    if size <= 256 {
        return 8;
    }
    if size <= 512 {
        return 9;
    }
    if size <= 1024 {
        return 10;
    }
    if size <= (2i32.wrapping_mul(1024i32) as u64) {
        return 11;
    }
    if size <= (4i32.wrapping_mul(1024i32) as u64) {
        return 12;
    }
    if size <= (8i32.wrapping_mul(1024i32) as u64) {
        return 13;
    }
    if size <= (16i32.wrapping_mul(1024i32) as u64) {
        return 14;
    }
    if size <= (32i32.wrapping_mul(1024i32) as u64) {
        return 15;
    }
    if size <= (64i32.wrapping_mul(1024i32) as u64) {
        return 16;
    }
    if size <= (128i32.wrapping_mul(1024i32) as u64) {
        return 17;
    }
    if size <= (256i32.wrapping_mul(1024i32) as u64) {
        return 18;
    }
    if size <= (512i32.wrapping_mul(1024i32) as u64) {
        return 19;
    }
    if size <= (1024i32.wrapping_mul(1024i32) as u64) {
        return 20;
    }
    if size <= (2i32.wrapping_mul(1024i32).wrapping_mul(1024) as u64) {
        return 21;
    }
    if IS_ENABLED!() == 0 && size_is_constant {
        if true {
            unsafe { __compiletime_assert_356() };
            unsafe { core::hint::unreachable_unchecked() };
        }
    } else {
        unsafe {
            core::arch::asm!(
                "357: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 357b - ., 3; .popsection\n# {0}",
                const 357i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string___kmalloc_index_0,
                sym __slate_asm_string___kmalloc_index_1,
                const 834i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    // Will never be reached. Needed because the compiler may complain
    4294967295
}

#[inline(always)]
fn _kmalloc_noprof(size: u64, flags: u32, token: __SlateRecord_slab_h_532) -> *mut () {
    if (unsafe { __slate_intrinsic_f217c4720f04f6db(size) }) && size != 0 {
        let mut index: u32 = 0;
        if size > KMALLOC_MAX_CACHE_SIZE!() {
            return unsafe { __kmalloc_large_noprof(size, flags) };
        }
        index = kmalloc_index!(size);
        return unsafe {
            __kmalloc_cache_noprof(
                kmalloc_caches[kmalloc_type(flags, token) as usize][index as usize],
                flags,
                size,
            )
        };
    }
    unsafe { __kmalloc_noprof(PASS_TOKEN_PARAMS!(size), flags) }
}

// reset direct map and flush TLB on unmap, can't be freed in atomic context
#[repr(C)]
#[derive(Clone, Copy)]
struct vm_struct {
    __slate_anon_0: __SlateRecord_vmalloc_h_53,
    addr: *mut (),
    size: u64,
    flags: u64,
    pages: *mut *mut page,
    page_order: u32,
    nr_pages: u64,
    phys_addr: u64,
    caller: *const (),
    requested_size: u64,
}

#[inline(always)]
fn __acquire_ctx_lock__11(var: *const __context_bitlock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__11(var: &__context_bitlock) {}

#[inline(always)]
fn __release_ctx_lock__11(var: *const __context_bitlock) {}

#[inline(always)]
fn __release_shared_ctx_lock__11(var: &__context_bitlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __context_bitlock {}

#[inline(always)]
fn bit_spin_lock(bitnum: i32, addr: *mut u64) {
    // Assuming the lock is uncontended, this never enters
    // the body of the outer loop. If it is contended, then
    // within the inner loop a non-atomic test is used to
    // busywait with less bus contention for a good time to
    // attempt to acquire the lock bit.
    preempt_count_inc!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    while unlikely!(test_and_set_bit_lock(bitnum as i64, addr)) != 0 {
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if unlikely!(preempt_count_dec_and_test!()) != 0 {
            unsafe {
                core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
            }
        }
        loop {
            cpu_relax();
            if (if (unsafe {
                __slate_intrinsic_a39e427d3b6c2df4(bitnum)
                    && __slate_intrinsic_1cfe0293d0a2af8d((addr as u64) != 0)
            }) && (addr as u64) != 0
                && unsafe { __slate_intrinsic_f217c4720f04f6db(*(addr as *const u64)) } {
                const_test_bit(bitnum as u64, addr as *const u64) as i32
            } else {
                _test_bit(bitnum as u64, addr as *const u64) as i32
            }) == 0 {
                break;
            }
        }
        preempt_count_inc!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
    }
    __acquire__2!(__bitlock!(bitnum, addr));
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_358: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

#[inline(always)]
fn bit_spin_unlock(bitnum: i32, addr: *mut u64) {
    clear_bit_unlock(bitnum as i64, addr);
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if unlikely!(preempt_count_dec_and_test!()) != 0 {
        unsafe {
            core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
        }
    }
    __release__2!(__bitlock!(bitnum, addr));
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_360: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

#[repr(C)]
#[derive(Clone, Copy)]
struct shrink_control {
    gfp_mask: u32,
    nid: i32,
    nr_to_scan: u64,
    nr_scanned: u64,
    memcg: *mut mem_cgroup,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct shrinker {
    count_objects: Option<unsafe extern "C" fn(*mut shrinker, *mut shrink_control) -> u64>,
    scan_objects: Option<unsafe extern "C" fn(*mut shrinker, *mut shrink_control) -> u64>,
    batch: i64,
    seeks: i32,
    flags: u32,
    refcount: refcount_struct,
    done: completion,
    rcu: callback_head,
    private_data: *mut (),
    list: list_head,
    nr_deferred: *mut __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vmem_altmap {
    base_pfn: u64,
    end_pfn: u64,
    reserve: u64,
    free: u64,
    align: u64,
    alloc: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pagemap_ops {
    folio_free: Option<unsafe extern "C" fn(*mut folio)>,
    migrate_to_ram: Option<unsafe extern "C" fn(*mut vm_fault) -> u32>,
    memory_failure: Option<unsafe extern "C" fn(*mut dev_pagemap, u64, u64, i32) -> i32>,
    folio_split: Option<unsafe extern "C" fn(*mut folio, *mut folio)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pagemap {
    altmap: vmem_altmap,
    r#ref: percpu_ref,
    done: completion,
    r#type: u32,
    flags: u32,
    vmemmap_shift: u64,
    ops: *const dev_pagemap_ops,
    owner: *mut (),
    nr_range: i32,
    __slate_anon_9: __SlateRecord_memremap_h_143,
}

// VMA basic access permission flags
// These flags can be updated atomically via VMA/mmap read lock.
#[repr(C)]
#[derive(Clone, Copy)]
struct vm_fault {
    __slate_anon_0: __SlateRecord_mm_h_754,
    flags: u32,
    pmd: *mut __SlateRecord_pgtable_64_types_h_22,
    pud: *mut __SlateRecord_pgtable_types_h_368,
    __slate_anon_4: __SlateRecord_mm_h_768,
    cow_page: *mut page,
    page: *mut page,
    pte: *mut __SlateRecord_pgtable_64_types_h_21,
    ptl: *mut spinlock,
    prealloc_pte: *mut page,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_operations_struct {
    open: Option<unsafe extern "C" fn(*mut vm_area_struct)>,
    close: Option<unsafe extern "C" fn(*mut vm_area_struct)>,
    mapped: Option<unsafe extern "C" fn(u64, u64, u64, *const file, *mut *mut ()) -> i32>,
    may_split: Option<unsafe extern "C" fn(*mut vm_area_struct, u64) -> i32>,
    mremap: Option<unsafe extern "C" fn(*mut vm_area_struct) -> i32>,
    mprotect: Option<unsafe extern "C" fn(*mut vm_area_struct, u64, u64, u64) -> i32>,
    fault: Option<unsafe extern "C" fn(*mut vm_fault) -> u32>,
    huge_fault: Option<unsafe extern "C" fn(*mut vm_fault, u32) -> u32>,
    map_pages: Option<unsafe extern "C" fn(*mut vm_fault, u64, u64) -> u32>,
    pagesize: Option<unsafe extern "C" fn(*mut vm_area_struct) -> u64>,
    page_mkwrite: Option<unsafe extern "C" fn(*mut vm_fault) -> u32>,
    pfn_mkwrite: Option<unsafe extern "C" fn(*mut vm_fault) -> u32>,
    access: Option<unsafe extern "C" fn(*mut vm_area_struct, u64, *mut (), i32, i32) -> i32>,
    name: Option<unsafe extern "C" fn(*mut vm_area_struct) -> *const u8>,
    set_policy: Option<unsafe extern "C" fn(*mut vm_area_struct, *mut mempolicy) -> i32>,
    get_policy: Option<unsafe extern "C" fn(*mut vm_area_struct, u64, *mut u64) -> *mut mempolicy>,
}

// Helper macro which bitwise-or combines the specified input flags into a
// vma_flags_t bitmap value. E.g.:
//
// vma_flags_t flags = mk_vma_flags(VMA_IO_BIT, VMA_PFNMAP_BIT,
//              VMA_DONTEXPAND_BIT, VMA_DONTDUMP_BIT);
//
// The compiler cleverly optimises away all of the work and this ends up being
// equivalent to aggregating the values manually.
// Test whether ALL specified VMA flags are set, e.g.:
//
// if (vma_flags_test_all(flags, VMA_READ_BIT, VMA_MAYREAD_BIT)) { ... }
// 127: arbitrary random number, small enough to assemble well
// GUP_PIN_COUNTING_BIAS, and the associated functions that use it, overload
// the page's refcount so that two separate items are tracked: the original page
// reference count, and also a new count of how many pin_user_pages() calls were
// made against the page. ("gup-pinned" is another term for the latter).
//
// With this scheme, pin_user_pages() becomes special: such pages are marked as
// distinct from normal pages. As such, the unpin_user_page() call (and its
// variants) must be used in order to release gup-pinned pages.
//
// Choice of value:
//
// By making GUP_PIN_COUNTING_BIAS a power of two, debugging of page reference
// counts with respect to pin_user_pages() and unpin_user_page() becomes
// simpler, due to the fact that adding an even power of two to the page
// refcount has the effect of using only the upper N bits, for the code that
// counts up using the bias value. This means that the lower bits are left for
// the exclusive use of the original code that increments and decrements by one
// (or at least, by much smaller values than the bias value).
//
// Of course, once the lower bits overflow into the upper bits (and this is
// OK, because subtraction recovers the original values), then visual inspection
// no longer suffices to directly view the separate counts. However, for normal
// applications that don't have huge page reference counts, this won't be an
// issue.
//
// Locking: the lockless algorithm described in folio_try_get_rcu()
// provides safe operation for get_user_pages(), folio_mkclean() and
// other calls that race to set up page table entries.
// Mask used for checking in page_pool_page_is_pp() below. page->pp_magic is
// OR'ed with PP_SIGNATURE after the allocation in order to preserve bit 0 for
// the head page of compound page and bit 1 for pfmemalloc page, as well as the
// bits used for the DMA index. page_is_pfmemalloc() is checked in
// __page_pool_put_page() to avoid recycling the pfmemalloc page.
#[repr(C)]
#[derive(Clone, Copy)]
struct kstat {
    result_mask: u32,
    mode: u16,
    nlink: u32,
    blksize: u32,
    attributes: u64,
    attributes_mask: u64,
    ino: u64,
    dev: u32,
    rdev: u32,
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    size: i64,
    atime: timespec64,
    mtime: timespec64,
    ctime: timespec64,
    btime: timespec64,
    blocks: u64,
    mnt_id: u64,
    change_cookie: u64,
    subvol: u64,
    dio_mem_align: u32,
    dio_offset_align: u32,
    dio_read_offset_align: u32,
    atomic_write_unit_min: u32,
    atomic_write_unit_max: u32,
    atomic_write_unit_max_opt: u32,
    atomic_write_segments_max: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xarray {
    xa_lock: spinlock,
    xa_flags: u32,
    xa_head: *mut (),
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
#[repr(C)]
#[derive(Clone, Copy)]
struct list_lru_one {
    list: list_head,
    nr_items: i64,
    lock: spinlock,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct list_lru_node {
    lru: list_lru_one,
    nr_items: __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct list_lru {
    node: *mut list_lru_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hlist_bl_node {
    next: *mut hlist_bl_node,
    pprev: *mut *mut hlist_bl_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uuid_h_19 {
    b: [u8; 16],
}

// The length of a UUID string ("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
// not including trailing NUL.
#[repr(C)]
#[derive(Clone, Copy)]
struct rcu_sync {
    gp_state: i32,
    gp_count: i32,
    gp_wait: wait_queue_head,
    cb_head: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct percpu_rw_semaphore {
    rss: rcu_sync,
    read_count: *mut u32,
    writer: rcuwait,
    waiters: wait_queue_head,
    block: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_projid_h_22 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kqid {
    __slate_anon_0: __SlateRecord_quota_h_69,
    r#type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mem_dqblk {
    dqb_bhardlimit: i64,
    dqb_bsoftlimit: i64,
    dqb_curspace: i64,
    dqb_rsvspace: i64,
    dqb_ihardlimit: i64,
    dqb_isoftlimit: i64,
    dqb_curinodes: i64,
    dqb_btime: i64,
    dqb_itime: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mem_dqinfo {
    dqi_format: *mut quota_format_type,
    dqi_fmt_id: i32,
    dqi_dirty_list: list_head,
    dqi_flags: u64,
    dqi_bgrace: u32,
    dqi_igrace: u32,
    dqi_max_spc_limit: i64,
    dqi_max_ino_limit: i64,
    dqi_priv: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dquot {
    dq_hash: hlist_node,
    dq_inuse: list_head,
    dq_free: list_head,
    dq_dirty: list_head,
    dq_lock: mutex,
    dq_dqb_lock: spinlock,
    dq_count: __SlateRecord_types_h_188,
    dq_sb: *mut super_block,
    dq_id: kqid,
    dq_off: i64,
    dq_flags: u64,
    dq_dqb: mem_dqblk,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct quota_format_ops {
    check_quota_file: Option<unsafe extern "C" fn(*mut super_block, i32) -> i32>,
    read_file_info: Option<unsafe extern "C" fn(*mut super_block, i32) -> i32>,
    write_file_info: Option<unsafe extern "C" fn(*mut super_block, i32) -> i32>,
    free_file_info: Option<unsafe extern "C" fn(*mut super_block, i32) -> i32>,
    read_dqblk: Option<unsafe extern "C" fn(*mut dquot) -> i32>,
    commit_dqblk: Option<unsafe extern "C" fn(*mut dquot) -> i32>,
    release_dqblk: Option<unsafe extern "C" fn(*mut dquot) -> i32>,
    get_next_id: Option<unsafe extern "C" fn(*mut super_block, *mut kqid) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dquot_operations {
    write_dquot: Option<unsafe extern "C" fn(*mut dquot) -> i32>,
    alloc_dquot: Option<unsafe extern "C" fn(*mut super_block, i32) -> *mut dquot>,
    destroy_dquot: Option<unsafe extern "C" fn(*mut dquot)>,
    acquire_dquot: Option<unsafe extern "C" fn(*mut dquot) -> i32>,
    release_dquot: Option<unsafe extern "C" fn(*mut dquot) -> i32>,
    mark_dirty: Option<unsafe extern "C" fn(*mut dquot) -> i32>,
    write_info: Option<unsafe extern "C" fn(*mut super_block, i32) -> i32>,
    get_reserved_space: Option<unsafe extern "C" fn(*mut inode) -> *mut i64>,
    get_projid: Option<unsafe extern "C" fn(*mut inode, *mut __SlateRecord_projid_h_22) -> i32>,
    get_inode_usage: Option<unsafe extern "C" fn(*mut inode, *mut i64) -> i32>,
    get_next_id: Option<unsafe extern "C" fn(*mut super_block, *mut kqid) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct qc_dqblk {
    d_fieldmask: i32,
    d_spc_hardlimit: u64,
    d_spc_softlimit: u64,
    d_ino_hardlimit: u64,
    d_ino_softlimit: u64,
    d_space: u64,
    d_ino_count: u64,
    d_ino_timer: i64,
    d_spc_timer: i64,
    d_ino_warns: i32,
    d_spc_warns: i32,
    d_rt_spc_hardlimit: u64,
    d_rt_spc_softlimit: u64,
    d_rt_space: u64,
    d_rt_spc_timer: i64,
    d_rt_spc_warns: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct qc_type_state {
    flags: u32,
    spc_timelimit: u32,
    ino_timelimit: u32,
    rt_spc_timelimit: u32,
    spc_warnlimit: u32,
    ino_warnlimit: u32,
    rt_spc_warnlimit: u32,
    ino: u64,
    blocks: u64,
    nextents: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct qc_state {
    s_incoredqs: u32,
    s_state: [qc_type_state; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct qc_info {
    i_fieldmask: i32,
    i_flags: u32,
    i_spc_timelimit: u32,
    i_ino_timelimit: u32,
    i_rt_spc_timelimit: u32,
    i_spc_warnlimit: u32,
    i_ino_warnlimit: u32,
    i_rt_spc_warnlimit: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct quotactl_ops {
    quota_on: Option<unsafe extern "C" fn(*mut super_block, i32, i32, *const path) -> i32>,
    quota_off: Option<unsafe extern "C" fn(*mut super_block, i32) -> i32>,
    quota_enable: Option<unsafe extern "C" fn(*mut super_block, u32) -> i32>,
    quota_disable: Option<unsafe extern "C" fn(*mut super_block, u32) -> i32>,
    quota_sync: Option<unsafe extern "C" fn(*mut super_block, i32) -> i32>,
    set_info: Option<unsafe extern "C" fn(*mut super_block, i32, *mut qc_info) -> i32>,
    get_dqblk: Option<unsafe extern "C" fn(*mut super_block, kqid, *mut qc_dqblk) -> i32>,
    get_nextdqblk: Option<unsafe extern "C" fn(*mut super_block, *mut kqid, *mut qc_dqblk) -> i32>,
    set_dqblk: Option<unsafe extern "C" fn(*mut super_block, kqid, *mut qc_dqblk) -> i32>,
    get_state: Option<unsafe extern "C" fn(*mut super_block, *mut qc_state) -> i32>,
    rm_xquota: Option<unsafe extern "C" fn(*mut super_block, u32) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct quota_format_type {
    qf_fmt_id: i32,
    qf_ops: *const quota_format_ops,
    qf_owner: *mut module,
    qf_next: *mut quota_format_type,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct quota_info {
    flags: u32,
    dqio_sem: rw_semaphore,
    files: [*mut inode; 3],
    info: [mem_dqinfo; 3],
    ops: [*const quota_format_ops; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sb_writers {
    frozen: u16,
    freeze_kcount: i32,
    freeze_ucount: i32,
    freeze_owner: *const (),
    rw_sem: [percpu_rw_semaphore; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct super_operations {
    alloc_inode: Option<unsafe extern "C" fn(*mut super_block) -> *mut inode>,
    destroy_inode: Option<unsafe extern "C" fn(*mut inode)>,
    free_inode: Option<unsafe extern "C" fn(*mut inode)>,
    dirty_inode: Option<unsafe extern "C" fn(*mut inode, i32)>,
    write_inode: Option<unsafe extern "C" fn(*mut inode, *mut writeback_control) -> i32>,
    sync_inode_metadata: Option<unsafe extern "C" fn(*mut inode, *mut writeback_control) -> i32>,
    drop_inode: Option<unsafe extern "C" fn(*mut inode) -> i32>,
    evict_inode: Option<unsafe extern "C" fn(*mut inode)>,
    put_super: Option<unsafe extern "C" fn(*mut super_block)>,
    sync_fs: Option<unsafe extern "C" fn(*mut super_block, i32) -> i32>,
    freeze_super: Option<unsafe extern "C" fn(*mut super_block, u32, *const ()) -> i32>,
    freeze_fs: Option<unsafe extern "C" fn(*mut super_block) -> i32>,
    thaw_super: Option<unsafe extern "C" fn(*mut super_block, u32, *const ()) -> i32>,
    unfreeze_fs: Option<unsafe extern "C" fn(*mut super_block) -> i32>,
    statfs: Option<unsafe extern "C" fn(*mut dentry, *mut kstatfs) -> i32>,
    umount_begin: Option<unsafe extern "C" fn(*mut super_block)>,
    show_options: Option<unsafe extern "C" fn(*mut seq_file, *mut dentry) -> i32>,
    show_devname: Option<unsafe extern "C" fn(*mut seq_file, *mut dentry) -> i32>,
    show_path: Option<unsafe extern "C" fn(*mut seq_file, *mut dentry) -> i32>,
    show_stats: Option<unsafe extern "C" fn(*mut seq_file, *mut dentry) -> i32>,
    quota_read: Option<unsafe extern "C" fn(*mut super_block, i32, *mut u8, u64, i64) -> i64>,
    quota_write: Option<unsafe extern "C" fn(*mut super_block, i32, *const u8, u64, i64) -> i64>,
    get_dquots: Option<unsafe extern "C" fn(*mut inode) -> *mut *mut dquot>,
    nr_cached_objects: Option<unsafe extern "C" fn(*mut super_block, *mut shrink_control) -> i64>,
    free_cached_objects: Option<unsafe extern "C" fn(*mut super_block, *mut shrink_control) -> i64>,
    remove_bdev: Option<unsafe extern "C" fn(*mut super_block, *mut block_device) -> i32>,
    shutdown: Option<unsafe extern "C" fn(*mut super_block)>,
    report_error: Option<unsafe extern "C" fn(*const fserror_event)>,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct super_block {
    s_list: list_head,
    s_dev: u32,
    s_super_dev: *mut super_dev,
    s_blocksize_bits: u8,
    s_blocksize: u64,
    s_maxbytes: i64,
    s_type: *mut file_system_type,
    s_op: *const super_operations,
    dq_op: *const dquot_operations,
    s_qcop: *const quotactl_ops,
    s_export_op: *const export_operations,
    s_flags: u64,
    s_iflags: u64,
    s_magic: u64,
    s_root: *mut dentry,
    s_umount: rw_semaphore,
    s_passive: refcount_struct,
    s_active: __SlateRecord_types_h_188,
    s_security: *mut (),
    s_xattr: *const *const xattr_handler,
    s_roots: hlist_head,
    s_roots_lock: spinlock,
    s_mounts: *mut mount,
    s_bdev: *mut block_device,
    s_bdev_file: *mut file,
    s_bdi: *mut backing_dev_info,
    s_mtd: *mut mtd_info,
    s_instances: hlist_node,
    s_quota_types: u32,
    s_dquot: quota_info,
    s_writers: sb_writers,
    s_fs_info: *mut (),
    s_time_gran: u32,
    s_time_min: i64,
    s_time_max: i64,
    s_fsnotify_mask: u32,
    s_fsnotify_info: *mut fsnotify_sb_info,
    s_id: [u8; 32],
    s_uuid: __SlateRecord_uuid_h_19,
    s_uuid_len: u8,
    s_sysfs_name: [u8; 37],
    s_max_links: u32,
    s_d_flags: u32,
    s_vfs_rename_mutex: mutex,
    s_subtype: *const u8,
    __s_d_op: *const dentry_operations,
    s_shrink: *mut shrinker,
    s_remove_count: __SlateRecord_types_h_195,
    s_readonly_remount: i32,
    s_wb_err: u32,
    s_dio_done_wq: *mut workqueue_struct,
    s_pins: hlist_head,
    s_user_ns: *mut user_namespace,
    s_dentry_lru: list_lru,
    s_inode_lru: list_lru,
    rcu: callback_head,
    destroy_work: work_struct,
    s_sync_lock: mutex,
    s_stack_depth: i32,
    __slate_pad_59: [u8; 12],
    s_inode_list_lock: spinlock,
    s_inodes: list_head,
    s_inode_wblist_lock: spinlock,
    s_inodes_wb: list_head,
    s_min_writeback_pages: i64,
    s_pending_errors: refcount_struct,
}

// sb->s_flags.  Note that these mirror the equivalent MS_* flags where
// represented in both.
// Mount read-only
// Update the on-disk [acm]times lazily
#[repr(C)]
#[derive(Clone, Copy)]
struct lockref {
    __slate_anon_0: __SlateRecord_lockref_h_26,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct qstr {
    __slate_anon_0: __SlateRecord_dcache_h_50,
    name: *const u8,
}

// 192 bytes
#[repr(C)]
#[derive(Clone, Copy)]
union shortname_store {
    string: [u8; 40],
    words: [u64; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dentry {
    d_flags: u32,
    d_seq: seqcount_spinlock,
    d_hash: hlist_bl_node,
    d_parent: *mut dentry,
    __slate_anon_4: __SlateRecord_dcache_h_99,
    d_inode: *mut inode,
    d_shortname: shortname_store,
    d_op: *const dentry_operations,
    d_sb: *mut super_block,
    d_time: u64,
    d_fsdata: *mut (),
    d_lockref: lockref,
    d_lru: list_head,
    d_sib: hlist_node,
    d_children: hlist_head,
    __slate_anon_15: __SlateRecord_dcache_h_126,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct dentry_operations {
    d_revalidate: Option<unsafe extern "C" fn(*mut inode, *const qstr, *mut dentry, u32) -> i32>,
    d_weak_revalidate: Option<unsafe extern "C" fn(*mut dentry, u32) -> i32>,
    d_hash: Option<unsafe extern "C" fn(*const dentry, *mut qstr) -> i32>,
    d_compare: Option<unsafe extern "C" fn(*const dentry, u32, *const u8, *const qstr) -> i32>,
    d_delete: Option<unsafe extern "C" fn(*const dentry) -> i32>,
    d_init: Option<unsafe extern "C" fn(*mut dentry) -> i32>,
    d_release: Option<unsafe extern "C" fn(*mut dentry)>,
    d_prune: Option<unsafe extern "C" fn(*mut dentry)>,
    d_iput: Option<unsafe extern "C" fn(*mut dentry, *mut inode)>,
    d_dname: Option<unsafe extern "C" fn(*mut dentry, *mut u8, i32) -> *mut u8>,
    d_automount: Option<unsafe extern "C" fn(*mut path) -> *mut vfsmount>,
    d_manage: Option<unsafe extern "C" fn(*const path, bool) -> i32>,
    d_real: Option<unsafe extern "C" fn(*mut dentry, u32) -> *mut dentry>,
    d_unalias_trylock: Option<unsafe extern "C" fn(*const dentry) -> bool>,
    d_unalias_unlock: Option<unsafe extern "C" fn(*const dentry)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct path {
    mnt: *mut vfsmount,
    dentry: *mut dentry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct delayed_call {
    r#fn: Option<unsafe extern "C" fn(*mut ())>,
    arg: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_context {
    refcount: __SlateRecord_types_h_195,
    active_ref: __SlateRecord_types_h_188,
    ioprio: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vfsmount {
    mnt_root: *mut dentry,
    mnt_sb: *mut super_block,
    mnt_flags: i32,
    mnt_idmap: *mut mnt_idmap,
}

fn mnt_idmap(mnt: &vfsmount) -> *mut mnt_idmap {
    // Pairs with smp_store_release() in do_idmap_mount().
    let mut __v0: *mut mnt_idmap;
    if !(__native_word__6!()
        || ((const { core::mem::size_of::<*mut mnt_idmap>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_419() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            (core::ptr::addr_of!((*mnt).mnt_idmap) as *const *mut mnt_idmap)
                as *const *mut mnt_idmap,
        )
    };
    __v0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mnt_idmapping_h_15 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mnt_idmapping_h_19 {
    val: u32,
}

// vfs{g,u}ids are created from k{g,u}ids.
// We don't allow them to be created from regular {u,g}id.
// Allow a vfs{g,u}id to be used as a k{g,u}id where we want to compare
// whether the mapped value is identical to value of a k{g,u}id.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_file_ref_h_46 {
    refcnt: __SlateRecord_types_h_195,
}

// File is embedded in backing_file object
// File is capable of returning -EAGAIN if I/O will block
// The two FMODE_NONOTIFY* define which fsnotify events should not be generated
// for an open file. These are the possible values of
// (f->f_mode & FMODE_FSNOTIFY_MASK) and their meaning:
//
// FMODE_NONOTIFY - suppress all (incl. non-permission) events.
// FMODE_NONOTIFY_PERM - suppress permission (incl. pre-content) events.
// FMODE_NONOTIFY | FMODE_NONOTIFY_PERM - suppress only FAN_ACCESS_PERM.
// Whiteout is represented by a char device.  The following constants define the
// mode and device number to use.
#[repr(C)]
#[derive(Clone, Copy)]
struct iattr {
    ia_valid: u32,
    ia_mode: u16,
    __slate_anon_2: __SlateRecord_fs_h_272,
    __slate_anon_3: __SlateRecord_fs_h_276,
    ia_size: i64,
    ia_atime: timespec64,
    ia_mtime: timespec64,
    ia_ctime: timespec64,
    ia_file: *mut file,
}

// non-RWF related bits - start at 16
#[repr(C)]
#[derive(Clone, Copy)]
struct kiocb {
    ki_filp: *mut file,
    ki_pos: i64,
    ki_complete: Option<unsafe extern "C" fn(*mut kiocb, i64)>,
    private: *mut (),
    ki_flags: i32,
    ki_ioprio: u16,
    ki_write_stream: u8,
    ki_waitq: *mut wait_page_queue,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct address_space_operations {
    read_folio: Option<unsafe extern "C" fn(*mut file, *mut folio) -> i32>,
    writepages: Option<unsafe extern "C" fn(*mut address_space, *mut writeback_control) -> i32>,
    dirty_folio: Option<unsafe extern "C" fn(*mut address_space, *mut folio) -> bool>,
    readahead: Option<unsafe extern "C" fn(*mut readahead_control)>,
    write_begin: Option<unsafe extern "C" fn(*const kiocb, *mut address_space, i64, u32, *mut *mut folio, *mut *mut ()) -> i32>,
    write_end: Option<unsafe extern "C" fn(*const kiocb, *mut address_space, i64, u32, u32, *mut folio, *mut ()) -> i32>,
    bmap: Option<unsafe extern "C" fn(*mut address_space, u64) -> u64>,
    invalidate_folio: Option<unsafe extern "C" fn(*mut folio, u64, u64)>,
    release_folio: Option<unsafe extern "C" fn(*mut folio, u32) -> bool>,
    free_folio: Option<unsafe extern "C" fn(*mut folio)>,
    direct_IO: Option<unsafe extern "C" fn(*mut kiocb, *mut iov_iter) -> i64>,
    migrate_folio: Option<unsafe extern "C" fn(*mut address_space, *mut folio, *mut folio, u32) -> i32>,
    launder_folio: Option<unsafe extern "C" fn(*mut folio) -> i32>,
    is_partially_uptodate: Option<unsafe extern "C" fn(*mut folio, u64, u64) -> bool>,
    is_dirty_writeback: Option<unsafe extern "C" fn(*mut folio, *mut bool, *mut bool)>,
    error_remove_folio: Option<unsafe extern "C" fn(*mut address_space, *mut folio) -> i32>,
    swap_activate: Option<unsafe extern "C" fn(*mut swap_info_struct, *mut file, *mut u64) -> i32>,
    swap_deactivate: Option<unsafe extern "C" fn(*mut file)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct address_space {
    host: *mut inode,
    i_pages: xarray,
    invalidate_lock: rw_semaphore,
    gfp_mask: u32,
    i_mmap_writable: __SlateRecord_types_h_188,
    i_mmap: rb_root_cached,
    nrpages: u64,
    writeback_index: u64,
    a_ops: *const address_space_operations,
    flags: u64,
    wb_err: u32,
    i_private_lock: spinlock,
    i_mmap_rwsem: rw_semaphore,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct inode_state_flags {
    __state: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct inode {
    i_mode: u16,
    i_opflags: u16,
    i_flags: u32,
    i_acl: *mut posix_acl,
    i_default_acl: *mut posix_acl,
    i_uid: __SlateRecord_uidgid_types_h_7,
    i_gid: __SlateRecord_uidgid_types_h_11,
    i_op: *const inode_operations,
    i_sb: *mut super_block,
    i_mapping: *mut address_space,
    i_security: *mut (),
    i_ino: u64,
    __slate_anon_12: __SlateRecord_fs_h_790,
    i_rdev: u32,
    i_size: i64,
    i_atime_sec: i64,
    i_mtime_sec: i64,
    i_ctime_sec: i64,
    i_atime_nsec: u32,
    i_mtime_nsec: u32,
    i_ctime_nsec: u32,
    i_generation: u32,
    i_lock: spinlock,
    i_bytes: u16,
    i_blkbits: u8,
    i_write_hint: u8,
    i_blocks: u64,
    i_state: inode_state_flags,
    i_rwsem: rw_semaphore,
    dirtied_when: u64,
    dirtied_time_when: u64,
    i_hash: hlist_node,
    i_io_list: list_head,
    i_lru: list_head,
    i_sb_list: list_head,
    i_wb_list: list_head,
    __slate_anon_36: __SlateRecord_fs_h_834,
    i_version: __SlateRecord_types_h_195,
    i_sequence: __SlateRecord_types_h_195,
    i_count: __SlateRecord_types_h_188,
    i_dio_count: __SlateRecord_types_h_188,
    i_writecount: __SlateRecord_types_h_188,
    i_readcount: __SlateRecord_types_h_188,
    __slate_anon_43: __SlateRecord_fs_h_846,
    i_flctx: *mut file_lock_context,
    i_data: address_space,
    __slate_anon_46: __SlateRecord_fs_h_852,
    __slate_anon_47: __SlateRecord_fs_h_856,
    i_fsnotify_mask: u32,
    i_fsnotify_marks: *mut fsnotify_mark_connector,
    i_private: *mut (),
}

// Get bit address from inode->i_state to use with wait_var_event()
// infrastructre.
#[repr(C)]
#[derive(Clone, Copy)]
struct fown_struct {
    file: *mut file,
    lock: rwlock,
    pid: *mut pid,
    pid_type: u32,
    uid: __SlateRecord_uidgid_types_h_7,
    euid: __SlateRecord_uidgid_types_h_7,
    signum: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_ra_state {
    start: u64,
    size: u32,
    async_size: u32,
    ra_pages: u32,
    order: u16,
    mmap_miss: u16,
    prev_pos: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct file {
    f_lock: spinlock,
    f_mode: u32,
    f_op: *const file_operations,
    f_mapping: *mut address_space,
    private_data: *mut (),
    f_inode: *mut inode,
    f_flags: u32,
    f_iocb_flags: u32,
    f_cred: *const cred,
    f_owner: *mut fown_struct,
    __slate_anon_10: __SlateRecord_fs_h_1267,
    __slate_anon_11: __SlateRecord_fs_h_1271,
    f_pos: i64,
    f_security: *mut (),
    f_wb_err: u32,
    f_sb_err: u32,
    f_ep: *mut hlist_head,
    __slate_anon_17: __SlateRecord_fs_h_1287,
    f_ref: __SlateRecord_file_ref_h_46,
}

// Multigrain timestamps
//
// Conditionally use fine-grained ctime and mtime timestamps when there
// are users actively observing them via getattr. The primary use-case
// for this is NFS clients that use the ctime to distinguish between
// different states of the file, and that are often fooled by multiple
// operations that occur in the same coarse-grained timer tick.
#[repr(C)]
#[derive(Clone, Copy)]
struct dir_context {
    actor: Option<unsafe extern "C" fn(*mut dir_context, *const u8, i32, i64, u64, u32) -> bool>,
    pos: i64,
    count: i32,
    dt_flags_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_operations {
    owner: *mut module,
    fop_flags: u32,
    llseek: Option<unsafe extern "C" fn(*mut file, i64, i32) -> i64>,
    read: Option<unsafe extern "C" fn(*mut file, *mut u8, u64, *mut i64) -> i64>,
    write: Option<unsafe extern "C" fn(*mut file, *const u8, u64, *mut i64) -> i64>,
    read_iter: Option<unsafe extern "C" fn(*mut kiocb, *mut iov_iter) -> i64>,
    write_iter: Option<unsafe extern "C" fn(*mut kiocb, *mut iov_iter) -> i64>,
    iopoll: Option<unsafe extern "C" fn(*mut kiocb, *mut io_comp_batch, u32) -> i32>,
    iterate_shared: Option<unsafe extern "C" fn(*mut file, *mut dir_context) -> i32>,
    poll: Option<unsafe extern "C" fn(*mut file, *mut poll_table_struct) -> u32>,
    unlocked_ioctl: Option<unsafe extern "C" fn(*mut file, u32, u64) -> i64>,
    compat_ioctl: Option<unsafe extern "C" fn(*mut file, u32, u64) -> i64>,
    mmap: Option<unsafe extern "C" fn(*mut file, *mut vm_area_struct) -> i32>,
    open: Option<unsafe extern "C" fn(*mut inode, *mut file) -> i32>,
    flush: Option<unsafe extern "C" fn(*mut file, *mut ()) -> i32>,
    release: Option<unsafe extern "C" fn(*mut inode, *mut file) -> i32>,
    fsync: Option<unsafe extern "C" fn(*mut file, i64, i64, i32) -> i32>,
    fasync: Option<unsafe extern "C" fn(i32, *mut file, i32) -> i32>,
    lock: Option<unsafe extern "C" fn(*mut file, i32, *mut file_lock) -> i32>,
    get_unmapped_area: Option<unsafe extern "C" fn(*mut file, u64, u64, u64, u64) -> u64>,
    check_flags: Option<unsafe extern "C" fn(i32) -> i32>,
    flock: Option<unsafe extern "C" fn(*mut file, i32, *mut file_lock) -> i32>,
    splice_write: Option<unsafe extern "C" fn(*mut pipe_inode_info, *mut file, *mut i64, u64, u32) -> i64>,
    splice_read: Option<unsafe extern "C" fn(*mut file, *mut i64, *mut pipe_inode_info, u64, u32) -> i64>,
    splice_eof: Option<unsafe extern "C" fn(*mut file)>,
    setlease: Option<unsafe extern "C" fn(*mut file, i32, *mut *mut file_lease, *mut *mut ()) -> i32>,
    fallocate: Option<unsafe extern "C" fn(*mut file, i32, i64, i64) -> i64>,
    show_fdinfo: Option<unsafe extern "C" fn(*mut seq_file, *mut file)>,
    copy_file_range: Option<unsafe extern "C" fn(*mut file, i64, *mut file, i64, u64, u32) -> i64>,
    remap_file_range: Option<unsafe extern "C" fn(*mut file, i64, *mut file, i64, i64, u32) -> i64>,
    fadvise: Option<unsafe extern "C" fn(*mut file, i64, i64, i32) -> i32>,
    uring_cmd: Option<unsafe extern "C" fn(*mut io_uring_cmd, u32) -> i32>,
    uring_cmd_iopoll: Option<unsafe extern "C" fn(*mut io_uring_cmd, *mut io_comp_batch, u32) -> i32>,
    mmap_prepare: Option<unsafe extern "C" fn(*mut vm_area_desc) -> i32>,
}

// File system supports uncached read/write buffered IO
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct inode_operations {
    lookup: Option<unsafe extern "C" fn(*mut inode, *mut dentry, u32) -> *mut dentry>,
    get_link: Option<unsafe extern "C" fn(*mut dentry, *mut inode, *mut delayed_call) -> *const u8>,
    permission: Option<unsafe extern "C" fn(*mut mnt_idmap, *mut inode, i32) -> i32>,
    get_inode_acl: Option<unsafe extern "C" fn(*mut inode, i32, bool) -> *mut posix_acl>,
    readlink: Option<unsafe extern "C" fn(*mut dentry, *mut u8, i32) -> i32>,
    create: Option<unsafe extern "C" fn(*mut mnt_idmap, *mut inode, *mut dentry, u16) -> i32>,
    link: Option<unsafe extern "C" fn(*mut dentry, *mut inode, *mut dentry) -> i32>,
    unlink: Option<unsafe extern "C" fn(*mut inode, *mut dentry) -> i32>,
    symlink: Option<unsafe extern "C" fn(*mut mnt_idmap, *mut inode, *mut dentry, *const u8) -> i32>,
    mkdir: Option<unsafe extern "C" fn(*mut mnt_idmap, *mut inode, *mut dentry, u16) -> *mut dentry>,
    rmdir: Option<unsafe extern "C" fn(*mut inode, *mut dentry) -> i32>,
    mknod: Option<unsafe extern "C" fn(*mut mnt_idmap, *mut inode, *mut dentry, u16, u32) -> i32>,
    rename: Option<unsafe extern "C" fn(*mut mnt_idmap, *mut inode, *mut dentry, *mut inode, *mut dentry, u32) -> i32>,
    setattr: Option<unsafe extern "C" fn(*mut mnt_idmap, *mut dentry, *mut iattr) -> i32>,
    getattr: Option<unsafe extern "C" fn(*mut mnt_idmap, *const path, *mut kstat, u32, u32) -> i32>,
    listxattr: Option<unsafe extern "C" fn(*mut dentry, *mut u8, u64) -> i64>,
    fiemap: Option<unsafe extern "C" fn(*mut inode, *mut fiemap_extent_info, u64, u64) -> i32>,
    update_time: Option<unsafe extern "C" fn(*mut inode, u32, u32) -> i32>,
    sync_lazytime: Option<unsafe extern "C" fn(*mut inode)>,
    atomic_open: Option<unsafe extern "C" fn(*mut inode, *mut dentry, *mut file, u32, u16) -> i32>,
    tmpfile: Option<unsafe extern "C" fn(*mut mnt_idmap, *mut inode, *mut file, u16) -> i32>,
    get_acl: Option<unsafe extern "C" fn(*mut mnt_idmap, *mut dentry, i32) -> *mut posix_acl>,
    set_acl: Option<unsafe extern "C" fn(*mut mnt_idmap, *mut dentry, *mut posix_acl, i32) -> i32>,
    fileattr_set: Option<unsafe extern "C" fn(*mut mnt_idmap, *mut dentry, *mut file_kattr) -> i32>,
    fileattr_get: Option<unsafe extern "C" fn(*mut dentry, *mut file_kattr) -> i32>,
    get_offset_ctx: Option<unsafe extern "C" fn(*mut inode) -> *mut offset_ctx>,
}

// no suid or xattr security attributes
// Note that nosuid etc flags are inode-specific: setting some file-system
// flags just means all the inodes inherit those flags by default. It might be
// possible to override it selectively if you really wanted to with some
// ioctl() that is not currently implemented.
//
// Exception: SB_RDONLY is always applied to the entire file system.
//
// Unfortunately, it is possible to change a filesystems flags with it mounted
// with files in use.  This means that all of the inodes will not have their
// i_flags updated.  Hence, i_flags no longer inherit the superblock mount
// flags, so these have to be checked separately. -- rmk@arm.uk.linux.org
#[repr(C)]
#[derive(Clone, Copy)]
struct file_system_type {
    name: *const u8,
    fs_flags: i32,
    init_fs_context: Option<unsafe extern "C" fn(*mut fs_context) -> i32>,
    parameters: *const fs_parameter_spec,
    kill_sb: Option<unsafe extern "C" fn(*mut super_block)>,
    owner: *mut module,
    list: hlist_node,
    fs_supers: hlist_head,
    s_lock_key: lock_class_key,
    s_umount_key: lock_class_key,
    s_vfs_rename_key: lock_class_key,
    s_writers_key: [lock_class_key; 3],
    i_lock_key: lock_class_key,
    i_mutex_key: lock_class_key,
    invalidate_lock_key: lock_class_key,
    i_mutex_dir_key: lock_class_key,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct offset_ctx {
    mt: maple_tree,
    next_offset: u64,
}

#[unsafe(link_section = ".text.slate_distinct.rhashtable.jhash")]
extern "C" fn jhash(key: *const (), mut length: u32, initval: u32) -> u32 {
    let mut a: u32 = 0;
    let mut b: u32 = 0;
    let mut c: u32 = 0;
    let mut k: *const u8 = key as *const u8;
    // Set up the internal state
    let __v0: u32 = JHASH_INITVAL.wrapping_add(length).wrapping_add(initval);
    c = __v0;
    b = __v0;
    a = __v0;
    // All but the last block: affect some 32 bits of (a,b,c)
    while length > 12 {
        a = a.wrapping_add(get_unaligned!(k as *mut u32));
        b = b.wrapping_add(get_unaligned!(k.wrapping_offset(4 as isize) as *mut u32));
        c = c.wrapping_add(get_unaligned!(k.wrapping_offset(8 as isize) as *mut u32));
        __jhash_mix!(a, b, c);
        length = length.wrapping_sub(12);
        k = k.wrapping_offset(12 as isize);
    }
    // Last block: affect all 32 bits of (c)
    let mut __t0: i64 = match length {
        12 => 0,
        11 => 1,
        10 => 2,
        9 => 3,
        8 => 4,
        7 => 5,
        6 => 6,
        5 => 7,
        4 => 8,
        3 => 9,
        2 => 10,
        1 => 11,
        0 => 12,
        _ => -1,
    };
    loop {
        match __t0 {
            0 => {
                c = c
                    .wrapping_add(
                        (unsafe { *k.wrapping_offset(11 as isize) as u32 }) << 24i32,
                    );
                __t0 = 1;
                continue;
            }
            1 => {
                c = c
                    .wrapping_add(
                        (unsafe { *k.wrapping_offset(10 as isize) as u32 }) << 16i32,
                    );
                __t0 = 2;
                continue;
            }
            2 => {
                c = c
                    .wrapping_add(
                        (unsafe { *k.wrapping_offset(9 as isize) as u32 }) << 8i32,
                    );
                __t0 = 3;
                continue;
            }
            3 => {
                c = c.wrapping_add(unsafe { *k.wrapping_offset(8 as isize) as u32 });
                __t0 = 4;
                continue;
            }
            4 => {
                b = b
                    .wrapping_add(
                        (unsafe { *k.wrapping_offset(7 as isize) as u32 }) << 24i32,
                    );
                __t0 = 5;
                continue;
            }
            5 => {
                b = b
                    .wrapping_add(
                        (unsafe { *k.wrapping_offset(6 as isize) as u32 }) << 16i32,
                    );
                __t0 = 6;
                continue;
            }
            6 => {
                b = b
                    .wrapping_add(
                        (unsafe { *k.wrapping_offset(5 as isize) as u32 }) << 8i32,
                    );
                __t0 = 7;
                continue;
            }
            7 => {
                b = b.wrapping_add(unsafe { *k.wrapping_offset(4 as isize) as u32 });
                __t0 = 8;
                continue;
            }
            8 => {
                a = a
                    .wrapping_add(
                        (unsafe { *k.wrapping_offset(3 as isize) as u32 }) << 24i32,
                    );
                __t0 = 9;
                continue;
            }
            9 => {
                a = a
                    .wrapping_add(
                        (unsafe { *k.wrapping_offset(2 as isize) as u32 }) << 16i32,
                    );
                __t0 = 10;
                continue;
            }
            10 => {
                a = a
                    .wrapping_add(
                        (unsafe { *k.wrapping_offset(1 as isize) as u32 }) << 8i32,
                    );
                __t0 = 11;
                continue;
            }
            11 => {
                a = a.wrapping_add(unsafe { *k.wrapping_offset(0 as isize) as u32 });
                __jhash_final!(a, b, c);
                break;
            }
            12 => {
                break; // Nothing left to add
            }
            _ => {
                break;
            }
        }
    }
    c
}

fn jhash2(mut k: *const u32, mut length: u32, initval: u32) -> u32 {
    let mut a: u32 = 0;
    let mut b: u32 = 0;
    let mut c: u32 = 0;
    // Set up the internal state
    let __v0: u32 = JHASH_INITVAL.wrapping_add(length << 2i32).wrapping_add(initval);
    c = __v0;
    b = __v0;
    a = __v0;
    // Handle most of the key
    while length > 3 {
        a = a.wrapping_add(unsafe { *k.wrapping_offset(0 as isize) });
        b = b.wrapping_add(unsafe { *k.wrapping_offset(1 as isize) });
        c = c.wrapping_add(unsafe { *k.wrapping_offset(2 as isize) });
        __jhash_mix!(a, b, c);
        length = length.wrapping_sub(3);
        k = k.wrapping_offset(3 as isize);
    }
    // Handle the last 3 u32's
    '__slate_break_2: {
        match length {
            3 => {
                c = c.wrapping_add(unsafe { *k.wrapping_offset(2 as isize) });
                b = b.wrapping_add(unsafe { *k.wrapping_offset(1 as isize) });
                a = a.wrapping_add(unsafe { *k.wrapping_offset(0 as isize) });
                __jhash_final!(a, b, c);
            }
            2 => {
                b = b.wrapping_add(unsafe { *k.wrapping_offset(1 as isize) });
                a = a.wrapping_add(unsafe { *k.wrapping_offset(0 as isize) });
                __jhash_final!(a, b, c);
            }
            1 => {
                a = a.wrapping_add(unsafe { *k.wrapping_offset(0 as isize) });
                __jhash_final!(a, b, c);
            }
            0 => {
                break '__slate_break_2; // Nothing left to add
            }
            _ => {}
        }
    }
    c
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhash_lock_head {}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct bucket_table {
    size: u32,
    nest: u32,
    hash_rnd: u32,
    walkers: list_head,
    rcu: callback_head,
    future_tbl: *mut bucket_table,
    dep_map: lockdep_map,
    __slate_pad_7: [u8; 8],
    buckets: [*mut rhash_lock_head; 0],
}

fn rht_is_a_nulls(ptr: *const rhash_head) -> bool {
    (ptr as u64) & 1 != 0
}

fn rht_obj(ht: *const rhashtable, he: *const rhash_head) -> *mut () {
    (he as *mut u8).wrapping_offset(-unsafe { (*ht).p.head_offset as isize }) as *mut ()
}

fn rht_bucket_index(tbl: *const bucket_table, hash: u32) -> u32 {
    hash & unsafe { (*tbl).size.wrapping_sub(1) }
}

#[inline(always)]
fn rht_key_get_hash(
    ht: *mut rhashtable,
    key: *const (),
    params: rhashtable_params,
    hash_rnd: u32,
) -> u32 {
    let mut hash: u32 = 0;
    // params must be equal to ht->p if it isn't constant.
    if !unsafe { __slate_intrinsic_b52e897e44daaa8(params.key_len) } {
        hash = unsafe { (*ht).p.hashfn.unwrap()(key, (*ht).key_len, hash_rnd) };
    } else {
        let __v0: u16 = params.key_len;
        let key_len: u32 = (if __v0 != 0 {
            __v0 as i32
        } else {
            unsafe { (*ht).p.key_len as i32 }
        }) as u32;
        if params.hashfn != None {
            hash = unsafe { params.hashfn.unwrap()(key, key_len, hash_rnd) };
        } else {
            if (key_len as u64) & (core::mem::size_of::<u32>() as u64).wrapping_sub(1)
                != 0 {
                hash = jhash(key, key_len, hash_rnd);
            } else {
                hash = jhash2(
                    key as *const u32,
                    ((key_len as u64) / (core::mem::size_of::<u32>() as u64)) as u32,
                    hash_rnd,
                );
            }
        }
    }
    hash
}

#[inline(always)]
fn rht_key_hashfn(
    ht: *mut rhashtable,
    tbl: *const bucket_table,
    key: *const (),
    params: rhashtable_params,
) -> u32 {
    let hash: u32 = rht_key_get_hash(ht, key, params, unsafe { (*tbl).hash_rnd });
    rht_bucket_index(tbl, hash)
}

#[inline(always)]
fn rht_head_hashfn(
    ht: *mut rhashtable,
    tbl: *const bucket_table,
    he: *const rhash_head,
    params: rhashtable_params,
) -> u32 {
    let ptr: *const u8 = rht_obj(ht as *const rhashtable, he) as *const u8;
    let __v0: u32 = if likely__4!(params.obj_hashfn) != 0 {
        let __v1: u16 = params.key_len;
        rht_bucket_index(
            tbl,
            unsafe {
                params.obj_hashfn
                    .unwrap()(
                    ptr as *const (),
                    (if __v1 != 0 { __v1 as i32 } else { (*ht).p.key_len as i32 })
                        as u32,
                    (*tbl).hash_rnd,
                )
            },
        )
    } else {
        rht_key_hashfn(
            ht,
            tbl,
            ptr.wrapping_offset(params.key_offset as isize) as *const (),
            params,
        )
    };
    __v0
}

fn rht_grow_above_75(ht: *const rhashtable, tbl: *const bucket_table) -> bool {
    // Expand table when exceeding 75% load
    (atomic_read(unsafe { core::ptr::addr_of!((*ht).nelems) }) as u32)
        > ((unsafe { (*tbl).size }) / 4).wrapping_mul(3)
        && ((unsafe { (*ht).p.max_size }) == 0
            || unsafe { (*tbl).size < (*ht).p.max_size })
}

fn rht_shrink_below_30(ht: *const rhashtable, tbl: *const bucket_table) -> bool {
    // Shrink table beneath 30% load
    (atomic_read(unsafe { core::ptr::addr_of!((*ht).nelems) }) as u32)
        < (unsafe { (*tbl).size.wrapping_mul(3) }) / 10
        && unsafe { (*tbl).size > ((*ht).p.min_size as u32) }
}

fn rht_grow_above_100(ht: *const rhashtable, tbl: *const bucket_table) -> bool {
    (atomic_read(unsafe { core::ptr::addr_of!((*ht).nelems) }) as u32)
        > unsafe { (*tbl).size }
        && ((unsafe { (*ht).p.max_size }) == 0
            || unsafe { (*tbl).size < (*ht).p.max_size })
}

fn rht_grow_above_max(ht: *const rhashtable, tbl: *const bucket_table) -> bool {
    (atomic_read(unsafe { core::ptr::addr_of!((*ht).nelems) }) as u32)
        >= unsafe { (*ht).max_elems }
}

fn lockdep_rht_mutex_is_held(ht: *mut rhashtable) -> i32 {
    1
}

fn lockdep_rht_bucket_is_held(tbl: *const bucket_table, hash: u32) -> i32 {
    1
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rhashtable_walk_start_check")]
extern "C" fn rhashtable_walk_start_check(iter: *mut rhashtable_iter) -> i32 {
    let ht: *mut rhashtable = unsafe { (*iter).ht };
    let rhlist: bool = unsafe { (*ht).rhlist };
    rcu_read_lock();
    spin_lock(unsafe { core::ptr::addr_of_mut!((*ht).lock) });
    if !::slate_support::opaque_is_null(unsafe { (*iter).walker.tbl }) {
        list_del(unsafe { core::ptr::addr_of_mut!((*iter).walker.list) });
    }
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*ht).lock) });
    if unsafe { (*iter).end_of_table } {
        return 0;
    }
    if ::slate_support::opaque_is_null(unsafe { (*iter).walker.tbl }) {
        let mut __v0: *mut bucket_table;
        let mut __v1: *mut bucket_table;
        if !(__native_word__7!()
            || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_581() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*ht).tbl) as *const *mut bucket_table,
            )
        };
        let __UNIQUE_ID_rcu_580: *mut bucket_table = __v1;
        RCU_LOCKDEP_WARN!(
            !(lockdep_rht_mutex_is_held(ht) != 0 || rcu_read_lock_any_held() != 0)
        );
        __v0 = __UNIQUE_ID_rcu_580;
        unsafe {
            (*iter).walker.tbl = __v0;
            (*iter).slot = 0;
            (*iter).skip = 0;
            (*iter).p = core::ptr::null_mut::<rhash_head>();
        }
        return EAGAIN.wrapping_neg();
    }
    '__slate_break_4: {
        if !::slate_support::opaque_is_null(unsafe { (*iter).p }) && !rhlist {
            // We need to validate that 'p' is still in the table, and
            // if so, update 'skip'
            let mut p: *mut rhash_head = core::ptr::null_mut();
            let mut skip: i32 = 0;
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            }
            p = rht_ptr_rcu(
                unsafe {
                    rht_bucket((*iter).walker.tbl as *const bucket_table, (*iter).slot)
                },
            );
            while !rht_is_a_nulls(p as *const rhash_head) {
                skip = skip.wrapping_add(1);
                if p == unsafe { (*iter).p } {
                    unsafe {
                        (*iter).skip = skip as u32;
                    }
                    break '__slate_break_4;
                }
                let mut __v6: *mut rhash_head;
                let mut __v8: *mut rhash_head;
                if !(__native_word__8!()
                    || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                        == ((const { core::mem::size_of::<i64>() }) as u64)) {
                    unsafe { __compiletime_assert_583() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v8 = unsafe {
                    core::ptr::read_volatile(
                        core::ptr::addr_of_mut!((*p).next) as *const *mut rhash_head,
                    )
                };
                let __v7: *mut rhash_head = __v8;
                RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_any_held() != 0));
                __v6 = __v7;
                p = __v6;
            }
            unsafe {
                (*iter).p = core::ptr::null_mut::<rhash_head>();
            }
        } else {
            if !::slate_support::opaque_is_null(unsafe { (*iter).p }) && rhlist {
                // Need to validate that 'list' is still in the table, and
                // if so, update 'skip' and 'p'.
                let mut p: *mut rhash_head = core::ptr::null_mut();
                let mut list: *mut rhlist_head = core::ptr::null_mut();
                let mut skip: i32 = 0;
                unsafe {
                    core::arch::asm!("", options(nostack, att_syntax));
                }
                p = rht_ptr_rcu(
                    unsafe {
                        rht_bucket(
                            (*iter).walker.tbl as *const bucket_table,
                            (*iter).slot,
                        )
                    },
                );
                while !rht_is_a_nulls(p as *const rhash_head) {
                    list = container_of!(p, rhlist_head);
                    while !::slate_support::opaque_is_null(list) {
                        skip = skip.wrapping_add(1);
                        if list == unsafe { (*iter).list } {
                            unsafe {
                                (*iter).p = p;
                                (*iter).skip = skip as u32;
                            }
                            break '__slate_break_4;
                        }
                        let mut __v13: *mut rhlist_head;
                        let mut __v15: *mut rhlist_head;
                        if !(__native_word__13!()
                            || ((const { core::mem::size_of::<*mut rhlist_head>() })
                                as u64)
                                == ((const { core::mem::size_of::<i64>() }) as u64)) {
                            unsafe { __compiletime_assert_587() };
                            unsafe { core::hint::unreachable_unchecked() };
                        }
                        __v15 = unsafe {
                            core::ptr::read_volatile(
                                core::ptr::addr_of_mut!((*list).next)
                                    as *const *mut rhlist_head,
                            )
                        };
                        let __v14: *mut rhlist_head = __v15;
                        RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
                        __v13 = __v14;
                        list = __v13;
                    }
                    let mut __v19: *mut rhash_head;
                    let mut __v21: *mut rhash_head;
                    if !(__native_word__8!()
                        || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_585() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    __v21 = unsafe {
                        core::ptr::read_volatile(
                            core::ptr::addr_of_mut!((*p).next) as *const *mut rhash_head,
                        )
                    };
                    let __v20: *mut rhash_head = __v21;
                    RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_any_held() != 0));
                    __v19 = __v20;
                    p = __v19;
                }
                unsafe {
                    (*iter).p = core::ptr::null_mut::<rhash_head>();
                }
            }
        }
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rhashtable_walk_next")]
extern "C" fn rhashtable_walk_next(iter: *mut rhashtable_iter) -> *mut () {
    let mut list: *mut rhlist_head = unsafe { (*iter).list };
    let ht: *mut rhashtable = unsafe { (*iter).ht };
    let mut p: *mut rhash_head = unsafe { (*iter).p };
    let rhlist: bool = unsafe { (*ht).rhlist };
    if !::slate_support::opaque_is_null(p) {
        let __v0: bool = if !rhlist {
            true
        } else {
            let mut __v1: *mut rhlist_head;
            let mut __v2: *mut rhlist_head;
            if !(__native_word__13!()
                || ((const { core::mem::size_of::<*mut rhlist_head>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_596() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v2 = unsafe {
                core::ptr::read_volatile(
                    core::ptr::addr_of_mut!((*list).next) as *const *mut rhlist_head,
                )
            };
            let __UNIQUE_ID_rcu_595: *mut rhlist_head = __v2;
            RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
            __v1 = __UNIQUE_ID_rcu_595;
            list = __v1;
            ::slate_support::opaque_is_null(__v1)
        };
        if __v0 {
            let mut __v5: *mut rhash_head;
            let mut __v6: *mut rhash_head;
            if !(__native_word__8!()
                || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_598() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v6 = unsafe {
                core::ptr::read_volatile(
                    core::ptr::addr_of_mut!((*p).next) as *const *mut rhash_head,
                )
            };
            let __UNIQUE_ID_rcu_597: *mut rhash_head = __v6;
            RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
            __v5 = __UNIQUE_ID_rcu_597;
            p = __v5;
            list = container_of!(p, rhlist_head);
        }
        if !rht_is_a_nulls(p as *const rhash_head) {
            unsafe {
                (*iter).skip = (*iter).skip.wrapping_add(1);
                (*iter).p = p;
                (*iter).list = list;
            }
            return rht_obj(
                ht as *const rhashtable,
                (if rhlist {
                    unsafe { core::ptr::addr_of_mut!((*list).rhead) }
                } else {
                    p
                }) as *const rhash_head,
            );
        }
        // At the end of this slot, switch to next one and then find
        // next entry from that point.
        unsafe {
            (*iter).skip = 0;
            (*iter).slot = (*iter).slot.wrapping_add(1);
        }
    }
    __rhashtable_walk_find_next(iter)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rhashtable_free_and_destroy")]
extern "C" fn rhashtable_free_and_destroy(
    ht: *mut rhashtable,
    free_fn: Option<unsafe extern "C" fn(*mut (), *mut ())>,
    arg: *mut (),
) {
    let mut tbl: *mut bucket_table = core::ptr::null_mut();
    let mut next_tbl: *mut bucket_table = core::ptr::null_mut();
    let mut i: u32 = 0;
    unsafe { irq_work_sync(core::ptr::addr_of_mut!((*ht).run_irq_work)) };
    unsafe { cancel_work_sync(core::ptr::addr_of_mut!((*ht).run_work)) };
    // Do NOT take ht->mutex here. The rehash worker establishes
    // ht->mutex -> fs_reclaim via GFP_KERNEL bucket allocation under
    // the mutex; callers on the reclaim path (e.g. simple_xattr_ht_free()
    // from evict() under the dcache shrinker for shmem/kernfs/pidfs
    // inodes) would otherwise close a circular dependency
    // fs_reclaim -> ht->mutex.
    let mut __v0: *mut bucket_table;
    let mut __v1: *mut bucket_table;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_618() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*ht).tbl) as *const *mut bucket_table,
        )
    };
    let __UNIQUE_ID_rcu_617: *mut bucket_table = __v1;
    __v0 = __UNIQUE_ID_rcu_617;
    tbl = __v0;
    loop {
        if free_fn != None {
            i = 0;
            while i < unsafe { (*tbl).size } {
                let mut pos: *mut rhash_head = core::ptr::null_mut();
                let mut next: *mut rhash_head = core::ptr::null_mut();
                cond_resched__2!();
                pos = rht_ptr_exclusive(rht_bucket(tbl as *const bucket_table, i));
                let __v3: *mut rhash_head = if !rht_is_a_nulls(
                    pos as *const rhash_head,
                ) {
                    let mut __v4: *mut rhash_head;
                    let mut __v5: *mut rhash_head;
                    if !(__native_word__8!()
                        || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_620() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    __v5 = unsafe {
                        core::ptr::read_volatile(
                            core::ptr::addr_of_mut!((*pos).next)
                                as *const *mut rhash_head,
                        )
                    };
                    let __UNIQUE_ID_rcu_619: *mut rhash_head = __v5;
                    __v4 = __UNIQUE_ID_rcu_619;
                    __v4
                } else {
                    core::ptr::null_mut::<rhash_head>()
                };
                next = __v3;
                while !rht_is_a_nulls(pos as *const rhash_head) {
                    rhashtable_free_one(ht, pos, free_fn, arg);
                    pos = next;
                    let __v7: *mut rhash_head = if !rht_is_a_nulls(
                        pos as *const rhash_head,
                    ) {
                        let mut __v8: *mut rhash_head;
                        let mut __v10: *mut rhash_head;
                        if !(__native_word__8!()
                            || ((const { core::mem::size_of::<*mut rhash_head>() })
                                as u64)
                                == ((const { core::mem::size_of::<i64>() }) as u64)) {
                            unsafe { __compiletime_assert_622() };
                            unsafe { core::hint::unreachable_unchecked() };
                        }
                        __v10 = unsafe {
                            core::ptr::read_volatile(
                                core::ptr::addr_of_mut!((*pos).next)
                                    as *const *mut rhash_head,
                            )
                        };
                        let __v9: *mut rhash_head = __v10;
                        __v8 = __v9;
                        __v8
                    } else {
                        core::ptr::null_mut::<rhash_head>()
                    };
                    next = __v7;
                }
                i = i.wrapping_add(1);
            }
        }
        let mut __v12: *mut bucket_table;
        let mut __v13: *mut bucket_table;
        if !(__native_word__7!()
            || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_624() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v13 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*tbl).future_tbl) as *const *mut bucket_table,
            )
        };
        let __UNIQUE_ID_rcu_623: *mut bucket_table = __v13;
        __v12 = __UNIQUE_ID_rcu_623;
        next_tbl = __v12;
        bucket_table_free(tbl as *const bucket_table);
        if !::slate_support::opaque_is_null(next_tbl) {
            tbl = next_tbl;
            continue;
        }
        break;
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.__rht_bucket_nested")]
extern "C" fn __rht_bucket_nested(
    tbl: *const bucket_table,
    hash: u32,
) -> *mut *mut rhash_lock_head {
    let shift: u32 = PAGE_SHIFT
        .wrapping_sub(ilog2__4!(core::mem::size_of::<*mut ()>() as u64)) as u32;
    let mut index: u32 = hash
        & ((1i32 << unsafe { (*tbl).nest }).wrapping_sub(1) as u32);
    let mut size: u32 = unsafe { (*tbl).size >> (*tbl).nest };
    let mut subhash: u32 = hash;
    let mut ntbl: *mut nested_table = core::ptr::null_mut();
    ntbl = nested_table_top(tbl);
    let mut __v0: *mut nested_table;
    let mut __v1: *mut nested_table;
    if !(__native_word__16!()
        || ((const { core::mem::size_of::<*mut nested_table>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_628() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*ntbl.wrapping_offset(index as isize)).table)
                as *const *mut nested_table,
        )
    };
    let __UNIQUE_ID_rcu_627: *mut nested_table = __v1;
    RCU_LOCKDEP_WARN!(
        !(lockdep_rht_bucket_is_held(tbl, hash) != 0 || rcu_read_lock_any_held() != 0)
    );
    __v0 = __UNIQUE_ID_rcu_627;
    ntbl = __v0;
    subhash >>= unsafe { (*tbl).nest };
    while !::slate_support::opaque_is_null(ntbl) && size > ((1i32 << shift) as u32) {
        index = subhash & ((1i32 << shift).wrapping_sub(1) as u32);
        let mut __v4: *mut nested_table;
        let mut __v5: *mut nested_table;
        if !(__native_word__16!()
            || ((const { core::mem::size_of::<*mut nested_table>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_630() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v5 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*ntbl.wrapping_offset(index as isize)).table)
                    as *const *mut nested_table,
            )
        };
        let __UNIQUE_ID_rcu_629: *mut nested_table = __v5;
        RCU_LOCKDEP_WARN!(
            !(lockdep_rht_bucket_is_held(tbl, hash) != 0
                || rcu_read_lock_any_held() != 0)
        );
        __v4 = __UNIQUE_ID_rcu_629;
        ntbl = __v4;
        size >>= shift;
        subhash >>= shift;
    }
    if ::slate_support::opaque_is_null(ntbl) {
        return core::ptr::null_mut::<*mut rhash_lock_head>();
    }
    unsafe { core::ptr::addr_of_mut!((*ntbl.wrapping_offset(subhash as isize)).bucket) }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rhashtable_next_key")]
extern "C" fn rhashtable_next_key(
    ht: *mut rhashtable,
    mut prev_key: *const (),
) -> *mut () {
    let mut tbl: *mut bucket_table = core::ptr::null_mut();
    let mut he: *mut rhash_head = core::ptr::null_mut();
    if (unsafe { unlikely!((*ht).rhlist) }) != 0 {
        return ERR_PTR(EOPNOTSUPP.wrapping_neg() as i64);
    }
    let mut __v0: *mut bucket_table;
    let mut __v1: *mut bucket_table;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_574() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*ht).tbl) as *const *mut bucket_table,
        )
    };
    let __UNIQUE_ID_rcu_573: *mut bucket_table = __v1;
    RCU_LOCKDEP_WARN!(
        !(lockdep_rht_mutex_is_held(ht) != 0 || rcu_read_lock_any_held() != 0)
    );
    __v0 = __UNIQUE_ID_rcu_573;
    tbl = __v0;
    loop {
        he = __rhashtable_next_in_table(ht, tbl, prev_key);
        if !IS_ERR_OR_NULL(he as *const ()) {
            return rht_obj(ht as *const rhashtable, he as *const rhash_head);
        }
        if ::slate_support::opaque_is_null(he) {
            prev_key = core::ptr::null::<()>();
        }
        // See any new future_tbl attached during a rehash.
        kcsan_rmb!();
        kcsan_rmb!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        let mut __v4: *mut bucket_table;
        let mut __v5: *mut bucket_table;
        if !(__native_word__7!()
            || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_576() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v5 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*tbl).future_tbl) as *const *mut bucket_table,
            )
        };
        let __UNIQUE_ID_rcu_575: *mut bucket_table = __v5;
        RCU_LOCKDEP_WARN!(
            !(lockdep_rht_mutex_is_held(ht) != 0 || rcu_read_lock_any_held() != 0)
        );
        __v4 = __UNIQUE_ID_rcu_575;
        tbl = __v4;
        if ::slate_support::opaque_is_null(tbl) {
            break;
        }
    }
    return he as *mut (); // NULL or -ENOENT
}

fn rht_bucket(tbl: *const bucket_table, hash: u32) -> *const *mut rhash_lock_head {
    let __v0: *const *mut rhash_lock_head = if (unsafe { unlikely__2!((*tbl).nest) })
        != 0 {
        rht_bucket_nested(tbl, hash) as *const *mut rhash_lock_head
    } else {
        unsafe {
            (core::ptr::addr_of!((*tbl).buckets) as *const *mut rhash_lock_head)
                .wrapping_offset(hash as isize)
        }
    };
    __v0
}

fn rht_bucket_var(tbl: *mut bucket_table, hash: u32) -> *mut *mut rhash_lock_head {
    let __v0: *mut *mut rhash_lock_head = if (unsafe { unlikely__2!((*tbl).nest) })
        != 0 {
        __rht_bucket_nested(tbl as *const bucket_table, hash)
    } else {
        unsafe {
            (core::ptr::addr_of_mut!((*tbl).buckets) as *mut *mut rhash_lock_head)
                .wrapping_offset(hash as isize)
        }
    };
    __v0
}

fn rht_bucket_insert(
    ht: *mut rhashtable,
    tbl: *mut bucket_table,
    hash: u32,
) -> *mut *mut rhash_lock_head {
    let __v0: *mut *mut rhash_lock_head = if (unsafe { unlikely__2!((*tbl).nest) })
        != 0 {
        rht_bucket_nested_insert(ht, tbl, hash)
    } else {
        unsafe {
            (core::ptr::addr_of_mut!((*tbl).buckets) as *mut *mut rhash_lock_head)
                .wrapping_offset(hash as isize)
        }
    };
    __v0
}

fn rht_lock(tbl: *mut bucket_table, bkt: *mut *mut rhash_lock_head) -> u64 {
    let mut flags: u64 = 0;
    local_irq_save!(flags);
    bit_spin_lock(0i32, bkt as *mut u64);
    lock_map_acquire!();
    flags
}

fn rht_lock_nested(
    tbl: *mut bucket_table,
    bucket: *mut *mut rhash_lock_head,
    subclass: u32,
) -> u64 {
    let mut flags: u64 = 0;
    local_irq_save!(flags);
    bit_spin_lock(0i32, bucket as *mut u64);
    lock_acquire_exclusive!();
    flags
}

fn rht_unlock(tbl: *mut bucket_table, bkt: *mut *mut rhash_lock_head, flags: u64) {
    lock_map_release!();
    bit_spin_unlock(0i32, bkt as *mut u64);
    local_irq_restore!(flags);
}

#[inline(always)]
fn __rht_ptr(
    p: *mut rhash_lock_head,
    bkt: *const *mut rhash_lock_head,
    freq: u32,
) -> *mut rhash_head {
    let p_val: u64 = (p as u64) & !BIT!(0i32);
    if !unsafe { __slate_intrinsic_1c5364fcd9da51fe(freq) } {
        unsafe { __compiletime_assert_485() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if freq == RHT_LOOKUP_LIKELY {
        return (if likely__2!(p_val) != 0 {
            p_val
        } else {
            RHT_NULLS_MARKER!(bkt) as u64
        }) as *mut rhash_head;
    } else {
        return (if p_val != 0 { p_val } else { RHT_NULLS_MARKER!(bkt) as u64 })
            as *mut rhash_head;
    }
}

#[inline(always)]
fn __rht_ptr_rcu(bkt: *const *mut rhash_lock_head, freq: u32) -> *mut rhash_head {
    let mut __v0: *mut rhash_lock_head;
    let mut __v1: *mut rhash_lock_head;
    if !(__native_word__11!()
        || ((const { core::mem::size_of::<*mut rhash_lock_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_487() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe { core::ptr::read_volatile(bkt as *const *mut rhash_lock_head) };
    let __UNIQUE_ID_rcu_486: *mut rhash_lock_head = __v1;
    RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_any_held() != 0));
    __v0 = __UNIQUE_ID_rcu_486;
    __rht_ptr(__v0, bkt, freq)
}

fn rht_ptr_rcu(bkt: *const *mut rhash_lock_head) -> *mut rhash_head {
    __rht_ptr_rcu(bkt, RHT_LOOKUP_NORMAL)
}

fn rht_ptr(
    bkt: *const *mut rhash_lock_head,
    tbl: *mut bucket_table,
    hash: u32,
) -> *mut rhash_head {
    let mut __v0: *mut rhash_lock_head;
    RCU_LOCKDEP_WARN!(
        !(lockdep_rht_bucket_is_held(tbl as *const bucket_table, hash) != 0)
    );
    __v0 = unsafe { *bkt };
    __rht_ptr(__v0, bkt, RHT_LOOKUP_NORMAL)
}

fn rht_ptr_exclusive(bkt: *const *mut rhash_lock_head) -> *mut rhash_head {
    let mut __v0: *mut rhash_lock_head;
    RCU_LOCKDEP_WARN__2!(!(1i32 != 0i32));
    __v0 = unsafe { *bkt };
    __rht_ptr(__v0, bkt, RHT_LOOKUP_NORMAL)
}

fn rht_assign_locked(bkt: *mut *mut rhash_lock_head, mut obj: *mut rhash_head) {
    if rht_is_a_nulls(obj as *const rhash_head) {
        obj = core::ptr::null_mut::<rhash_head>();
    }
    disable_context_analysis!();
    let _r_a_p__v: u64 = (((obj as u64) | 1u64 << 0i32) as *mut ()) as u64;
    if false && _r_a_p__v == 0 {
        if !(__native_word__11!()
            || ((const { core::mem::size_of::<*mut rhash_lock_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_488() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__7!(*bkt, _r_a_p__v as *mut rhash_lock_head);
        }
    } else {
        kcsan_release!();
        if !__native_word__11!() {
            unsafe { __compiletime_assert_489() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if !(__native_word__11!()
            || ((const { core::mem::size_of::<*mut rhash_lock_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_490() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__7!(*bkt, RCU_INITIALIZER!(_r_a_p__v as *mut rhash_lock_head));
        }
    }
}

fn rht_assign_unlock(
    tbl: *mut bucket_table,
    bkt: *mut *mut rhash_lock_head,
    mut obj: *mut rhash_head,
    flags: u64,
) {
    if rht_is_a_nulls(obj as *const rhash_head) {
        obj = core::ptr::null_mut::<rhash_head>();
    }
    lock_map_release!();
    disable_context_analysis!();
    let _r_a_p__v: u64 = (obj as *mut ()) as u64;
    if false && _r_a_p__v == 0 {
        if !(__native_word__11!()
            || ((const { core::mem::size_of::<*mut rhash_lock_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_491() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__7!(*bkt, _r_a_p__v as *mut rhash_lock_head);
        }
    } else {
        kcsan_release!();
        if !__native_word__11!() {
            unsafe { __compiletime_assert_492() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if !(__native_word__11!()
            || ((const { core::mem::size_of::<*mut rhash_lock_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_493() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__7!(*bkt, RCU_INITIALIZER!(_r_a_p__v as *mut rhash_lock_head));
        }
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if unlikely!(preempt_count_dec_and_test!()) != 0 {
        unsafe {
            core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
        }
    }
    __release__2!(__bitlock!(0i32, bkt));
    local_irq_restore!(flags);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_494: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

// rht_for_each_from - iterate over hash chain from given head
// @pos:	the &struct rhash_head to use as a loop cursor.
// @head:	the &struct rhash_head to start from
// @tbl:	the &struct bucket_table
// @hash:	the hash value / bucket index
// rht_for_each_rcu_from - iterate over rcu hash chain from given head
// @pos:	the &struct rhash_head to use as a loop cursor.
// @head:	the &struct rhash_head to start from
// @tbl:	the &struct bucket_table
// @hash:	the hash value / bucket index
//
// This hash chain list-traversal primitive may safely run concurrently with
// the _rcu mutation primitives such as rhashtable_insert() as long as the
// traversal is guarded by rcu_read_lock().
// rht_for_each_rcu - iterate over rcu hash chain
// @pos:	the &struct rhash_head to use as a loop cursor.
// @tbl:	the &struct bucket_table
// @hash:	the hash value / bucket index
//
// This hash chain list-traversal primitive may safely run concurrently with
// the _rcu mutation primitives such as rhashtable_insert() as long as the
// traversal is guarded by rcu_read_lock().
fn rhashtable_compare(arg: *mut rhashtable_compare_arg, obj: *const ()) -> i32 {
    let ht: *mut rhashtable = unsafe { (*arg).ht };
    let ptr: *const u8 = obj as *const u8;
    unsafe {
        memcmp(
            ptr.wrapping_offset((*ht).p.key_offset as isize) as *const (),
            (*arg).key,
            (*ht).p.key_len as u64,
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
union nested_table {
    table: *mut nested_table,
    bucket: *mut rhash_lock_head,
}

fn head_hashfn(
    ht: *mut rhashtable,
    tbl: *const bucket_table,
    he: *const rhash_head,
) -> u32 {
    rht_head_hashfn(ht, tbl, he, unsafe { (*ht).p })
}

fn nested_table_top(tbl: *const bucket_table) -> *mut nested_table {
    // The top-level bucket entry does not need RCU protection
    // because it's set at the same time as tbl->nest.
    let mut __v0: *mut rhash_lock_head;
    RCU_LOCKDEP_WARN__2!(!(1i32 != 0i32));
    __v0 = unsafe {
        *(core::ptr::addr_of!((*tbl).buckets) as *const *mut rhash_lock_head)
            .wrapping_offset(0 as isize)
    };
    (__v0 as *mut ()) as *mut nested_table
}

fn nested_table_free(mut ntbl: *mut nested_table, mut size: u32) {
    let shift: u32 = PAGE_SHIFT
        .wrapping_sub(ilog2__4!(core::mem::size_of::<*mut ()>() as u64)) as u32;
    let len: u32 = (1i32 << shift) as u32;
    let mut __v0: *mut nested_table;
    RCU_LOCKDEP_WARN__2!(!(1i32 != 0i32));
    __v0 = unsafe { (*ntbl).table };
    ntbl = __v0;
    if ::slate_support::opaque_is_null(ntbl) {
        return;
    }
    if size > len {
        size >>= shift;
        for i in 0..len {
            nested_table_free(ntbl.wrapping_offset(i as isize), size);
        }
    }
    unsafe { kfree(ntbl as *const ()) };
}

fn nested_bucket_table_free(tbl: *const bucket_table) {
    let size: u32 = unsafe { (*tbl).size >> (*tbl).nest };
    let len: u32 = (1i32 << unsafe { (*tbl).nest }) as u32;
    let mut ntbl: *mut nested_table = core::ptr::null_mut();
    ntbl = nested_table_top(tbl);
    for i in 0..len {
        nested_table_free(ntbl.wrapping_offset(i as isize), size);
    }
    unsafe { kfree(ntbl as *const ()) };
}

fn bucket_table_free(tbl: *const bucket_table) {
    if (unsafe { (*tbl).nest }) != 0 {
        nested_bucket_table_free(tbl);
    }
    unsafe { kvfree(tbl as *const ()) };
}

fn bucket_table_free_atomic(tbl: *const bucket_table) {
    if (unsafe { (*tbl).nest }) != 0 {
        nested_bucket_table_free(tbl);
    }
    unsafe { kvfree_atomic(tbl as *const ()) };
}

#[unsafe(link_section = ".text.slate_distinct.rhashtable.bucket_table_free_rcu")]
extern "C" fn bucket_table_free_rcu(head: *mut callback_head) {
    bucket_table_free(container_of__4!(head, bucket_table) as *const bucket_table);
}

fn nested_table_alloc(
    ht: *mut rhashtable,
    prev: *mut *mut nested_table,
    leaf: bool,
) -> *mut nested_table {
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_6: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut ntbl: *mut nested_table = core::ptr::null_mut();
    let mut i: i32 = 0;
    let mut __v0: *mut nested_table;
    let mut __v1: *mut nested_table;
    if !(__native_word__16!()
        || ((const { core::mem::size_of::<*mut nested_table>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_537() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe { core::ptr::read_volatile(prev as *const *mut nested_table) };
    let __UNIQUE_ID_rcu_536: *mut nested_table = __v1;
    RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
    __v0 = __UNIQUE_ID_rcu_536;
    ntbl = __v0;
    if !::slate_support::opaque_is_null(ntbl) {
        return ntbl;
    }
    let mut __v4: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = _kmalloc_noprof(
            1u64 << 12i32,
            ((1u64 << (___GFP_HIGH_BIT as i32)) as u32)
                | ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_5 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_5)
                }
            },
        );
        alloc_tag_restore!();
    } else {
        _res = _kmalloc_noprof(
            1u64 << 12i32,
            ((1u64 << (___GFP_HIGH_BIT as i32)) as u32)
                | ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_6 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_6)
                }
            },
        );
    }
    __v4 = _res;
    ntbl = __v4 as *mut nested_table;
    if !::slate_support::opaque_is_null(ntbl) && leaf {
        i = 0;
        while (i as u64) < PAGE_SIZE!() / (core::mem::size_of::<nested_table>() as u64) {
            unsafe {
                INIT_RHT_NULLS_HEAD!((*ntbl.wrapping_offset(i as isize)).bucket);
            }
            i = i.wrapping_add(1);
        }
    }
    let mut __v8: *mut nested_table;
    let __ai_ptr: *mut *mut nested_table = prev;
    kcsan_mb!();
    instrument_atomic_read_write(
        __ai_ptr as *const (),
        core::mem::size_of::<*mut nested_table>() as u64,
    );
    let mut __v9: *mut nested_table;
    let mut __ret: *mut nested_table = core::ptr::null_mut();
    let __old: *mut nested_table = core::ptr::null_mut::<nested_table>();
    let __new: *mut nested_table = ntbl;
    match (const { core::mem::size_of::<*mut nested_table>() }) as u64 {
        1 => {
            let __ptr: *mut u8 = __ai_ptr as *mut u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgb {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        2 => {
            let __ptr: *mut u16 = __ai_ptr as *mut u16;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgw {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        4 => {
            let __ptr: *mut u32 = __ai_ptr as *mut u32;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgl {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        8 => {
            let __ptr: *mut u64 = __ai_ptr as *mut u64;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgq {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        _ => {
            unsafe { __cmpxchg_wrong_size() };
        }
    }
    __v9 = __ret;
    __v8 = __v9;
    if ::slate_support::opaque_is_null(__v8) {
        return ntbl;
    }
    // Raced with another thread.
    unsafe { kfree(ntbl as *const ()) };
    let mut __v11: *mut nested_table;
    let mut __v12: *mut nested_table;
    if !(__native_word__16!()
        || ((const { core::mem::size_of::<*mut nested_table>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_539() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v12 = unsafe { core::ptr::read_volatile(prev as *const *mut nested_table) };
    let __UNIQUE_ID_rcu_538: *mut nested_table = __v12;
    RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
    __v11 = __UNIQUE_ID_rcu_538;
    __v11
}

fn nested_bucket_table_alloc(
    ht: *mut rhashtable,
    nbuckets: u64,
    gfp: u32,
) -> *mut bucket_table {
    let mut __slate_compound_1: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_2: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let shift: u32 = PAGE_SHIFT
        .wrapping_sub(ilog2__4!(core::mem::size_of::<*mut ()>() as u64)) as u32;
    let mut tbl: *mut bucket_table = core::ptr::null_mut();
    let mut size: u64 = 0;
    if nbuckets < ((1i32 << shift.wrapping_add(1)) as u64) {
        return core::ptr::null_mut::<bucket_table>();
    }
    size = 64u64.wrapping_add(core::mem::size_of::<*mut rhash_lock_head>() as u64);
    let mut __v0: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = _kmalloc_noprof(
            size,
            gfp | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_1 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_1)
                }
            },
        );
        alloc_tag_restore!();
    } else {
        _res = _kmalloc_noprof(
            size,
            gfp | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_2 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_2)
                }
            },
        );
    }
    __v0 = _res;
    tbl = __v0 as *mut bucket_table;
    if ::slate_support::opaque_is_null(tbl) {
        return core::ptr::null_mut::<bucket_table>();
    }
    if ::slate_support::opaque_is_null(
        nested_table_alloc(
            ht,
            unsafe { core::ptr::addr_of_mut!((*tbl).buckets) as *mut *mut nested_table },
            false,
        ),
    ) {
        unsafe { kfree(tbl as *const ()) };
        return core::ptr::null_mut::<bucket_table>();
    }
    unsafe {
        (*tbl).nest = ((ilog2__3!(nbuckets).wrapping_sub(1) as u32) % shift)
            .wrapping_add(1);
    }
    tbl
}

fn bucket_table_alloc(
    ht: *mut rhashtable,
    mut nbuckets: u64,
    gfp: u32,
) -> *mut bucket_table {
    let mut tbl: *mut bucket_table = core::ptr::null_mut::<bucket_table>();
    let mut size: u64 = 0;
    let mut i: i32 = 0;
    let mut __v0: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = unsafe {
            __kvmalloc_node_noprof(
                size_add(
                    64u64,
                    size_mul(
                        nbuckets,
                        (core::mem::size_of::<*mut rhash_lock_head>() as u64)
                            .wrapping_add(
                                (core::mem::size_of::<__SlateRecord_rhashtable_c_197_8>()
                                    as i32) as u64,
                            ),
                    ),
                ),
                1u64,
                gfp | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
                -1i32,
            )
        };
        alloc_tag_restore!();
    } else {
        _res = unsafe {
            __kvmalloc_node_noprof(
                size_add(
                    64u64,
                    size_mul(
                        nbuckets,
                        (core::mem::size_of::<*mut rhash_lock_head>() as u64)
                            .wrapping_add(
                                (core::mem::size_of::<__SlateRecord_rhashtable_c_197_12>()
                                    as i32) as u64,
                            ),
                    ),
                ),
                1u64,
                gfp | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
                -1i32,
            )
        };
    }
    __v0 = _res;
    tbl = __v0 as *mut bucket_table;
    size = nbuckets;
    if ::slate_support::opaque_is_null(tbl) && !gfpflags_allow_blocking(gfp) {
        tbl = nested_bucket_table_alloc(ht, nbuckets, gfp);
        nbuckets = 0;
    }
    if ::slate_support::opaque_is_null(tbl) {
        return core::ptr::null_mut::<bucket_table>();
    }
    lockdep_init_map!(
        c"rhashtable_bucket".as_ptr() as *mut u8,
        core::ptr::addr_of_mut!(__key__194)
    );
    unsafe {
        (*tbl).size = size as u32;
    }
    rcu_head_init(unsafe { core::ptr::addr_of_mut!((*tbl).rcu) });
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*tbl).walkers) });
    unsafe {
        (*tbl).hash_rnd = get_random_u32();
    }
    i = 0;
    while (i as u64) < nbuckets {
        unsafe {
            INIT_RHT_NULLS_HEAD!(
                *(core::ptr::addr_of_mut!((*tbl).buckets) as *mut *mut rhash_lock_head)
                    .wrapping_offset(i as isize)
            );
        }
        i = i.wrapping_add(1);
    }
    tbl
}

static mut __key__194: lock_class_key = unsafe { core::mem::zeroed() };

fn rhashtable_last_table(
    ht: *mut rhashtable,
    mut tbl: *mut bucket_table,
) -> *mut bucket_table {
    let mut new_tbl: *mut bucket_table = core::ptr::null_mut();
    loop {
        new_tbl = tbl;
        let mut __v0: *mut bucket_table;
        let mut __v1: *mut bucket_table;
        if !(__native_word__7!()
            || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_541() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*tbl).future_tbl) as *const *mut bucket_table,
            )
        };
        let __UNIQUE_ID_rcu_540: *mut bucket_table = __v1;
        RCU_LOCKDEP_WARN!(
            !(lockdep_rht_mutex_is_held(ht) != 0 || rcu_read_lock_any_held() != 0)
        );
        __v0 = __UNIQUE_ID_rcu_540;
        tbl = __v0;
        if ::slate_support::opaque_is_null(tbl) {
            break;
        }
    }
    new_tbl
}

fn rhashtable_rehash_one(
    ht: *mut rhashtable,
    bkt: *mut *mut rhash_lock_head,
    old_hash: u32,
) -> i32 {
    let mut __v0: *mut bucket_table;
    RCU_LOCKDEP_WARN!(!(lockdep_rht_mutex_is_held(ht) != 0));
    __v0 = unsafe { (*ht).tbl };
    let old_tbl: *mut bucket_table = __v0;
    let new_tbl: *mut bucket_table = rhashtable_last_table(ht, old_tbl);
    let mut err: i32 = EAGAIN.wrapping_neg();
    let mut head: *mut rhash_head = core::ptr::null_mut();
    let mut next: *mut rhash_head = core::ptr::null_mut();
    let mut entry: *mut rhash_head = core::ptr::null_mut();
    let mut pprev: *mut *mut rhash_head = core::ptr::null_mut::<*mut rhash_head>();
    let mut new_hash: u32 = 0;
    let mut flags: u64 = 0;
    if (unsafe { (*new_tbl).nest }) == 0 {
        err = ENOENT.wrapping_neg();
        entry = rht_ptr(bkt as *const *mut rhash_lock_head, old_tbl, old_hash);
        while !rht_is_a_nulls(entry as *const rhash_head) {
            err = 0;
            let mut __v3: *mut rhash_head;
            RCU_LOCKDEP_WARN!(
                !(lockdep_rht_bucket_is_held(old_tbl as *const bucket_table, old_hash)
                    != 0)
            );
            __v3 = unsafe { (*entry).next };
            next = __v3;
            if rht_is_a_nulls(next as *const rhash_head) {
                break;
            }
            pprev = unsafe { core::ptr::addr_of_mut!((*entry).next) };
            let mut __v7: *mut rhash_head;
            RCU_LOCKDEP_WARN!(
                !(lockdep_rht_bucket_is_held(old_tbl as *const bucket_table, old_hash)
                    != 0)
            );
            __v7 = unsafe { (*entry).next };
            entry = __v7;
        }
        if err == 0 {
            new_hash = head_hashfn(
                ht,
                new_tbl as *const bucket_table,
                entry as *const rhash_head,
            );
            flags = rht_lock_nested(
                new_tbl,
                unsafe {
                    (core::ptr::addr_of_mut!((*new_tbl).buckets)
                            as *mut *mut rhash_lock_head)
                        .wrapping_offset(new_hash as isize)
                },
                SINGLE_DEPTH_NESTING as u32,
            );
            head = rht_ptr(
                unsafe {
                    (core::ptr::addr_of_mut!((*new_tbl).buckets)
                            as *mut *mut rhash_lock_head)
                        .wrapping_offset(new_hash as isize)
                        as *const *mut rhash_lock_head
                },
                new_tbl,
                new_hash,
            );
            disable_context_analysis!();
            if !(__native_word__8!()
                || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_542() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            unsafe {
                __WRITE_ONCE__6!((*entry).next, RCU_INITIALIZER!(head));
            }
            rht_assign_unlock(
                new_tbl,
                unsafe {
                    (core::ptr::addr_of_mut!((*new_tbl).buckets)
                            as *mut *mut rhash_lock_head)
                        .wrapping_offset(new_hash as isize)
                },
                entry,
                flags,
            );
            if !::slate_support::opaque_is_null(pprev) {
                disable_context_analysis!();
                let _r_a_p__v: u64 = next as u64;
                if false && _r_a_p__v == 0 {
                    if !(__native_word__8!()
                        || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_543() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        __WRITE_ONCE__6!(*pprev, _r_a_p__v as *mut rhash_head);
                    }
                } else {
                    kcsan_release!();
                    if !__native_word__8!() {
                        unsafe { __compiletime_assert_544() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        core::arch::asm!("", options(nostack, att_syntax));
                    }
                    if !(__native_word__8!()
                        || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_545() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        __WRITE_ONCE__6!(
                            *pprev,
                            RCU_INITIALIZER!(_r_a_p__v as *mut rhash_head)
                        );
                    }
                }
            } else {
                rht_assign_locked(bkt, next);
            } // Need to preserved the bit lock.
        }
    }
    err
}

fn rhashtable_rehash_chain(ht: *mut rhashtable, old_hash: u32) -> i32 {
    let mut __v0: *mut bucket_table;
    RCU_LOCKDEP_WARN!(!(lockdep_rht_mutex_is_held(ht) != 0));
    __v0 = unsafe { (*ht).tbl };
    let old_tbl: *mut bucket_table = __v0;
    let bkt: *mut *mut rhash_lock_head = rht_bucket_var(old_tbl, old_hash);
    let mut flags: u64 = 0;
    let mut err: i32 = 0;
    if ::slate_support::opaque_is_null(bkt) {
        return 0;
    }
    flags = rht_lock(old_tbl, bkt);
    loop {
        let __v3: i32 = rhashtable_rehash_one(ht, bkt, old_hash);
        err = __v3;
        if __v3 != 0 {
            break;
        }
    }
    if err == ENOENT.wrapping_neg() {
        err = 0;
    }
    rht_unlock(old_tbl, bkt, flags);
    err
}

fn rhashtable_rehash_attach(
    ht: *mut rhashtable,
    old_tbl: *mut bucket_table,
    new_tbl: *mut bucket_table,
) -> i32 {
    // Make insertions go into the new, empty table right away. Deletions
    // and lookups will be attempted in both tables until we synchronize.
    // As cmpxchg() provides strong barriers, we do not need
    // rcu_assign_pointer().
    let mut __v0: *mut bucket_table;
    let __ai_ptr: *mut *mut bucket_table = unsafe {
        core::ptr::addr_of_mut!((*old_tbl).future_tbl)
    };
    kcsan_mb!();
    instrument_atomic_read_write(
        __ai_ptr as *const (),
        core::mem::size_of::<*mut bucket_table>() as u64,
    );
    let mut __v1: *mut bucket_table;
    let mut __ret: *mut bucket_table = core::ptr::null_mut();
    let __old: *mut bucket_table = core::ptr::null_mut::<bucket_table>();
    let __new: *mut bucket_table = new_tbl;
    match (const { core::mem::size_of::<*mut bucket_table>() }) as u64 {
        1 => {
            let __ptr: *mut u8 = __ai_ptr as *mut u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgb {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        2 => {
            let __ptr: *mut u16 = __ai_ptr as *mut u16;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgw {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        4 => {
            let __ptr: *mut u32 = __ai_ptr as *mut u32;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgl {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        8 => {
            let __ptr: *mut u64 = __ai_ptr as *mut u64;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgq {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        _ => {
            unsafe { __cmpxchg_wrong_size() };
        }
    }
    __v1 = __ret;
    __v0 = __v1;
    if !::slate_support::opaque_is_null(__v0) {
        return EEXIST.wrapping_neg();
    }
    0
}

fn rhashtable_rehash_table(ht: *mut rhashtable) -> i32 {
    let mut __v0: *mut bucket_table;
    RCU_LOCKDEP_WARN!(!(lockdep_rht_mutex_is_held(ht) != 0));
    __v0 = unsafe { (*ht).tbl };
    let old_tbl: *mut bucket_table = __v0;
    let mut new_tbl: *mut bucket_table = core::ptr::null_mut();
    let mut walker: *mut rhashtable_walker = core::ptr::null_mut();
    let mut old_hash: u32 = 0;
    let mut err: i32 = 0;
    let mut __v3: *mut bucket_table;
    RCU_LOCKDEP_WARN!(!(lockdep_rht_mutex_is_held(ht) != 0));
    __v3 = unsafe { (*old_tbl).future_tbl };
    new_tbl = __v3;
    if ::slate_support::opaque_is_null(new_tbl) {
        return 0;
    }
    old_hash = 0;
    while old_hash < unsafe { (*old_tbl).size } {
        err = rhashtable_rehash_chain(ht, old_hash);
        if err != 0 {
            return err;
        }
        cond_resched!();
        old_hash = old_hash.wrapping_add(1);
    }
    // Publish the new table pointer.
    disable_context_analysis!();
    let _r_a_p__v: u64 = new_tbl as u64;
    if false && _r_a_p__v == 0 {
        if !(__native_word__7!()
            || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_546() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__8!((*ht).tbl, _r_a_p__v as *mut bucket_table);
        }
    } else {
        kcsan_release!();
        if !__native_word__7!() {
            unsafe { __compiletime_assert_547() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if !(__native_word__7!()
            || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_548() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__8!(
                *core::ptr::addr_of_mut!((*ht).tbl),
                RCU_INITIALIZER!(_r_a_p__v as *mut bucket_table)
            );
        }
    }
    spin_lock(unsafe { core::ptr::addr_of_mut!((*ht).lock) });
    walker = unsafe { list_first_entry!(core::ptr::addr_of_mut!((*old_tbl).walkers)) };
    while (unsafe {
        list_entry_is_head!(walker, core::ptr::addr_of_mut!((*old_tbl).walkers), list)
    }) == 0 {
        unsafe {
            (*walker).tbl = core::ptr::null_mut::<bucket_table>();
        }
        walker = list_next_entry__5!(walker, list);
    }
    // Wait for readers. All new readers will see the new
    // table, and thus no references to the old table will
    // remain.
    // We do this inside the locked region so that
    // rhashtable_walk_stop() can use rcu_head_after_call_rcu()
    // to check if it should not re-link the table.
    unsafe {
        call_rcu(core::ptr::addr_of_mut!((*old_tbl).rcu), Some(bucket_table_free_rcu))
    };
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*ht).lock) });
    let mut __v11: *mut bucket_table;
    RCU_LOCKDEP_WARN!(!(lockdep_rht_mutex_is_held(ht) != 0));
    __v11 = unsafe { (*new_tbl).future_tbl };
    if !::slate_support::opaque_is_null(__v11) { EAGAIN.wrapping_neg() } else { 0 }
}

fn rhashtable_rehash_alloc(
    ht: *mut rhashtable,
    old_tbl: *mut bucket_table,
    size: u32,
) -> i32 {
    let mut new_tbl: *mut bucket_table = core::ptr::null_mut();
    let mut err: i32 = 0;
    new_tbl = bucket_table_alloc(ht, size as u64, GFP_KERNEL!());
    if ::slate_support::opaque_is_null(new_tbl) {
        return ENOMEM.wrapping_neg();
    }
    err = rhashtable_rehash_attach(ht, old_tbl, new_tbl);
    if err != 0 {
        bucket_table_free(new_tbl as *const bucket_table);
    }
    err
}

/// rhashtable_shrink - Shrink hash table while allowing concurrent lookups
/// @ht:		the hash table to shrink
///
/// This function shrinks the hash table to fit, i.e., the smallest
/// size would not cause it to expand right away automatically.
///
/// The caller must ensure that no concurrent resizing occurs by holding
/// ht->mutex.
///
/// The caller must ensure that no concurrent table mutations take place.
/// It is however valid to have concurrent lookups if they are RCU protected.
///
/// It is valid to have concurrent insertions and deletions protected by per
/// bucket locks or concurrent RCU protected lookups and traversals.
fn rhashtable_shrink(ht: *mut rhashtable) -> i32 {
    let mut __v0: *mut bucket_table;
    RCU_LOCKDEP_WARN!(!(lockdep_rht_mutex_is_held(ht) != 0));
    __v0 = unsafe { (*ht).tbl };
    let old_tbl: *mut bucket_table = __v0;
    let nelems: u32 = atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*ht).nelems) as *const __SlateRecord_types_h_188
        },
    ) as u32;
    let mut size: u32 = 0;
    if nelems != 0 {
        size = roundup_pow_of_two!(nelems.wrapping_mul(3) / 2) as u32;
    }
    if size < unsafe { (*ht).p.min_size as u32 } {
        size = unsafe { (*ht).p.min_size as u32 };
    }
    if (unsafe { (*old_tbl).size }) <= size {
        return 0;
    }
    let mut __v3: *mut bucket_table;
    RCU_LOCKDEP_WARN!(!(lockdep_rht_mutex_is_held(ht) != 0));
    __v3 = unsafe { (*old_tbl).future_tbl };
    if !::slate_support::opaque_is_null(__v3) {
        return EEXIST.wrapping_neg();
    }
    rhashtable_rehash_alloc(ht, old_tbl, size)
}

#[unsafe(link_section = ".text.slate_distinct.rhashtable.rht_deferred_worker")]
extern "C" fn rht_deferred_worker(work: *mut work_struct) {
    let mut ht: *mut rhashtable = core::ptr::null_mut();
    let mut tbl: *mut bucket_table = core::ptr::null_mut();
    let mut err: i32 = 0;
    ht = container_of__8!(work, rhashtable);
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*ht).mutex)) };
    let mut __v1: *mut bucket_table;
    RCU_LOCKDEP_WARN!(!(lockdep_rht_mutex_is_held(ht) != 0));
    __v1 = unsafe { (*ht).tbl };
    tbl = __v1;
    tbl = rhashtable_last_table(ht, tbl);
    if rht_grow_above_75(ht as *const rhashtable, tbl as *const bucket_table) {
        err = rhashtable_rehash_alloc(ht, tbl, unsafe { (*tbl).size.wrapping_mul(2) });
    } else {
        if (unsafe { (*ht).p.automatic_shrinking })
            && rht_shrink_below_30(ht as *const rhashtable, tbl as *const bucket_table) {
            err = rhashtable_shrink(ht);
        } else {
            if (unsafe { (*tbl).nest }) != 0 {
                err = rhashtable_rehash_alloc(ht, tbl, unsafe { (*tbl).size });
            }
        }
    }
    if err == 0 || err == EEXIST.wrapping_neg() {
        let mut nerr: i32 = 0;
        nerr = rhashtable_rehash_table(ht);
        let __v4: i32 = err;
        err = if __v4 != 0 { __v4 } else { nerr };
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*ht).mutex)) };
    // Re-arm via @run_work, not @run_irq_work.
    // rhashtable_free_and_destroy() drains async work as irq_work_sync()
    // followed by cancel_work_sync(). If this site queued irq_work while
    // cancel_work_sync() was waiting for us, irq_work_sync() would already
    // have returned and the stale irq_work could fire post-teardown.
    // cancel_work_sync() natively handles self-requeue on @run_work.
    if err != 0 {
        schedule_work(unsafe { core::ptr::addr_of_mut!((*ht).run_work) });
    }
}

/// Insert-path callers can run under a raw spinlock (e.g. an insecure_elasticity
/// user). Calling schedule_work() under that lock records caller_lock ->
/// pool->lock -> pi_lock -> rq->__lock, closing a locking cycle if any of
/// these is acquired in the reverse direction elsewhere. Bounce through
/// irq_work so the schedule_work() runs with the caller's lock no longer held.
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rht_deferred_irq_work")]
extern "C" fn rht_deferred_irq_work(irq_work: *mut irq_work) {
    let ht: *mut rhashtable = container_of__25!(irq_work, rhashtable);
    schedule_work(unsafe { core::ptr::addr_of_mut!((*ht).run_work) });
}

fn rhashtable_insert_rehash(ht: *mut rhashtable, tbl: *mut bucket_table) -> i32 {
    let mut old_tbl: *mut bucket_table = core::ptr::null_mut();
    let mut new_tbl: *mut bucket_table = core::ptr::null_mut();
    let mut size: u32 = 0;
    let mut err: i32 = 0;
    let mut __v0: *mut bucket_table;
    let mut __v1: *mut bucket_table;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_550() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*ht).tbl) as *const *mut bucket_table,
        )
    };
    let __UNIQUE_ID_rcu_549: *mut bucket_table = __v1;
    RCU_LOCKDEP_WARN!(
        !(lockdep_rht_mutex_is_held(ht) != 0 || rcu_read_lock_any_held() != 0)
    );
    __v0 = __UNIQUE_ID_rcu_549;
    old_tbl = __v0;
    size = unsafe { (*tbl).size };
    err = EBUSY.wrapping_neg();
    '__slate_break_4: {
        if rht_grow_above_75(ht as *const rhashtable, tbl as *const bucket_table) {
            size = size.wrapping_mul(2);
        } else {
            if old_tbl != tbl {
                break '__slate_break_4;
            }
        } // Do not schedule more than one rehash
        err = ENOMEM.wrapping_neg();
        new_tbl = bucket_table_alloc(ht, size as u64, GFP_ATOMIC!() | __GFP_NOWARN!());
        if !::slate_support::opaque_is_null(new_tbl) {
            err = rhashtable_rehash_attach(ht, tbl, new_tbl);
            if err != 0 {
                bucket_table_free_atomic(new_tbl as *const bucket_table);
                if err == EEXIST.wrapping_neg() {
                    err = 0;
                }
            } else {
                unsafe { irq_work_queue(core::ptr::addr_of_mut!((*ht).run_irq_work)) };
            }
            return err;
        }
    }
    let mut __v5: *mut bucket_table;
    disable_context_analysis!();
    let mut __v6: *mut bucket_table;
    let mut __v7: *mut bucket_table;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_552() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v7 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*tbl).future_tbl) as *const *mut bucket_table,
        )
    };
    let __UNIQUE_ID_rcu_551: *mut bucket_table = __v7;
    __v6 = __UNIQUE_ID_rcu_551;
    __v5 = __v6;
    if (!::slate_support::opaque_is_null(__v5) as i64) != 0 {
        return 0;
    } // Do not fail the insert if someone else did a rehash.
    // Schedule async rehash to retry allocation in process context.
    if err == ENOMEM.wrapping_neg() {
        unsafe { irq_work_queue(core::ptr::addr_of_mut!((*ht).run_irq_work)) };
    }
    err
}

fn rhashtable_lookup_one(
    ht: *mut rhashtable,
    bkt: *mut *mut rhash_lock_head,
    tbl: *mut bucket_table,
    hash: u32,
    key: *const (),
    obj: *mut rhash_head,
) -> *mut () {
    let mut arg: rhashtable_compare_arg = rhashtable_compare_arg {
        ht: ht,
        key: key,
    };
    let mut pprev: *mut *mut rhash_head = core::ptr::null_mut::<*mut rhash_head>();
    let mut head: *mut rhash_head = core::ptr::null_mut();
    let mut elasticity: i32 = 0;
    elasticity = RHT_ELASTICITY as i32;
    head = rht_ptr(bkt as *const *mut rhash_lock_head, tbl, hash);
    while !rht_is_a_nulls(head as *const rhash_head) {
        let mut list: *mut rhlist_head = core::ptr::null_mut();
        let mut plist: *mut rhlist_head = core::ptr::null_mut();
        elasticity = elasticity.wrapping_sub(1);
        if ::slate_support::opaque_is_null(key)
            || (if (unsafe { (*ht).p.obj_cmpfn }) != None {
                unsafe {
                    (*ht).p.obj_cmpfn
                        .unwrap()(
                        core::ptr::addr_of_mut!(arg),
                        rht_obj(ht as *const rhashtable, head as *const rhash_head)
                            as *const (),
                    )
                }
            } else {
                rhashtable_compare(
                    core::ptr::addr_of_mut!(arg),
                    rht_obj(ht as *const rhashtable, head as *const rhash_head)
                        as *const (),
                )
            }) != 0 {
            pprev = unsafe { core::ptr::addr_of_mut!((*head).next) };
        } else {
            if !unsafe { (*ht).rhlist } {
                return rht_obj(ht as *const rhashtable, head as *const rhash_head);
            }
            list = container_of!(obj, rhlist_head);
            plist = container_of!(head, rhlist_head);
            disable_context_analysis!();
            if !(__native_word__13!()
                || ((const { core::mem::size_of::<*mut rhlist_head>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_553() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            unsafe {
                __WRITE_ONCE__15!((*list).next, RCU_INITIALIZER!(plist));
            }
            let mut __v3: *mut rhash_head;
            RCU_LOCKDEP_WARN!(
                !(lockdep_rht_bucket_is_held(tbl as *const bucket_table, hash) != 0)
            );
            __v3 = unsafe { (*head).next };
            head = __v3;
            disable_context_analysis!();
            if !(__native_word__8!()
                || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_554() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            unsafe {
                __WRITE_ONCE__6!((*list).rhead.next, RCU_INITIALIZER!(head));
            }
            if !::slate_support::opaque_is_null(pprev) {
                disable_context_analysis!();
                let _r_a_p__v: u64 = obj as u64;
                if false && _r_a_p__v == 0 {
                    if !(__native_word__8!()
                        || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_555() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        __WRITE_ONCE__6!(*pprev, _r_a_p__v as *mut rhash_head);
                    }
                } else {
                    kcsan_release!();
                    if !__native_word__8!() {
                        unsafe { __compiletime_assert_556() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        core::arch::asm!("", options(nostack, att_syntax));
                    }
                    if !(__native_word__8!()
                        || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_557() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        __WRITE_ONCE__6!(
                            *pprev,
                            RCU_INITIALIZER!(_r_a_p__v as *mut rhash_head)
                        );
                    }
                }
            } else {
                rht_assign_locked(bkt, obj);
            } // Need to preserve the bit lock
            return core::ptr::null_mut::<()>();
        }
        let mut __v6: *mut rhash_head;
        RCU_LOCKDEP_WARN!(
            !(lockdep_rht_bucket_is_held(tbl as *const bucket_table, hash) != 0)
        );
        __v6 = unsafe { (*head).next };
        head = __v6;
    }
    if elasticity <= 0 && !unsafe { (*ht).p.insecure_elasticity } {
        return ERR_PTR(EAGAIN.wrapping_neg() as i64);
    }
    ERR_PTR(ENOENT.wrapping_neg() as i64)
}

fn rhashtable_insert_one(
    ht: *mut rhashtable,
    bkt: *mut *mut rhash_lock_head,
    tbl: *mut bucket_table,
    hash: u32,
    obj: *mut rhash_head,
    data: *mut (),
) -> *mut bucket_table {
    let mut new_tbl: *mut bucket_table = core::ptr::null_mut();
    let mut head: *mut rhash_head = core::ptr::null_mut();
    if !IS_ERR_OR_NULL(data as *const ()) {
        return ERR_PTR(EEXIST.wrapping_neg() as i64) as *mut bucket_table;
    }
    if PTR_ERR(data as *const ()) != (EAGAIN.wrapping_neg() as i64)
        && PTR_ERR(data as *const ()) != (ENOENT.wrapping_neg() as i64) {
        return ERR_CAST(data as *const ()) as *mut bucket_table;
    }
    let mut __v0: *mut bucket_table;
    let mut __v1: *mut bucket_table;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_559() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*tbl).future_tbl) as *const *mut bucket_table,
        )
    };
    let __UNIQUE_ID_rcu_558: *mut bucket_table = __v1;
    RCU_LOCKDEP_WARN!(
        !(lockdep_rht_mutex_is_held(ht) != 0 || rcu_read_lock_any_held() != 0)
    );
    __v0 = __UNIQUE_ID_rcu_558;
    new_tbl = __v0;
    if !::slate_support::opaque_is_null(new_tbl) {
        return new_tbl;
    }
    if PTR_ERR(data as *const ()) != (ENOENT.wrapping_neg() as i64) {
        return ERR_CAST(data as *const ()) as *mut bucket_table;
    }
    if unlikely!(rht_grow_above_max(ht as *const rhashtable, tbl as *const bucket_table))
        != 0 {
        return ERR_PTR(E2BIG.wrapping_neg() as i64) as *mut bucket_table;
    }
    if unlikely!(rht_grow_above_100(ht as *const rhashtable, tbl as *const bucket_table))
        != 0 && !unsafe { (*ht).p.insecure_elasticity } {
        return ERR_PTR(EAGAIN.wrapping_neg() as i64) as *mut bucket_table;
    }
    head = rht_ptr(bkt as *const *mut rhash_lock_head, tbl, hash);
    disable_context_analysis!();
    if !(__native_word__8!()
        || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_560() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__6!((*obj).next, RCU_INITIALIZER!(head));
    }
    if unsafe { (*ht).rhlist } {
        let mut list: *mut rhlist_head = core::ptr::null_mut();
        list = container_of!(obj, rhlist_head);
        disable_context_analysis!();
        if !(__native_word__13!()
            || ((const { core::mem::size_of::<*mut rhlist_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_561() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__13!(
                (*list).next,
                RCU_INITIALIZER!(core::ptr::null_mut::<()>())
            );
        }
    }
    // bkt is always the head of the list, so it holds
    // the lock, which we need to preserve
    rht_assign_locked(bkt, obj);
    core::ptr::null_mut::<bucket_table>()
}

fn rhashtable_try_insert(
    ht: *mut rhashtable,
    key: *const (),
    obj: *mut rhash_head,
) -> *mut () {
    let mut new_tbl: *mut bucket_table = core::ptr::null_mut();
    let mut tbl: *mut bucket_table = core::ptr::null_mut();
    let mut bkt: *mut *mut rhash_lock_head = core::ptr::null_mut();
    let mut flags: u64 = 0;
    let mut hash: u32 = 0;
    let mut data: *mut () = core::ptr::null_mut();
    let mut __v0: *mut bucket_table;
    let mut __v1: *mut bucket_table;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_563() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*ht).tbl) as *const *mut bucket_table,
        )
    };
    let __UNIQUE_ID_rcu_562: *mut bucket_table = __v1;
    RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
    __v0 = __UNIQUE_ID_rcu_562;
    new_tbl = __v0;
    loop {
        tbl = new_tbl;
        hash = rht_head_hashfn(
            ht,
            tbl as *const bucket_table,
            obj as *const rhash_head,
            unsafe { (*ht).p },
        );
        let mut __v4: *mut bucket_table;
        disable_context_analysis!();
        let mut __v5: *mut bucket_table;
        let mut __v6: *mut bucket_table;
        if !(__native_word__7!()
            || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_565() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v6 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*tbl).future_tbl) as *const *mut bucket_table,
            )
        };
        let __UNIQUE_ID_rcu_564: *mut bucket_table = __v6;
        __v5 = __UNIQUE_ID_rcu_564;
        __v4 = __v5;
        if !::slate_support::opaque_is_null(__v4) {
            bkt = rht_bucket_var(tbl, hash);
        } else {
            bkt = rht_bucket_insert(ht, tbl, hash);
        } // Failure is OK
        if ::slate_support::opaque_is_null(bkt) {
            let mut __v7: *mut bucket_table;
            let mut __v8: *mut bucket_table;
            if !(__native_word__7!()
                || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_567() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v8 = unsafe {
                core::ptr::read_volatile(
                    core::ptr::addr_of_mut!((*tbl).future_tbl)
                        as *const *mut bucket_table,
                )
            };
            let __UNIQUE_ID_rcu_566: *mut bucket_table = __v8;
            RCU_LOCKDEP_WARN!(
                !(lockdep_rht_mutex_is_held(ht) != 0 || rcu_read_lock_any_held() != 0)
            );
            __v7 = __UNIQUE_ID_rcu_566;
            new_tbl = __v7;
            data = ERR_PTR(EAGAIN.wrapping_neg() as i64);
        } else {
            let mut inserted: bool = false;
            flags = rht_lock(tbl, bkt);
            data = rhashtable_lookup_one(ht, bkt, tbl, hash, key, obj);
            new_tbl = rhashtable_insert_one(ht, bkt, tbl, hash, obj, data);
            inserted = !::slate_support::opaque_is_null(data)
                && ::slate_support::opaque_is_null(new_tbl);
            if inserted {
                atomic_inc(unsafe { core::ptr::addr_of_mut!((*ht).nelems) });
            }
            if PTR_ERR(new_tbl as *const ()) != (EEXIST.wrapping_neg() as i64) {
                data = ERR_CAST(new_tbl as *const ());
            }
            rht_unlock(tbl, bkt, flags);
            if inserted
                && rht_grow_above_75(
                    ht as *const rhashtable,
                    tbl as *const bucket_table,
                ) {
                unsafe { irq_work_queue(core::ptr::addr_of_mut!((*ht).run_irq_work)) };
            }
        }
        if IS_ERR_OR_NULL(new_tbl as *const ()) {
            break;
        }
    }
    if PTR_ERR(data as *const ()) == (EAGAIN.wrapping_neg() as i64) {
        let __v12: i32 = rhashtable_insert_rehash(ht, tbl);
        data = ERR_PTR((if __v12 != 0 { __v12 } else { EAGAIN.wrapping_neg() }) as i64);
    }
    data
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rhashtable_insert_slow")]
extern "C" fn rhashtable_insert_slow(
    ht: *mut rhashtable,
    key: *const (),
    obj: *mut rhash_head,
) -> *mut () {
    let mut data: *mut () = core::ptr::null_mut();
    loop {
        rcu_read_lock();
        data = rhashtable_try_insert(ht, key, obj);
        rcu_read_unlock();
        if PTR_ERR(data as *const ()) != (EAGAIN.wrapping_neg() as i64) {
            break;
        }
    }
    data
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rhashtable_insert_slow_568: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable, *const (), *mut rhash_head) -> *mut ()>, *mut ()>(
        Some(rhashtable_insert_slow),
    )
};

// Scan one element forward from prev_key's position in @tbl.
// Returns first rhash_head whose bucket > prev_key's bucket, or the
// element immediately after prev_key inside prev_key's bucket.
// Returns the first element if prev_key is NULL, NULL when @tbl is
// exhausted, or ERR_PTR(-ENOENT) if prev_key is not found in @tbl.
fn __rhashtable_next_in_table(
    ht: *mut rhashtable,
    tbl: *mut bucket_table,
    prev_key: *const (),
) -> *mut rhash_head {
    let mut arg: rhashtable_compare_arg = rhashtable_compare_arg {
        ht: ht,
        key: prev_key,
    };
    let params: rhashtable_params = unsafe { (*ht).p };
    let mut he: *mut rhash_head = core::ptr::null_mut();
    let mut b: u32 = 0;
    let mut found: bool = false;
    if !::slate_support::opaque_is_null(prev_key) {
        b = rht_key_hashfn(ht, tbl as *const bucket_table, prev_key, params);
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        he = rht_ptr_rcu(rht_bucket(tbl as *const bucket_table, b));
        while !rht_is_a_nulls(he as *const rhash_head) {
            '__slate_continue_0: {
                let r#match: bool = (if params.obj_cmpfn != None {
                    ((unsafe {
                        params.obj_cmpfn
                            .unwrap()(
                            core::ptr::addr_of_mut!(arg),
                            rht_obj(ht as *const rhashtable, he as *const rhash_head)
                                as *const (),
                        )
                    }) == 0) as i32
                } else {
                    (rhashtable_compare(
                        core::ptr::addr_of_mut!(arg),
                        rht_obj(ht as *const rhashtable, he as *const rhash_head)
                            as *const (),
                    ) == 0) as i32
                }) != 0;
                if found {
                    if r#match {
                        break '__slate_continue_0;
                    }
                    return he;
                }
                if r#match {
                    found = true;
                }
            }
            let mut __v1: *mut rhash_head;
            let mut __v3: *mut rhash_head;
            if !(__native_word__8!()
                || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_570() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v3 = unsafe {
                core::ptr::read_volatile(
                    core::ptr::addr_of_mut!((*he).next) as *const *mut rhash_head,
                )
            };
            let __v2: *mut rhash_head = __v3;
            RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_any_held() != 0));
            __v1 = __v2;
            he = __v1;
        }
        if !found {
            return ERR_PTR(ENOENT.wrapping_neg() as i64) as *mut rhash_head;
        }
        b = b.wrapping_add(1);
    }
    while b < unsafe { (*tbl).size } {
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        he = rht_ptr_rcu(rht_bucket(tbl as *const bucket_table, b));
        while !rht_is_a_nulls(he as *const rhash_head) {
            return he;
            let mut __v7: *mut rhash_head;
            let mut __v9: *mut rhash_head;
            if !(__native_word__8!()
                || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_572() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v9 = unsafe {
                core::ptr::read_volatile(
                    core::ptr::addr_of_mut!((*he).next) as *const *mut rhash_head,
                )
            };
            let __v8: *mut rhash_head = __v9;
            RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_any_held() != 0));
            __v7 = __v8;
            he = __v7;
        }
        b = b.wrapping_add(1);
    }
    core::ptr::null_mut::<rhash_head>()
}

// rhashtable_next_key - return next element after a given key
// @ht:		hash table
// @prev_key:	pointer to previous key, or NULL for the first element
//
// WARNING: this walk is highly unstable. Unlike rhashtable_walk_*(),
// it cannot detect a concurrent resize or rehash, so a full iteration
// is NOT guaranteed to terminate under adversarial or sustained
// rehashing. Callers MUST tolerate skipped and duplicated elements and
// SHOULD bound their loop externally.
//
// Returns the next element in best-effort iteration order, walking the
// @tbl chain (including any future_tbl in flight). Caller must hold RCU.
//
// Pass @prev_key == NULL to obtain the first element. To iterate, set
// @prev_key to the key of the previously returned element on each call,
// and stop when NULL is returned.
//
// Best-effort semantics:
//   - Across the tbl->future_tbl chain, an element being migrated may
//     transiently appear in both tables and be observed twice.
//   - Concurrent inserts may or may not be observed.
//   - Termination of a full iteration loop is NOT guaranteed under
//     adversarial continuous rehash; callers MUST tolerate skips and
//     repeats and SHOULD bound their loop externally.
//   - Behavior on tables that contain duplicate keys is undefined:
//     duplicates may be skipped, repeated, or trap the walk in a
//     cycle. Callers requiring duplicate-key iteration must use
//     rhashtable_walk_*() instead.
//   - rhltable instances are not supported and return
//     ERR_PTR(-EOPNOTSUPP).
//   - If prev_key was concurrently deleted and is not present in any
//     in-flight table, returns ERR_PTR(-ENOENT).
//
// Returns entry of the next element, or NULL when iteration is exhausted,
// or ERR_PTR(-ENOENT) if prev_key is not found, or
// ERR_PTR(-EOPNOTSUPP) if @ht is an rhltable.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rhashtable_next_key_577: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable, *const ()) -> *mut ()>, *mut ()>(
        Some(rhashtable_next_key),
    )
};

/// rhashtable_walk_enter - Initialise an iterator
/// @ht:		Table to walk over
/// @iter:	Hash table Iterator
///
/// This function prepares a hash table walk.
///
/// Note that if you restart a walk after rhashtable_walk_stop you
/// may see the same object twice.  Also, you may miss objects if
/// there are removals in between rhashtable_walk_stop and the next
/// call to rhashtable_walk_start.
///
/// For a completely stable walk you should construct your own data
/// structure outside the hash table.
///
/// This function may be called from any process context, including
/// non-preemptible context, but cannot be called from softirq or
/// hardirq context.
///
/// You must call rhashtable_walk_exit after this function returns.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rhashtable_walk_enter")]
extern "C" fn rhashtable_walk_enter(ht: *mut rhashtable, iter: *mut rhashtable_iter) {
    unsafe {
        (*iter).ht = ht;
        (*iter).p = core::ptr::null_mut::<rhash_head>();
        (*iter).slot = 0;
        (*iter).skip = 0;
        (*iter).end_of_table = false;
    }
    spin_lock(unsafe { core::ptr::addr_of_mut!((*ht).lock) });
    let mut __v0: *mut bucket_table;
    RCU_LOCKDEP_WARN!(
        !((unsafe { lockdep_is_held(core::ptr::addr_of_mut!((*ht).lock) as *const ()) })
            != 0)
    );
    __v0 = unsafe { (*ht).tbl };
    unsafe {
        (*iter).walker.tbl = __v0;
    }
    unsafe {
        list_add(
            core::ptr::addr_of_mut!((*iter).walker.list),
            core::ptr::addr_of_mut!((*(*iter).walker.tbl).walkers),
        )
    };
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*ht).lock) });
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rhashtable_walk_enter_578: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable, *mut rhashtable_iter)>, *mut ()>(
        Some(rhashtable_walk_enter),
    )
};

/// rhashtable_walk_exit - Free an iterator
/// @iter:	Hash table Iterator
///
/// This function frees resources allocated by rhashtable_walk_enter.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rhashtable_walk_exit")]
extern "C" fn rhashtable_walk_exit(iter: *mut rhashtable_iter) {
    spin_lock(unsafe { core::ptr::addr_of_mut!((*(*iter).ht).lock) });
    if !::slate_support::opaque_is_null(unsafe { (*iter).walker.tbl }) {
        list_del(unsafe { core::ptr::addr_of_mut!((*iter).walker.list) });
    }
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*(*iter).ht).lock) });
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rhashtable_walk_exit_579: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable_iter)>, *mut ()>(
        Some(rhashtable_walk_exit),
    )
};

// rhashtable_walk_start_check - Start a hash table walk
// @iter:	Hash table iterator
//
// Start a hash table walk at the current iterator position.  Note that we take
// the RCU lock in all cases including when we return an error.  So you must
// always call rhashtable_walk_stop to clean up.
//
// Returns zero if successful.
//
// Returns -EAGAIN if resize event occurred.  Note that the iterator
// will rewind back to the beginning and you may use it immediately
// by calling rhashtable_walk_next.
//
// rhashtable_walk_start is defined as an inline variant that returns
// void. This is preferred in cases where the caller would ignore
// resize events and always continue.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rhashtable_walk_start_check_588: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable_iter) -> i32>, *mut ()>(
        Some(rhashtable_walk_start_check),
    )
};

// __rhashtable_walk_find_next - Find the next element in a table (or the first
// one in case of a new walk).
//
// @iter:	Hash table iterator
//
// Returns the found object or NULL when the end of the table is reached.
//
// Returns -EAGAIN if resize event occurred.
fn __rhashtable_walk_find_next(iter: *mut rhashtable_iter) -> *mut () {
    let tbl: *mut bucket_table = unsafe { (*iter).walker.tbl };
    let mut list: *mut rhlist_head = unsafe { (*iter).list };
    let ht: *mut rhashtable = unsafe { (*iter).ht };
    let mut p: *mut rhash_head = unsafe { (*iter).p };
    let rhlist: bool = unsafe { (*ht).rhlist };
    if ::slate_support::opaque_is_null(tbl) {
        return core::ptr::null_mut::<()>();
    }
    while unsafe { (*iter).slot < (*tbl).size } {
        let mut skip: i32 = unsafe { (*iter).skip as i32 };
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        p = rht_ptr_rcu(rht_bucket(tbl as *const bucket_table, unsafe { (*iter).slot }));
        '__slate_break_1: while !rht_is_a_nulls(p as *const rhash_head) {
            if rhlist {
                list = container_of!(p, rhlist_head);
                loop {
                    if skip == 0 {
                        break '__slate_break_1;
                    }
                    skip = skip.wrapping_sub(1);
                    let mut __v2: *mut rhlist_head;
                    let mut __v3: *mut rhlist_head;
                    if !(__native_word__13!()
                        || ((const { core::mem::size_of::<*mut rhlist_head>() }) as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_592() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    __v3 = unsafe {
                        core::ptr::read_volatile(
                            core::ptr::addr_of_mut!((*list).next)
                                as *const *mut rhlist_head,
                        )
                    };
                    let __UNIQUE_ID_rcu_591: *mut rhlist_head = __v3;
                    RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
                    __v2 = __UNIQUE_ID_rcu_591;
                    list = __v2;
                    if ::slate_support::opaque_is_null(list) {
                        break;
                    }
                }
            } else {
                if skip == 0 {
                    break '__slate_break_1;
                }
                skip = skip.wrapping_sub(1);
            }
            let mut __v7: *mut rhash_head;
            let mut __v9: *mut rhash_head;
            if !(__native_word__8!()
                || ((const { core::mem::size_of::<*mut rhash_head>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_590() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v9 = unsafe {
                core::ptr::read_volatile(
                    core::ptr::addr_of_mut!((*p).next) as *const *mut rhash_head,
                )
            };
            let __v8: *mut rhash_head = __v9;
            RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_any_held() != 0));
            __v7 = __v8;
            p = __v7;
        }
        if !rht_is_a_nulls(p as *const rhash_head) {
            unsafe {
                (*iter).skip = (*iter).skip.wrapping_add(1);
                (*iter).p = p;
                (*iter).list = list;
            }
            return rht_obj(
                ht as *const rhashtable,
                (if rhlist {
                    unsafe { core::ptr::addr_of_mut!((*list).rhead) }
                } else {
                    p
                }) as *const rhash_head,
            );
        }
        unsafe {
            (*iter).skip = 0;
            (*iter).slot = (*iter).slot.wrapping_add(1);
        }
    }
    unsafe {
        (*iter).p = core::ptr::null_mut::<rhash_head>();
    }
    // Ensure we see any new tables.
    kcsan_rmb!();
    kcsan_rmb!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    let mut __v13: *mut bucket_table;
    let mut __v14: *mut bucket_table;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut bucket_table>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_594() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v14 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*tbl).future_tbl) as *const *mut bucket_table,
        )
    };
    let __UNIQUE_ID_rcu_593: *mut bucket_table = __v14;
    RCU_LOCKDEP_WARN!(
        !(lockdep_rht_mutex_is_held(ht) != 0 || rcu_read_lock_any_held() != 0)
    );
    __v13 = __UNIQUE_ID_rcu_593;
    unsafe {
        (*iter).walker.tbl = __v13;
    }
    if !::slate_support::opaque_is_null(unsafe { (*iter).walker.tbl }) {
        unsafe {
            (*iter).slot = 0;
            (*iter).skip = 0;
        }
        return ERR_PTR(EAGAIN.wrapping_neg() as i64);
    } else {
        unsafe {
            (*iter).end_of_table = true;
        }
    }
    core::ptr::null_mut::<()>()
}

// rhashtable_walk_next - Return the next object and advance the iterator
// @iter:	Hash table iterator
//
// Note that you must call rhashtable_walk_stop when you are finished
// with the walk.
//
// Returns the next object or NULL when the end of the table is reached.
//
// Returns -EAGAIN if resize event occurred.  Note that the iterator
// will rewind back to the beginning and you may continue to use it.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rhashtable_walk_next_599: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable_iter) -> *mut ()>, *mut ()>(
        Some(rhashtable_walk_next),
    )
};

/// rhashtable_walk_peek - Return the next object but don't advance the iterator
/// @iter:	Hash table iterator
///
/// Returns the next object or NULL when the end of the table is reached.
///
/// Returns -EAGAIN if resize event occurred.  Note that the iterator
/// will rewind back to the beginning and you may continue to use it.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rhashtable_walk_peek")]
extern "C" fn rhashtable_walk_peek(iter: *mut rhashtable_iter) -> *mut () {
    let list: *mut rhlist_head = unsafe { (*iter).list };
    let ht: *mut rhashtable = unsafe { (*iter).ht };
    let p: *mut rhash_head = unsafe { (*iter).p };
    if !::slate_support::opaque_is_null(p) {
        return rht_obj(
            ht as *const rhashtable,
            unsafe {
                (if (*ht).rhlist { core::ptr::addr_of_mut!((*list).rhead) } else { p })
                    as *const rhash_head
            },
        );
    }
    // No object found in current iter, find next one in the table.
    if (unsafe { (*iter).skip }) != 0 {
        // A nonzero skip value points to the next entry in the table
        // beyond that last one that was found. Decrement skip so
        // we find the current value. __rhashtable_walk_find_next
        // will restore the original value of skip assuming that
        // the table hasn't changed.
        unsafe {
            (*iter).skip = (*iter).skip.wrapping_sub(1);
        }
    }
    __rhashtable_walk_find_next(iter)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rhashtable_walk_peek_600: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable_iter) -> *mut ()>, *mut ()>(
        Some(rhashtable_walk_peek),
    )
};

/// rhashtable_walk_stop - Finish a hash table walk
/// @iter:	Hash table iterator
///
/// Finish a hash table walk.  Does not reset the iterator to the start of the
/// hash table.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rhashtable_walk_stop")]
extern "C" fn rhashtable_walk_stop(iter: *mut rhashtable_iter) {
    let mut ht: *mut rhashtable = core::ptr::null_mut();
    let tbl: *mut bucket_table = unsafe { (*iter).walker.tbl };
    if !::slate_support::opaque_is_null(tbl) {
        ht = unsafe { (*iter).ht };
        spin_lock(unsafe { core::ptr::addr_of_mut!((*ht).lock) });
        if rcu_head_after_call_rcu(
            unsafe { core::ptr::addr_of_mut!((*tbl).rcu) },
            Some(bucket_table_free_rcu),
        ) {
            unsafe {
                (*iter).walker.tbl = core::ptr::null_mut::<bucket_table>();
            }
        } else {
            unsafe {
                list_add(
                    core::ptr::addr_of_mut!((*iter).walker.list),
                    core::ptr::addr_of_mut!((*tbl).walkers),
                )
            };
        } // This bucket table is being freed, don't re-link it.
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*ht).lock) });
    }
    rcu_read_unlock();
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rhashtable_walk_stop_601: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable_iter)>, *mut ()>(
        Some(rhashtable_walk_stop),
    )
};

fn rounded_hashtable_size(params: *const rhashtable_params) -> u64 {
    let retsize: u64 = if (unsafe { (*params).nelem_hint }) != 0 {
        let mut __v0: u64;
        let __UNIQUE_ID_x__602: u64 = roundup_pow_of_two__2!(
            (unsafe { ((*params).nelem_hint as i32).wrapping_mul(4) }) / 3
        );
        let __UNIQUE_ID_y__603: u64 = unsafe { (*params).min_size as u64 };
        if __types_ok!(__UNIQUE_ID_x__602, __UNIQUE_ID_y__603) == 0 {
            unsafe { __compiletime_assert_604() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__602 > __UNIQUE_ID_y__603 {
            __UNIQUE_ID_x__602
        } else {
            __UNIQUE_ID_y__603
        };
        __v0
    } else {
        let mut __v1: u64;
        let __UNIQUE_ID_x__605: u64 = HASH_DEFAULT_SIZE;
        let __UNIQUE_ID_y__606: u64 = unsafe { (*params).min_size as u64 };
        if __types_ok!(__UNIQUE_ID_x__605, __UNIQUE_ID_y__606) == 0 {
            unsafe { __compiletime_assert_607() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = if __UNIQUE_ID_x__605 > __UNIQUE_ID_y__606 {
            __UNIQUE_ID_x__605
        } else {
            __UNIQUE_ID_y__606
        };
        __v1
    };
    retsize
}

#[unsafe(link_section = ".text.slate_distinct.rhashtable.rhashtable_jhash2")]
extern "C" fn rhashtable_jhash2(key: *const (), length: u32, seed: u32) -> u32 {
    jhash2(key as *const u32, length, seed)
}

// rhashtable_init - initialize a new hash table
// @ht:		hash table to be initialized
// @params:	configuration parameters
//
// Initializes a new hash table based on the provided configuration
// parameters. A table can be configured either with a variable or
// fixed length key:
//
// Configuration Example 1: Fixed length keys
// struct test_obj {
// 	int			key;
// 	void *			my_member;
// 	struct rhash_head	node;
// };
//
// struct rhashtable_params params = {
// 	.head_offset = offsetof(struct test_obj, node),
// 	.key_offset = offsetof(struct test_obj, key),
// 	.key_len = sizeof(int),
// 	.hashfn = jhash,
// };
//
// Configuration Example 2: Variable length keys
// struct test_obj {
// 	[...]
// 	struct rhash_head	node;
// };
//
// u32 my_hash_fn(const void *data, u32 len, u32 seed)
// {
// 	struct test_obj *obj = data;
//
// 	return [... hash ...];
// }
//
// struct rhashtable_params params = {
// 	.head_offset = offsetof(struct test_obj, node),
// 	.hashfn = jhash,
// 	.obj_hashfn = my_hash_fn,
// };
static mut __key__1224: lock_class_key = lock_class_key::ZERO;

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___rhashtable_init_noprof_613: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable, *const rhashtable_params, *mut lock_class_key) -> i32>, *mut ()>(
        Some(__rhashtable_init_noprof),
    )
};

/// rhltable_init - initialize a new hash list table
/// @hlt:	hash list table to be initialized
/// @params:	configuration parameters
///
/// Initializes a new hash list table.
///
/// See documentation for rhashtable_init.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.__rhltable_init_noprof")]
extern "C" fn __rhltable_init_noprof(
    hlt: *mut rhltable,
    params: *const rhashtable_params,
    key: *mut lock_class_key,
) -> i32 {
    let mut err: i32 = 0;
    err = __rhashtable_init_noprof(
        unsafe { core::ptr::addr_of_mut!((*hlt).ht) },
        params,
        key,
    );
    unsafe {
        (*hlt).ht.rhlist = true;
    }
    err
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___rhltable_init_noprof_614: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhltable, *const rhashtable_params, *mut lock_class_key) -> i32>, *mut ()>(
        Some(__rhltable_init_noprof),
    )
};

fn rhashtable_free_one(
    ht: *mut rhashtable,
    mut obj: *mut rhash_head,
    free_fn: Option<unsafe extern "C" fn(*mut (), *mut ())>,
    arg: *mut (),
) {
    let mut list: *mut rhlist_head = core::ptr::null_mut();
    if !unsafe { (*ht).rhlist } {
        unsafe {
            free_fn
                .unwrap()(
                rht_obj(ht as *const rhashtable, obj as *const rhash_head),
                arg,
            )
        };
        return;
    }
    list = container_of!(obj, rhlist_head);
    loop {
        obj = unsafe { core::ptr::addr_of_mut!((*list).rhead) };
        let mut __v1: *mut rhlist_head;
        let mut __v2: *mut rhlist_head;
        if !(__native_word__13!()
            || ((const { core::mem::size_of::<*mut rhlist_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_616() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*list).next) as *const *mut rhlist_head,
            )
        };
        let __UNIQUE_ID_rcu_615: *mut rhlist_head = __v2;
        __v1 = __UNIQUE_ID_rcu_615;
        list = __v1;
        unsafe {
            free_fn
                .unwrap()(
                rht_obj(ht as *const rhashtable, obj as *const rhash_head),
                arg,
            )
        };
        if ::slate_support::opaque_is_null(list) {
            break;
        }
    }
}

// rhashtable_free_and_destroy - free elements and destroy hash table
// @ht:		the hash table to destroy
// @free_fn:	callback to release resources of element
// @arg:	pointer passed to free_fn
//
// Stops an eventual async resize. If defined, invokes free_fn for each
// element to releasal resources. Please note that RCU protected
// readers may still be accessing the elements. Releasing of resources
// must occur in a compatible manner. Then frees the bucket array.
//
// This function will eventually sleep to wait for an async resize
// to complete. The caller is responsible that no further write operations
// occurs in parallel.
//
// After cancel_work_sync() has returned, the deferred rehash worker is
// quiesced and, per the contract above, no other concurrent access to the
// rhashtable is possible. The tables are therefore owned exclusively by
// this function and can be walked without ht->mutex held.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rhashtable_free_and_destroy_625: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable, Option<unsafe extern "C" fn(*mut (), *mut ())>, *mut ())>, *mut ()>(
        Some(rhashtable_free_and_destroy),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rhashtable_destroy")]
extern "C" fn rhashtable_destroy(ht: *mut rhashtable) {
    rhashtable_free_and_destroy(ht, None, core::ptr::null_mut::<()>());
    return;
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rhashtable_destroy_626: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable)>, *mut ()>(
        Some(rhashtable_destroy),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___rht_bucket_nested_631: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const bucket_table, u32) -> *mut *mut rhash_lock_head>, *mut ()>(
        Some(__rht_bucket_nested),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rht_bucket_nested")]
extern "C" fn rht_bucket_nested(
    tbl: *const bucket_table,
    hash: u32,
) -> *mut *mut rhash_lock_head {
    if ::slate_support::opaque_is_null(unsafe { rhnull }) {
        unsafe {
            INIT_RHT_NULLS_HEAD!(rhnull);
        }
    }
    let __v0: *mut *mut rhash_lock_head = __rht_bucket_nested(tbl, hash);
    if !::slate_support::opaque_is_null(__v0) {
        __v0
    } else {
        core::ptr::addr_of_mut!(rhnull)
    }
}

static mut rhnull: *mut rhash_lock_head = unsafe { core::mem::zeroed() };

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rht_bucket_nested_632: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const bucket_table, u32) -> *mut *mut rhash_lock_head>, *mut ()>(
        Some(rht_bucket_nested),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.rhashtable.rht_bucket_nested_insert")]
extern "C" fn rht_bucket_nested_insert(
    ht: *mut rhashtable,
    tbl: *mut bucket_table,
    mut hash: u32,
) -> *mut *mut rhash_lock_head {
    let shift: u32 = PAGE_SHIFT
        .wrapping_sub(ilog2__4!(core::mem::size_of::<*mut ()>() as u64)) as u32;
    let mut index: u32 = hash
        & ((1i32 << unsafe { (*tbl).nest }).wrapping_sub(1) as u32);
    let mut size: u32 = unsafe { (*tbl).size >> (*tbl).nest };
    let mut ntbl: *mut nested_table = core::ptr::null_mut();
    ntbl = nested_table_top(tbl as *const bucket_table);
    hash >>= unsafe { (*tbl).nest };
    ntbl = nested_table_alloc(
        ht,
        unsafe {
            core::ptr::addr_of_mut!((*ntbl.wrapping_offset(index as isize)).table)
        },
        size <= ((1i32 << shift) as u32),
    );
    while !::slate_support::opaque_is_null(ntbl) && size > ((1i32 << shift) as u32) {
        index = hash & ((1i32 << shift).wrapping_sub(1) as u32);
        size >>= shift;
        hash >>= shift;
        ntbl = nested_table_alloc(
            ht,
            unsafe {
                core::ptr::addr_of_mut!((*ntbl.wrapping_offset(index as isize)).table)
            },
            size <= ((1i32 << shift) as u32),
        );
    }
    if ::slate_support::opaque_is_null(ntbl) {
        return core::ptr::null_mut::<*mut rhash_lock_head>();
    }
    unsafe { core::ptr::addr_of_mut!((*ntbl.wrapping_offset(hash as isize)).bucket) }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rht_bucket_nested_insert_633: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut rhashtable, *mut bucket_table, u32) -> *mut *mut rhash_lock_head>, *mut ()>(
        Some(rht_bucket_nested_insert),
    )
};

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_rcu_head_after_call_rcu_1: [u8; 1] = *b"\0";

static __slate_asm_string_rcu_head_after_call_rcu_2: [u8; 54] = *b"/home/takashi/c-corpus/linux/include/linux/rcupdate.h\0";
