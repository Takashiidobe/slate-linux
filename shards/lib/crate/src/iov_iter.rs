
//! SPDX-License-Identifier: GPL-2.0-only
//! SPDX-License-Identifier: GPL-2.0
//! SPDX-License-Identifier: GPL-2.0
//! context_unsafe() - disable context checking for contained code
//!
//! Disables context checking for contained statements or expression.
//!
//! .. code-block:: c
//!
//! 	struct some_data {
//! 		spinlock_t lock;
//! 		int counter __guarded_by(&lock);
//! 	};
//!
//! 	int foo(struct some_data *d)
//! 	{
//! 		// ...
//! 		// other code that is still checked ...
//! 		// ...
//! 		return context_unsafe(d->counter);
//! 	}
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
//! SPDX-License-Identifier: GPL-2.0-only
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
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
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
//! LLVM integrated assembler cam merge adjacent string literals (like
//! C and GNU-as) passed to '.ascii', but not to '.asciz' and chokes on:
//!
//!   .asciz "MODULE_" "kvm" ;
//! This looks more complex than it should be. But we need to
//! get the type for the ~ right in round_down (it needs to be
//! as wide as the result!), and we want to evaluate the macro
//! arguments just once each.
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
//! Internal kernel timer frequency
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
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
//! Begin/end of an instrumentation safe region
//! __ADDRESSABLE() is used to ensure the key symbol doesn't get stripped from
//! the symbol table so that objtool can reference it when it generates the
//! .static_call_sites section.
//! inhibit tail-call optimization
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
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! issue num suppressed message on exit
//! strlen("ratelimit") + 1
//! label
//! Bit size and mask of CPU number stored in the per CPU data (and TSC_AUX)
//! This counts to 15. Any more, it will return 16th argument.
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
//! Defines x86 CPU feature bits
//! Ensure that leaf 0x2 cache and TLB type values do not intersect,
//! since they share the same type field at struct cpuid_0x2_table.
//! Check at compile time that something is of a particular type.
//! Always evaluates to 1 so you may use it easily in comparisons.
//! Prevent speculative execution past this barrier.
//! const_*() definitions provide good compile-time optimizations when
//! the passed arguments can be resolved at compile time.
//! We do the locked ops that don't return the old value as
//! a mask operation on a byte.
//! Compile time versions of __arch_hweightN()
//! writeable
//! Operation not permitted
//! Value too large for defined data type
//! restart by calling sys_restart_syscall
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
//! An exchange-type operation, which takes a value and a pointer, and
//! returns the old value.
//! @a is a power of 2 value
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
//! container_of - cast a member of a structure out to the containing structure
//! @ptr:	the pointer to the member.
//! @type:	the type of the container struct this is embedded in.
//! @member:	the name of the member within the struct.
//!
//! WARNING: any const qualifier of @ptr is lost.
//! Do not use container_of() in new code.
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! list_entry - get the struct for this entry
//! @ptr:	the &struct list_head pointer.
//! @type:	the type of the struct this is embedded in.
//! @member:	the name of the list_head within the struct.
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
//! Instruction encoding provided for binutils backwards compatibility.
//! Defines VMX CPU feature bits
//! This is the default CPU features testing macro to use in code.
//!
//! It is for detection of features which need kernel infrastructure to be
//! used.  It may *not* directly test the CPU itself.  Use the cpu_has() family
//! if you want true runtime testing of CPU features, like in hypervisor code
//! where you are supporting a possible guest feature where host support for it
//! is not relevant.
//! We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
//! signal pending
//! SCHED_ISO: reserved but not implemented yet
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
//! Instruction opcode for WRMSRNS supported in binutils >= 2.40
//! wait_queue_entry::flags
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
//! __MAX_NR_ZONES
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
//! Values for SRCU Tree srcu_data ->srcu_reader_flavor, but also used by rcutorture.
//! Suits me
//! percpu_counter batch for local add or sub
//! local_lock_init - Runtime initialize a lock instance
//! @lock:	The lock variable
//! We do arithmetic on the LRU lists in various places in the code,
//! so it is important to keep the active lists LRU_ACTIVE higher in
//! the array than the corresponding inactive lists, and to keep
//! the *_FILE lists LRU_FILE higher than the corresponding _ANON lists.
//!
//! This has to be kept in sync with the statistics in zone_stat_item
//! above and the descriptions in vmstat_text in mm/vmstat.c
//! Helper macro to avoid gfp flags if they are the default one
//! return the ->next pointer of a list_head in an rcu safe
//! way, we must not access it directly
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
//! return the first ptr or next element in an RCU protected list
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
//! Keep unconverted code working
//! used to be O_SYNC, see below
//! Valid hint values for F_{GET,SET}_RW_HINT. 0 is "not set", or can be
//! used to clear any hints previously set.
//! Gives us 8 prio classes with 13-bits of data for each class
//! per-IO O_SYNC
//! File supports atomic writes
//! Must be a compile-time constant, so implement it as a macro
//! Resource type
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
//! number of env pointers
//! ***DANGEROUS*** don't add guard page
//! max pages in prealloc pool
//! Desired design of maximum size and alignment (see RFC2553)
//! See the comment in asm-generic/io.h about ioremap_np().
//! These macros should be used after a dma_map_sg call has been done
//! to get bus addresses of each of the SG entries and their lengths.
//! You should only work with the number of sg entries dma_map_sg
//! returns, or alternatively stop on the first sg_dma_len(sg) which
//! is 0.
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
// __acquire() - function to acquire context lock exclusively
// @x: context lock instance pointer
//
// No-op function that acquires the given context lock instance @x exclusively.
// __release() - function to release context lock exclusively
// @x: context lock instance pointer
//
// No-op function that releases the given context lock instance @x.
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
// DECLARE_FLEX_ARRAY() - Declare a flexible array usable in a union
//
// @TYPE: The type of each flexible array element
// @NAME: The name of the flexible array member
//
// In order to have a flexible array member in a union or alone in a
// struct, it needs to be wrapped in an anonymous struct with at least 1
// named member, but that member can be empty.
// round_up - round up to next specified power of 2
// @x: the value to round
// @y: multiple to round up to (must be a power of 2)
//
// Rounds @x up to next multiple of @y (which must be a power of 2).
// To perform arbitrary rounding up, use roundup() below.
// round_down - round down to next specified power of 2
// @x: the value to round
// @y: multiple to round down to (must be a power of 2)
//
// Rounds @x down to next multiple of @y (which must be a power of 2).
// To perform arbitrary rounding down, use rounddown() below.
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
// Concatenate two parameters, but allow them to be expanded beforehand.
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
// N 32-bit words worth of info
// N 32-bit bug flags
// "pse" Page Size Extensions
// "tsc" Time Stamp Counter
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
// "fsrm" Fast Short Rep Mov
// "serialize" SERIALIZE instruction
// LFENCE always serializing / synchronizes RDTSC
// BUG word(s)
// "l1tf" CPU is affected by L1 Terminal Fault
// "div0" AMD DIV0 speculation bug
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
// Atomic operations are already serializing on x86
// The following macros are non-atomic versions of their non-underscored
// counterparts.
// Check that the bitops prototypes are sane
// assign_bit - Assign value to a bit in memory
// @nr: the bit to set
// @addr: the address to start counting from
// @value: the value to assign
// No such file or directory
// No such device or address
// Argument list too long
// Try again
// Device or resource busy
// Text file busy
// No space left on device
// Operation not supported on transport endpoint
// Memory page has hardware error
// Operation is not supported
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
// Caller can reclaim
// DOC: Action modifiers
//
// Action modifiers
//
// %__GFP_NOWARN suppresses allocation failure reports.
//
// %__GFP_COMP address compound page metadata.
//
// %__GFP_ZERO returns a zeroed page on success.
//
// %__GFP_ZEROTAGS zeroes memory tags at allocation time. Setting memory tags at
// the same time as zeroing memory (e.g., with __GFP_ZERO) has minimal
// additional performance impact. However, __GFP_ZEROTAGS also zeroes the tags
// even if memory is not getting zeroed at allocation time (e.g.,
// with init_on_free).
//
// %__GFP_SKIP_KASAN makes KASAN skip unpoisoning on page allocation.
// Used for userspace and vmalloc pages; the latter are unpoisoned by
// kasan_unpoison_vmalloc instead. If passed to vmalloc, kasan_unpoison_vmalloc
// is skipped too. For userspace pages, results in poisoning being skipped as
// well, see should_skip_kasan_poison for details. Only effective in HW_TAGS mode.
// Disable lockdep for GFP context tracking
// DOC: Useful GFP flag combinations
//
// Useful GFP flag combinations
//
// Useful GFP flag combinations that are commonly used. It is recommended
// that subsystems start with one of these combinations and then set/clear
// %__GFP_FOO flags as necessary.
//
// %GFP_ATOMIC users can not sleep and need the allocation to succeed. A lower
// watermark is applied to allow access to "atomic reserves".
// The current implementation doesn't support NMI, nor contexts that disable
// preemption under PREEMPT_RT. This includes raw_spin_lock() and plain
// preempt_disable() - see "Memory allocation" in
// Documentation/core-api/real-time/differences.rst for more info.
//
// %GFP_KERNEL is typical for kernel-internal allocations. The caller requires
// %ZONE_NORMAL or a lower zone for direct access but can direct reclaim.
//
// %GFP_KERNEL_ACCOUNT is the same as GFP_KERNEL, except the allocation is
// accounted to the active cgroup context.
//
// %GFP_NOWAIT is for kernel allocations that should not stall for direct
// reclaim, start physical IO or use any filesystem callback.  It is very
// likely to fail to allocate memory, even for very small allocations.
// The same restrictions on calling contexts apply as for %GFP_ATOMIC.
//
// %GFP_NOIO will use direct reclaim to discard clean pages or slab pages
// that do not require the starting of any physical IO.
// Please try to avoid using this flag directly and instead use
// memalloc_noio_{save,restore} to mark the whole scope which cannot
// perform any IO with a short explanation why. All allocation requests
// will inherit GFP_NOIO implicitly.
//
// %GFP_NOFS will use direct reclaim but will not use any filesystem interfaces.
// Please try to avoid using this flag directly and instead use
// memalloc_nofs_{save,restore} to mark the whole scope which cannot/shouldn't
// recurse into the FS layer with a short explanation why. All allocation
// requests will inherit GFP_NOFS implicitly.
//
// %GFP_USER is for userspace allocations that also need to be directly
// accessibly by the kernel or hardware. It is typically used by hardware
// for buffers that are mapped to userspace (e.g. graphics) that hardware
// still must DMA to. cpuset limits are enforced for these allocations.
//
// %GFP_DMA exists for historical reasons and should be avoided where possible.
// The flags indicates that the caller requires that the lowest zone be
// used (%ZONE_DMA or 16M on x86-64). Ideally, this would be removed but
// it would require careful auditing as some users really require it and
// others use the flag to avoid lowmem reserves in %ZONE_DMA and treat the
// lowest zone as a type of emergency reserve.
//
// %GFP_DMA32 is similar to %GFP_DMA except that the caller requires a 32-bit
// address. Note that kmalloc(..., GFP_DMA32) does not return DMA32 memory
// because the DMA32 kmalloc cache array is not implemented.
// (Reason: there is no such user in kernel).
//
// %GFP_HIGHUSER is for userspace allocations that may be mapped to userspace,
// do not need to be directly accessible by the kernel but that cannot
// move once in use. An example may be a hardware allocation that maps
// data directly into userspace but has no addressing limitations.
//
// %GFP_HIGHUSER_MOVABLE is for userspace allocations that the kernel does not
// need direct access to but can use kmap() when access is required. They
// are expected to be movable via page reclaim or page migration. Typically,
// pages on the LRU would also be allocated with %GFP_HIGHUSER_MOVABLE.
//
// %GFP_TRANSHUGE and %GFP_TRANSHUGE_LIGHT are used for THP allocations. They
// are compound allocations that will generally fail quickly if memory is not
// available and will not wake kswapd/kcompactd on failure. The _LIGHT
// version does not attempt reclaim/compaction at all and is by default used
// in page fault path, while the non-light is used by khugepaged.
// min - return minimum of two values of the same or compatible types
// @x: first value
// @y: second value
// max - return maximum of two values of the same or compatible types
// @x: first value
// @y: second value
// umin - return minimum of two non-negative values
//   Signed types are zero extended to match a larger unsigned type.
// @x: first value
// @y: second value
// min3 - return minimum of three values
// @x: first value
// @y: second value
// @z: third value
// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
// list_first_entry - get the first element from a list
// @ptr:	the list head to take the element from.
// @type:	the type of the struct this is embedded in.
// @member:	the name of the list_head within the struct.
//
// Note, that list is expected to be not empty.
// list_next_entry - get the next element in list
// @pos:	the type * to cursor
// @member:	the name of the list_head within the struct.
// list_for_each	-	iterate over a list
// @pos:	the &struct list_head to use as a loop cursor.
// @head:	the head for your list.
// list_entry_is_head - test if the entry points to the head of the list
// @pos:	the type * to cursor
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
// list_for_each_entry	-	iterate over list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
// No static inline type checking - see Subtlety (1) above.
// to_cpumask - convert a NR_CPUS bitmap to a struct cpumask *
// @bitmap: the bitmap
//
// There are a few places where cpumask_var_t isn't appropriate and
// static cpumasks must be used (eg. very early boot), yet we don't
// expose the definition of 'struct cpumask'.
//
// This does the conversion, and can be used as a constant initializer.
// N 32-bit words worth of info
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
// signal notifications exist
// rescheduling necessary
// re-arm the timer
// disable sas during sighandling
// If !LOCKDEP, the value is meaningless
// For trivial one-depth nesting of a lock-class, the following
// global define can be used. (Subsystems with multiple levels
// of nesting should define their own lock-nesting subclasses.)
// Writer mask
// Remapping rwlock architecture specific functions to the corresponding
// queued rwlock functions.
// Always evaluate the 'subclass' argument to avoid that the compiler
// warns about set-but-not-used variables when building with
// CONFIG_DEBUG_LOCK_ALLOC=n and with W=1.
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
// Same as rb_first(), but O(1)
// srcu_read_lock().
// srcu_read_lock_nmisafe().
// 					0x4		// SRCU-lite is no longer with us.
// srcu_read_lock_fast(), also NMI-safe.
// srcu_read_lock_fast_updown().
// Don't call further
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
// GFP_ZONE_BAD is a bitmap for all combinations of __GFP_DMA, __GFP_DMA32
// __GFP_HIGHMEM and __GFP_MOVABLE that are not permitted. One flag per
// entry starting with bit 0. Bit is set if the combination is not
// allowed.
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
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// Resource extended types
// No address assigned yet
// Set the IDR flag and the IDR_FREE tag
// buffer for the variables
// Implementation specific max size
// We overload the LSB of the page pointer to indicate whether it's
// a valid sg entry, or whether it points to the start of a new scatterlist.
// Those low bits are there for everyone! (thanks mason :-)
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

/// BUILD_BUG_ON_INVALID() permits the compiler to check the validity of the
/// expression but avoids the generation of any code, even if that expression
/// has side-effects.
macro_rules! BUILD_BUG_ON_INVALID {
    () => {
        core::mem::size_of::<i64>() as u64;
    };
}

const EFAULT: i32 = 14i32;

const EINVAL: i32 = 22i32;

const EIO: i32 = 5i32;

const ENOMEM: i32 = 12i32;

const FOLIO_BATCH_SIZE: i32 = 31i32;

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

const ITER_ALLOW_P2PDMA: u32 = 0x01i32 as u32;

const ITER_DEST: i32 = 0i32;

/// Maximum size for which we actually use a slab cache
macro_rules! KMALLOC_MAX_CACHE_SIZE {
    () => {
        1u64 << 12i32.wrapping_add(1i32)
    };
}

const KMALLOC_MIN_SIZE: i32 = 1i32 << 3i32;

const KMALLOC_SHIFT_LOW: i32 = 3i32;

macro_rules! MAX_RW_COUNT {
    () => {
        (((!0u32 >> 1i32) as i32) as u64) & !(_AC!() << 12i32).wrapping_sub(1)
    };
}

macro_rules! PAGE_MASK {
    () => {
        !(_AC!() << 12i32).wrapping_sub(1)
    };
}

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

macro_rules! PFN_PHYS {
    ($x:expr) => {
        (($x) as u64) << 12i32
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

const READ: i32 = 0i32;

macro_rules! RELOC_HIDE {
    ($ptr:expr, $off:expr) => {
        (($ptr) as u64).wrapping_add(($off) as u64) as *mut ()
    };
}

const SIZE_MAX: u64 = !(0i32 as u64);

const UIO_MAXIOV: i32 = 1024i32;

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! VM_BUG_ON_FOLIO {
    () => {
        VM_BUG_ON!();
    };
}

macro_rules! VM_BUG_ON_PGFLAGS {
    () => {
        BUILD_BUG_ON_INVALID!();
    };
}

macro_rules! VM_BUG_ON {
    () => {
        BUILD_BUG_ON_INVALID!();
    };
}

const WRITE: i32 = 1i32;

macro_rules! XA_NODE_BUG_ON {
    () => {};
}

macro_rules! _AC {
    () => {
        __AC!()
    };
}

macro_rules! _AC__3 {
    () => {
        __AC__3!()
    };
}

const _BITOPS_LONG_SHIFT: i32 = 6i32;

macro_rules! _UL {
    () => {
        _AC!()
    };
}

macro_rules! __AC__3 {
    () => {
        0xffffffff80000000u64
    };
}

macro_rules! __AC {
    () => {
        1u64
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

macro_rules! __START_KERNEL_map {
    () => {
        _AC__3!()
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

/// __acquire_shared() - function to acquire context lock shared
/// @x: context lock instance pointer
///
/// No-op function that acquires the given context lock instance @x with shared
/// access.
macro_rules! __acquire_shared {
    () => {
        __acquire_shared_ctx_lock!();
    };
}

macro_rules! __acquire_shared_ctx_lock {
    () => {};
}

macro_rules! __chk_user_ptr {
    () => {
        0i32;
    };
}

macro_rules! __cmp_once {
    ($type:ty, $x:expr, $y:expr) => {
        {
            let mut __v: $type;
            let __UNIQUE_ID_x__1: $type = $x;
            let __UNIQUE_ID_y__1: $type = $y;
            __v = if __UNIQUE_ID_x__1 < __UNIQUE_ID_y__1 {
                __UNIQUE_ID_x__1
            } else {
                __UNIQUE_ID_y__1
            };
            __v
        }
    };
}

macro_rules! __cmp_once__5 {
    ($type:ty, $x:expr, $y:expr) => {
        {
            let mut __v: $type;
            let mut __UNIQUE_ID_x__1: $type = 0u64;
            __UNIQUE_ID_x__1 = $x;
            let __UNIQUE_ID_y__1: $type = $y;
            __v = if __UNIQUE_ID_x__1 < __UNIQUE_ID_y__1 {
                __UNIQUE_ID_x__1
            } else {
                __UNIQUE_ID_y__1
            };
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
macro_rules! __native_word {
    () => {
        ((const { core::mem::size_of::<*mut ()>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut ()>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut ()>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut ()>() }) as u64)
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

macro_rules! __or {
    () => {
        ___or!()
    };
}

macro_rules! __pa {
    ($x:expr) => {
        __phys_addr!(($x) as u64)
    };
}

macro_rules! __phys_addr {
    ($x:expr) => {
        __phys_addr_nodebug($x)
    };
}

/// __release_shared() - function to release context lock shared
/// @x: context lock instance pointer
///
/// No-op function that releases the given context lock instance @x with shared
/// access.
macro_rules! __release_shared {
    () => {
        __release_shared_ctx_lock!();
    };
}

macro_rules! __release_shared_ctx_lock {
    () => {};
}

/// Are two types/vars the same type (ignoring qualifiers)?
macro_rules! __same_type {
    () => {
        0i32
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
macro_rules! __sign_use__3 {
    ($ux:expr) => {
        if is_signed_type__3!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32.wrapping_mul(((core::mem::size_of::<i32>() as u64) < 4) as i32),
                )
        }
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
macro_rules! __sign_use {
    ($ux:expr) => {
        if is_signed_type__2!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32
                        .wrapping_mul(
                            (((const { core::mem::size_of::<u32>() }) as u64) < 4) as i32,
                        ),
                )
        }
    };
}

macro_rules! __types_ok3__3 {
    ($ux:expr, $uy:expr, $uz:expr) => {
        __sign_use__2!($ux) & __sign_use__2!($uy) & __sign_use__2!($uz)
    };
}

macro_rules! __types_ok__3 {
    ($ux:expr, $uy:expr) => {
        __sign_use__3!($ux) & __sign_use__3!($uy)
    };
}

macro_rules! __types_ok {
    ($ux:expr, $uy:expr) => {
        __sign_use__2!($ux) & __sign_use__2!($uy)
    };
}

macro_rules! __types_ok__2 {
    ($ux:expr, $uy:expr) => {
        __sign_use!($ux) & __sign_use!($uy)
    };
}

macro_rules! __types_ok__5 {
    ($ux:expr, $uy:expr) => {
        __sign_use!($ux) & __sign_use__2!($uy)
    };
}

macro_rules! __uaccess_end {
    () => {
        clac();
    };
}

macro_rules! __va {
    ($x:expr) => {
        (($x) as u64).wrapping_add(unsafe { page_offset_base }) as *mut ()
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

macro_rules! access_ok__3 {
    ($addr:expr, $size:expr) => {
        likely!(__access_ok(($addr) as *const (), ($size) as u64))
    };
}

macro_rules! access_ok {
    ($addr:expr, $size:expr) => {
        likely!(__access_ok(($addr) as *const (), $size))
    };
}

macro_rules! access_ok__2 {
    ($addr:expr, $size:expr) => {
        likely!(__access_ok($addr, $size))
    };
}

macro_rules! alloc_tag_restore {
    () => {};
}

/// Many architecture-specific non-atomic bitops contain inline asm code and due
/// to that the compiler can't optimize them to compile-time expressions or
/// constants. In contrary, generic_*() helpers are defined in pure C and
/// compilers optimize them just well.
/// Therefore, to make `unsigned long foo = 0; __set_bit(BAR, &foo)` effectively
/// equal to `unsigned long foo = BIT(BAR)`, pick the generic C alternative when
/// the arguments can be resolved at compile time. That expression itself is a
/// constant and doesn't bring any functional changes to the rest of cases.
/// The casts to `uintptr_t` are needed to mitigate `-Waddress` warnings when
/// passing a bitmap from .bss or .data (-> `!!addr` is always true).
macro_rules! bitop__3 {
    ($nr:expr, $addr:expr) => {
        {
            let __v: bool = if 1i32 != 0i32 && 0i32 != 0i32 {
                (($addr) as u64) != 0
            } else {
                false
            };
            let __v2: i32 = if __v && 0i32 != 0i32 {
                const_test_bit(($nr) as u64, ($addr) as *const u64) as i32
            } else {
                _test_bit(($nr) as u64, ($addr) as *const u64) as i32
            };
            __v2
        }
    };
}

/// Many architecture-specific non-atomic bitops contain inline asm code and due
/// to that the compiler can't optimize them to compile-time expressions or
/// constants. In contrary, generic_*() helpers are defined in pure C and
/// compilers optimize them just well.
/// Therefore, to make `unsigned long foo = 0; __set_bit(BAR, &foo)` effectively
/// equal to `unsigned long foo = BIT(BAR)`, pick the generic C alternative when
/// the arguments can be resolved at compile time. That expression itself is a
/// constant and doesn't bring any functional changes to the rest of cases.
/// The casts to `uintptr_t` are needed to mitigate `-Waddress` warnings when
/// passing a bitmap from .bss or .data (-> `!!addr` is always true).
macro_rules! bitop__14 {
    ($nr:expr, $addr:expr) => {
        {
            let __v: i32 = if 1i32 != 0i32
                && unsafe { __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0) }
                && (($addr) as u64) != 0
                && unsafe { __slate_intrinsic_f217c4720f04f6db(*$addr) } {
                const_test_bit(($nr) as u64, ($addr) as *const u64) as i32
            } else {
                _test_bit(($nr) as u64, ($addr) as *const u64) as i32
            };
            __v
        }
    };
}

macro_rules! can_do_masked_user_access {
    () => {
        1i32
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

macro_rules! compound_head {
    ($page:expr) => {
        _compound_head(($page) as *const page) as *mut page
    };
}

macro_rules! current_thread_info {
    () => {
        get_current() as *mut thread_info
    };
}

/// data_race - mark an expression as containing intentional data races
///
/// This data_race() macro is useful for situations in which data races
/// should be forgiven.  One example is diagnostic code that accesses
/// shared variables but is not a part of the core synchronization design.
/// For example, if accesses to a given variable are protected by a lock,
/// except for diagnostic code, then the accesses under the lock should
/// be plain C-language accesses and those in the diagnostic code should
/// use data_race().  This way, KCSAN will complain if buggy lockless
/// accesses to that variable are introduced, even if the buggy accesses
/// are protected by READ_ONCE() or WRITE_ONCE().
///
/// This macro *does not* affect normal code generation, but is a hint
/// to tooling that data races here are to be ignored.  If the access must
/// be atomic *and* KCSAN should ignore the access, use both data_race()
/// and READ_ONCE(), for example, data_race(READ_ONCE(x)).
macro_rules! data_race {
    ($expr:expr) => {
        {
            let mut __v: u32;
            __kcsan_disable_current();
            let __v2: u32 = $expr;
            __kcsan_enable_current();
            __v = __v2;
            __v
        }
    };
}

/// folio_page - Return a page from a folio.
/// @folio: The folio.
/// @n: The page number to return.
///
/// @n is relative to the start of the folio.  This function does not
/// check that the page number lies within @folio; the caller is presumed
/// to have a reference to the page.
macro_rules! folio_page {
    ($folio:expr, $n:expr) => {
        unsafe {
            core::ptr::addr_of_mut!((*$folio).__slate_anon_0.page)
                .wrapping_offset(($n) as isize)
        }
    };
}

macro_rules! folio_test_partial_kmap {
    ($f:expr) => {
        folio_test_highmem(($f) as *const folio)
    };
}

/// instrument_get_user() - add instrumentation to get_user()-like macros
/// @to: destination variable, may not be address-taken
///
/// get_user() and friends are fragile, so it may depend on the implementation
/// whether the instrumentation happens before or after the data is copied from
/// the userspace.
macro_rules! instrument_get_user__2 {
    ($to:expr) => {
        let mut __v: u32;
        let mut __tmp: u64 = ($to) as u64;
        kmsan_unpoison_memory(
            core::ptr::addr_of_mut!(__tmp) as *const (),
            core::mem::size_of::<u64>() as u64,
        );
        let __v2: u32 = __tmp as u32;
        $to = __v2;
        __v = __v2;
    };
}

/// instrument_get_user() - add instrumentation to get_user()-like macros
/// @to: destination variable, may not be address-taken
///
/// get_user() and friends are fragile, so it may depend on the implementation
/// whether the instrumentation happens before or after the data is copied from
/// the userspace.
macro_rules! instrument_get_user {
    ($to:expr) => {
        let mut __v: u64;
        let mut __tmp: u64 = ($to) as u64;
        kmsan_unpoison_memory(
            core::ptr::addr_of_mut!(__tmp) as *const (),
            core::mem::size_of::<u64>() as u64,
        );
        let __v2: u64 = __tmp;
        $to = __v2;
        __v = __v2;
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type {
    () => {
        (1i32.wrapping_neg() as u64) < (1i32 as u64)
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type__2 {
    () => {
        (1i32.wrapping_neg() as u32) < (1i32 as u32)
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type__3 {
    () => {
        (1i32.wrapping_neg() as i32) < 1i32
    };
}

macro_rules! iter_iov_addr {
    ($iter:expr) => {
        unsafe {
            ((*iter_iov(($iter) as *const iov_iter)).iov_base as *const u8)
                .wrapping_offset((*$iter).iov_offset as isize) as *mut ()
        }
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

/// kcsan_check_read - check regular read access for races
///
/// @ptr: address of access
/// @size: size of access
macro_rules! kcsan_check_read {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access(($ptr) as *const (), $size, 0i32);
    };
}

/// kcsan_check_write - check regular write access for races
///
/// @ptr: address of access
/// @size: size of access
macro_rules! kcsan_check_write {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access(absolute_pointer!($ptr) as *const (), $size, 1i32 << 0i32);
    };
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

/// min_t - return minimum of two values, using the specified type
/// @type: data type to use
/// @x: first value
/// @y: second value
macro_rules! min_t__4 {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once__5!($type, $x, $y)
    };
}

/// min_t - return minimum of two values, using the specified type
/// @type: data type to use
/// @x: first value
/// @y: second value
macro_rules! min_t {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once!($type, $x, $y)
    };
}

macro_rules! offset_in_folio {
    ($folio:expr, $p:expr) => {
        (($p) as u64) & folio_size(($folio) as *const folio).wrapping_sub(1)
    };
}

macro_rules! offset_in_page {
    ($p:expr) => {
        (($p) as u64) & !(!(_AC!() << 12i32).wrapping_sub(1))
    };
}

macro_rules! page_address {
    ($page:expr) => {
        lowmem_page_address($page)
    };
}

/// page_folio - Converts from page to folio.
/// @p: The page.
///
/// Every page is part of a folio.  This function cannot be called on a
/// NULL pointer.
///
/// Context: No reference, nor lock is required on @page.  If the caller
/// does not hold a reference, this call may race with a folio split, so
/// it should re-check the folio still contains this page after gaining
/// a reference on the folio.
/// Return: The folio which contains this page.
macro_rules! page_folio {
    ($p:expr) => {
        _compound_head(($p) as *const page) as *mut folio
    };
}

macro_rules! page_ref_tracepoint_active {
    () => {
        0i32
    };
}

macro_rules! page_to_virt {
    ($x:expr) => {
        unsafe {
            __va!(
                PFN_PHYS!(
                    ($x.offset_from((vmemmap_base as *mut page) as *const page) as i64)
                        as u64
                )
            )
        }
    };
}

macro_rules! rcu_lock_acquire {
    () => {};
}

macro_rules! rcu_lock_release {
    () => {};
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

macro_rules! test_bit {
    ($nr:expr, $addr:expr) => {
        bitop__3!($nr, $addr)
    };
}

macro_rules! test_bit__9 {
    ($nr:expr, $addr:expr) => {
        bitop__14!($nr, $addr)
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

macro_rules! user_access_begin {
    ($a:expr, $b:expr) => {
        user_access_begin(($a) as *const (), $b)
    };
}

macro_rules! user_access_end {
    () => {
        __uaccess_end!();
    };
}

/// virt_to_page(kaddr) returns a valid pointer if and only if
/// virt_addr_valid(kaddr) returns true.
macro_rules! virt_to_page {
    ($kaddr:expr) => {
        unsafe {
            (vmemmap_base as *mut page)
                .wrapping_offset((__pa!($kaddr) >> 12i32) as isize)
        }
    };
}

unsafe extern "C" {
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut phys_base: u64;
    static mut page_offset_base: u64;
    static mut vmemmap_base: u64;
    static mut sighand_cachep: *mut kmem_cache;
    static mut USER_PTR_MAX: u64;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_0();
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn __memcpy_flushcache(arg0: *mut (), arg1: *const (), arg2: u64);
    fn kmemdup_array(arg0: *const (), arg1: u64, arg2: u64, arg3: u32) -> *mut ();
    fn lockdep_is_held(arg0: *const ()) -> i32;
    fn __rcu_read_lock();
    fn __rcu_read_unlock();
    fn rcu_is_watching() -> bool;
    fn __compiletime_assert_187();
    fn __compiletime_assert_210();
    fn __compiletime_assert_212();
    fn xas_load(arg0: *mut xa_state) -> *mut ();
    fn xas_find(arg0: *mut xa_state, arg1: u64) -> *mut ();
    fn __xas_next(arg0: *mut xa_state) -> *mut ();
    fn copy_to_nontemporal(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn copy_user_flushcache(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn __get_user_bad() -> i32;
    fn copy_mc_to_kernel(arg0: *mut (), arg1: *const (), arg2: u32) -> u64;
    fn copy_mc_to_user(arg0: *mut (), arg1: *const (), arg2: u32) -> u64;
    fn copy_to_user_nofault(arg0: *mut (), arg1: *const (), arg2: u64) -> i64;
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_359();
    fn __compiletime_assert_384();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_390();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kvmalloc_node_noprof(arg0: u64, arg1: u64, arg2: u32, arg3: i32) -> *mut ();
    fn kvfree(arg0: *const ());
    fn vmalloc_to_page(arg0: *const ()) -> *mut page;
    fn is_vmalloc_or_module_addr(arg0: *const ()) -> i32;
    fn unpin_user_page(arg0: *mut page);
    fn get_user_pages_fast(arg0: u64, arg1: i32, arg2: u32, arg3: *mut *mut page) -> i32;
    fn pin_user_pages_fast(arg0: u64, arg1: i32, arg2: u32, arg3: *mut *mut page) -> i32;
    fn __compiletime_assert_523();
    fn __compiletime_assert_526();
    fn fault_in_safe_writeable(arg0: *const u8, arg1: u64) -> u64;
    fn fault_in_readable(arg0: *const u8, arg1: u64) -> u64;
    fn __compiletime_assert_566();
    fn __compiletime_assert_569();
    fn __compiletime_assert_573();
    fn __compiletime_assert_574();
    fn __compiletime_assert_577();
    fn __compiletime_assert_578();
    fn __compiletime_assert_585();
    fn __compiletime_assert_588();
    fn __compiletime_assert_591();
    fn __compiletime_assert_594();
    fn __compiletime_assert_597();
    fn __compiletime_assert_601();
    fn __compiletime_assert_604();
    fn __compiletime_assert_607();
    fn __compiletime_assert_633();
    fn __compiletime_assert_634();
    fn __compiletime_assert_640();
    fn __compiletime_assert_641();
    fn __compiletime_assert_645();
    fn __compiletime_assert_646();
    fn __compiletime_assert_651();
    fn __compiletime_assert_660();
    fn __compiletime_assert_663();
    fn __compiletime_assert_666();
    fn __compiletime_assert_690();
    fn __compiletime_assert_693();
    fn __compiletime_assert_706();
    fn __compiletime_assert_709();
    fn __compiletime_assert_712();
    fn __compiletime_assert_715();
    fn __compiletime_assert_718();
    fn __compiletime_assert_725();
    fn __compiletime_assert_731();
    fn __compiletime_assert_734();
    fn __compiletime_assert_739();
    fn __compiletime_assert_755();
    fn __compiletime_assert_758();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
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

fn __kcsan_enable_current() {}

fn __kcsan_disable_current() {}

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
struct io_bitmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __kernel_timespec {
    tv_sec: i64,
    tv_nsec: i64,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct timespec64 {
    tv_sec: i64,
    tv_nsec: i64,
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

#[inline(always)]
fn __must_check_overflow(overflow: bool) -> bool {
    unlikely!(overflow) != 0
}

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
#[inline(always)]
fn size_mul(factor1: u64, factor2: u64) -> u64 {
    let mut bytes: u64 = 0;
    if check_mul_overflow!(factor1, factor2, core::ptr::addr_of_mut!(bytes)) {
        return SIZE_MAX;
    }
    bytes
}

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
struct module {}

#[repr(C)]
#[derive(Clone, Copy)]
struct qrwlock {
    __slate_anon_0: __SlateRecord_qrwlock_types_h_14,
    wait_lock: qspinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct lock_class_key {}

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

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

#[inline(always)]
fn get_current() -> *mut task_struct {
    if IS_ENABLED!() != 0 {
        let mut __v0: *mut task_struct;
        if true {
            unsafe { __compiletime_assert_0() };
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

fn kmsan_unpoison_memory(address: *const (), size: u64) {}

fn kmsan_copy_to_user(to: *mut (), from: *const (), to_copy: u64, left: u64) {}

#[inline(always)]
fn __phys_addr_nodebug(mut x: u64) -> u64 {
    let y: u64 = x.wrapping_sub(__START_KERNEL_map!());
    // use the carry flag to determine if x was < __START_KERNEL_map
    x = y
        .wrapping_add(
            if x > y {
                unsafe { phys_base }
            } else {
                __START_KERNEL_map!().wrapping_sub(unsafe { page_offset_base })
            },
        );
    x
}

#[repr(C)]
#[derive(Clone, Copy)]
struct range {
    start: u64,
    end: u64,
}

#[inline(always)]
fn const_test_bit(nr: u64, addr: *const u64) -> bool {
    let p: *const u64 = (addr as *const u64).wrapping_offset(BIT_WORD!(nr) as isize);
    let mask: u64 = BIT_MASK!(nr);
    let val: u64 = unsafe { *p };
    val & mask != 0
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

// __ffs - find first set bit in word
// @word: The word to search
//
// Undefined if no bit exists, so code should check against 0 first.
// ffz - find first zero bit in word
// @word: The word to search
//
// Undefined if no zero exists, so code should check against ~0UL first.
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
                    "3: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 3b - ., 3; .popsection\n# {0}",
                    const 3i32,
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
                    "4: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 4b - ., 4; .popsection\n# {0}",
                    const 4i32,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

#[inline(always)]
fn instrument_atomic_read_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_atomic_read_write!(v, size);
    instrument_atomic_check_alignment(v, size);
}

#[inline(always)]
fn instrument_copy_to_user(to: *mut (), from: *const (), n: u64) {
    kasan_check_read(from, n as u32);
    kcsan_check_read!(from, n);
    kmsan_copy_to_user(to, from, n, 0u64);
}

#[inline(always)]
fn instrument_copy_from_user_before(to: *const (), from: *const (), n: u64) {
    kasan_check_write(to, n as u32);
    kcsan_check_write!(to, n);
}

#[inline(always)]
fn instrument_copy_from_user_after(to: *const (), from: *const (), n: u64, left: u64) {
    kmsan_unpoison_memory(to, n.wrapping_sub(left));
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[inline(always)]
fn _test_bit(nr: u64, addr: *const u64) -> bool {
    instrument_atomic_read(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_bit(nr, addr)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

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
// bits_per - calculate the number of bits required for the argument
// @n: parameter
//
// This is constant-capable and can be used for compile time
// initializations, e.g bitfields.
//
// The first few values calculated by this routine:
// bf(0) = 1
// bf(1) = 1
// bf(2) = 2
// bf(3) = 2
// bf(4) = 3
// ... and so on.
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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits107U0,
}

#[inline(always)]
fn ERR_PTR(error: i64) -> *mut () {
    error as *mut ()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mutex_waiter {}

#[inline(always)]
fn PTR_ERR(ptr: *const ()) -> i64 {
    ptr as i64
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

#[inline(always)]
fn IS_ERR(ptr: *const ()) -> bool {
    IS_ERR_VALUE!(ptr as u64) != 0
}

#[inline(always)]
fn arch_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    // Note for KASAN: we deliberately don't use READ_ONCE_NOCHECK() here,
    // it's non-inlined function that increases binary size and stack usage.
    unsafe { __READ_ONCE!((*v).counter) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {}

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
fn raw_atomic_inc(v: *mut __SlateRecord_types_h_188) {
    arch_atomic_inc(v);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

#[inline(always)]
fn atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_read(v)
}

#[inline(always)]
fn atomic_inc(v: *mut __SlateRecord_types_h_188) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_inc(v);
}

#[inline(always)]
fn memcpy_flushcache(dst: *mut (), src: *const (), cnt: u64) {
    if unsafe { __slate_intrinsic_f217c4720f04f6db(cnt) } {
        match cnt {
            4 => {
                unsafe {
                    core::arch::asm!(
                        "movntil {1:e}, ({0:r})",
                        in(reg) dst as *mut u32,
                        in(reg) *(src as *mut u32),
                        options(nostack, att_syntax),
                    );
                }
                return;
            }
            8 => {
                unsafe {
                    core::arch::asm!(
                        "movntiq {1:r}, ({0:r})",
                        in(reg) dst as *mut u64,
                        in(reg) *(src as *mut u64),
                        options(nostack, att_syntax),
                    );
                }
                return;
            }
            16 => {
                unsafe {
                    core::arch::asm!(
                        "movntiq {1:r}, ({0:r})",
                        in(reg) dst as *mut u64,
                        in(reg) *(src as *mut u64),
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "movntiq {1:r}, ({0:r})",
                        in(reg) ((dst as *const u8).wrapping_offset(8 as isize)
                            as *mut ()) as *mut u64,
                        in(reg) *(((src as *const u8).wrapping_offset(8 as isize)
                            as *const ()) as *mut u64),
                        options(nostack, att_syntax),
                    );
                }
                return;
            }
            _ => {}
        }
    }
    unsafe { __memcpy_flushcache(dst, src, cnt) };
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

fn might_fault() {}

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
    __slate_bits_0: __slate_bits::__SlateBits108U0,
    pkru: u32,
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
struct llist_head {
    first: *mut llist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

#[repr(C)]
#[derive(Clone, Copy)]
struct llist_node {
    next: *mut llist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __call_single_node {
    llist: llist_node,
    __slate_anon_1: __SlateRecord_smp_types_h_60,
    src: u16,
    dst: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct alloc_tag_counters {
    bytes: u64,
    calls: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct alloc_tag {
    ct: codetag,
    counters: *mut alloc_tag_counters,
}

fn mem_alloc_profiling_enabled() -> bool {
    false
}

#[repr(C)]
#[derive(Clone, Copy)]
struct optimistic_spin_queue {
    tail: __SlateRecord_types_h_188,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct rwlock {
    raw_lock: qrwlock,
}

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
struct futex_unlock_cs_range {
    start_ip: u64,
    len: u32,
    pop_size32: u32,
}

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
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rb_root {
    rb_node: *mut rb_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rb_root_cached {
    rb_root: rb_root,
    rb_leftmost: *mut rb_node,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct timerqueue_head {
    rb_root: rb_root_cached,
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
struct timer_list {
    entry: hlist_node,
    expires: u64,
    function: Option<unsafe extern "C" fn(*mut timer_list)>,
    flags: u32,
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
struct __SlateRecord_signal_h_23 {
    sig: [u64; 1],
}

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
struct sigpending {
    list: list_head,
    signal: __SlateRecord_signal_h_23,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct k_sigaction {
    sa: sigaction,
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
struct syscall_user_dispatch {
    selector: *mut u8,
    offset: u64,
    len: u64,
    on_dispatch: bool,
}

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
struct arch_tlbflush_unmap_batch {
    cpumask: cpumask,
    unmapped_pages: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seq_file {}

#[repr(C)]
#[derive(Clone, Copy)]
struct page_frag {
    page: *mut page,
    offset: u32,
    size: u32,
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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
struct posix_cputimers {
    bases: [posix_cputimer_base; 3],
    timers_active: u32,
    expiry_active: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_cputimers_work {
    work: callback_head,
    mutex: mutex,
    scheduled: u32,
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
struct rq_flags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq_ids {
    __slate_anon_0: __SlateRecord_rseq_types_h_74,
    node_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
}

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

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct mm_cid_pcpu {
    cid: u32,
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
struct seqlock {
    seqcount: seqcount_spinlock,
    lock: spinlock,
}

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
struct __SlateRecord_uidgid_types_h_7 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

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
struct user_namespace {}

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
struct load_weight {
    weight: u64,
    inv_weight: u32,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct mem_cgroup {}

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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
    __slate_bits_0: __slate_bits::__SlateBits259U0,
    dl_timer: hrtimer,
    inactive_timer: hrtimer,
    rq: *mut rq,
    server_pick_task: Option<unsafe extern "C" fn(*mut sched_dl_entity, *mut rq_flags) -> *mut task_struct>,
    pi_se: *mut sched_dl_entity,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwsem_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe {}

#[repr(C)]
#[derive(Clone, Copy)]
union rcu_special {
    b: __SlateRecord_sched_h_791,
    s: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe_xol_ops {}

// Number of contexts where an event can trigger:
//      task, softirq, hardirq, nmi.
#[repr(C)]
#[derive(Clone, Copy)]
struct wake_q_node {
    next: *mut wake_q_node,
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
    __slate_bits_0: __slate_bits::__SlateBits63U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits63U1,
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
    __slate_bits_2: __slate_bits::__SlateBits63U2,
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

// Per process flags
// I'm a virtual CPU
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
#[repr(C)]
#[derive(Clone, Copy)]
struct sched_cache_time {
    runtime: u64,
    epoch: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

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
struct old_timespec32 {
    tv_sec: i32,
    tv_nsec: i32,
}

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
struct ldt_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct vdso_image {}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_entry {
    flags: u32,
    private: *mut (),
    func: Option<unsafe extern "C" fn(*mut wait_queue_entry, u32, i32, *mut ()) -> i32>,
    entry: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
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
struct kref {
    refcount: refcount_struct,
}

fn rcu_read_lock_held() -> i32 {
    1
}

// Dependency order vs. p above.
// Dependency order vs. p above.
// RCU_INITIALIZER() - statically initialize an RCU-protected global variable
// @v: The value to statically initialize with.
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
#[inline(always)]
fn rcu_read_lock() {
    unsafe { __rcu_read_lock() };
    __acquire_shared!();
    rcu_lock_acquire!();
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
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

fn rcu_read_unlock() {
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
    rcu_lock_release!(); // Keep acq info for rls diags.
    __release_shared!();
    unsafe { __rcu_read_unlock() };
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
struct srcu_ctr {
    srcu_locks: __SlateRecord_types_h_195,
    srcu_unlocks: __SlateRecord_types_h_195,
}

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
union __SlateRecord_xarray_h_1175 {
    private_list: list_head,
    callback_head: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_xarray_h_1180 {
    tags: [[u64; 1]; 3],
    marks: [[u64; 1]; 3],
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
struct kmem_cache {}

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
struct mnt_idmap {}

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
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_701 {
    v: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct mmap_action {
    __slate_anon_0: __SlateRecord_mm_types_h_830,
    r#type: u32,
    error_override: i32,
    __slate_bits_0: __slate_bits::__SlateBits378U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
    rcu: callback_head,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct pidfs_attr {}

// Opaque type representing current mm_struct flag state. Must be accessed via
// mm_flags_xxx() helper functions.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_1169 {
    __mm_flags: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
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
fn compound_info_has_mask() -> bool {
    // Limit mask usage to HugeTLB vmemmap optimization (HVO) where it
    // makes a difference.
    //
    // The approach with mask would work in the wider set of conditions,
    // but it requires validating that struct pages are naturally aligned
    // for all orders up to the MAX_FOLIO_ORDER, which can be tricky.
    if IS_ENABLED__2!() == 0 {
        return false;
    }
    is_power_of_2(core::mem::size_of::<page>() as u64)
}

#[inline(always)]
fn _compound_head(page: *const page) -> u64 {
    let mut __v0: u64;
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_187() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*page).__slate_anon_1.__slate_anon_2.compound_info)
                as *const u64,
        )
    };
    let info: u64 = __v0;
    let mut mask: u64 = 0;
    if !compound_info_has_mask() {
        // Bit 0 encodes PageTail()
        if info & 1 != 0 {
            return info.wrapping_sub(1);
        }
        return page as u64;
    }
    // If compound_info_has_mask() is true the rest of the info encodes
    // the mask that converts the address of the tail page to the head page.
    //
    // No need to clear bit 0 in the mask as 'page' always has it clear.
    //
    // Let's do it in a branchless manner.
    // Non-tail: -1UL, Tail: 0
    mask = (info & 1).wrapping_sub(1);
    // Non-tail: -1UL, Tail: info
    mask |= info;
    (page as u64) & mask
}

fn const_folio_flags(folio: *const folio, n: u32) -> *const u64 {
    let page: *const page = unsafe { core::ptr::addr_of!((*folio).__slate_anon_0.page) };
    VM_BUG_ON_PGFLAGS!();
    VM_BUG_ON_PGFLAGS!();
    unsafe { core::ptr::addr_of!((*page.wrapping_offset(n as isize)).flags.f) }
}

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
fn folio_test_highmem(folio: *const folio) -> bool {
    false
}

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
#[inline(always)]
fn folio_test_head(folio: *const folio) -> bool {
    test_bit!(PG_head as i32, const_folio_flags(folio, 0u32)) != 0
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

fn folio_test_large(folio: *const folio) -> bool {
    folio_test_head(folio)
}

#[inline(always)]
fn folio_test_slab(folio: *const folio) -> bool {
    data_race!(
        (unsafe { (*folio).__slate_anon_0.page.__slate_anon_2.page_type }) >> 24i32
    ) == PGTY_slab
}

#[inline(always)]
fn folio_test_hugetlb(folio: *const folio) -> bool {
    data_race!(
        (unsafe { (*folio).__slate_anon_0.page.__slate_anon_2.page_type }) >> 24i32
    ) == PGTY_hugetlb
}

#[inline(always)]
fn folio_test_large_kmalloc(folio: *const folio) -> bool {
    data_race!(
        (unsafe { (*folio).__slate_anon_0.page.__slate_anon_2.page_type }) >> 24i32
    ) == PGTY_large_kmalloc
}

fn zone_device_pages_have_same_pgmap(a: *const page, b: *const page) -> bool {
    true
}

// Maximum number of zones on a zonelist
// zone_idx() returns 0 for the ZONE_DMA zone, 1 for the ZONE_NORMAL zone, etc.
fn xa_is_value(entry: *const ()) -> bool {
    (entry as u64) & 1 != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
}

fn xa_mk_internal(v: u64) -> *mut () {
    (v << 2i32 | 2) as *mut ()
}

fn xa_to_internal(entry: *const ()) -> u64 {
    (entry as u64) >> 2i32
}

fn xa_is_internal(entry: *const ()) -> bool {
    (entry as u64) & 3 == 2
}

fn xa_is_zero(entry: *const ()) -> bool {
    unlikely!(entry == (xa_mk_internal(257u64) as *const ())) != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xarray {
    xa_lock: spinlock,
    xa_flags: u32,
    xa_head: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xa_node {
    shift: u8,
    offset: u8,
    count: u8,
    nr_values: u8,
    parent: *mut xa_node,
    array: *mut xarray,
    __slate_anon_6: __SlateRecord_xarray_h_1175,
    slots: [*mut (); 64],
    __slate_anon_8: __SlateRecord_xarray_h_1180,
}

fn xa_head(xa: *const xarray) -> *mut () {
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut ()>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_210() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of!((*xa).xa_head) as *const *mut ())
    };
    let __UNIQUE_ID_rcu_209: *mut () = __v1;
    RCU_LOCKDEP_WARN!(
        !((unsafe { lockdep_is_held(core::ptr::addr_of!((*xa).xa_lock) as *const ()) })
            != 0 || rcu_read_lock_held() != 0)
    );
    __v0 = __UNIQUE_ID_rcu_209;
    __v0
}

fn xa_entry(xa: *const xarray, node: *const xa_node, offset: u32) -> *mut () {
    XA_NODE_BUG_ON!();
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut ()>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_212() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            (*node).slots.as_ptr().wrapping_offset(offset as isize) as *const *mut (),
        )
    };
    let __UNIQUE_ID_rcu_211: *mut () = __v1;
    RCU_LOCKDEP_WARN!(
        !((unsafe { lockdep_is_held(core::ptr::addr_of!((*xa).xa_lock) as *const ()) })
            != 0 || rcu_read_lock_held() != 0)
    );
    __v0 = __UNIQUE_ID_rcu_211;
    __v0
}

fn xa_mk_sibling(offset: u32) -> *mut () {
    xa_mk_internal(offset as u64)
}

fn xa_to_sibling(entry: *const ()) -> u64 {
    xa_to_internal(entry)
}

fn xa_is_sibling(entry: *const ()) -> bool {
    let __v0: bool = IS_ENABLED__2!() != 0 && xa_is_internal(entry);
    __v0
        && entry
            < (xa_mk_sibling(
                (1u64 << if IS_ENABLED!() != 0 { 4i32 } else { 6i32 }).wrapping_sub(1)
                    as u32,
            ) as *const ())
}

fn xa_is_retry(entry: *const ()) -> bool {
    unlikely!(entry == (xa_mk_internal(256u64) as *const ())) != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

#[repr(C)]
#[derive(Clone, Copy)]
struct xa_state {
    xa: *mut xarray,
    xa_index: u64,
    xa_shift: u8,
    xa_sibs: u8,
    xa_offset: u8,
    xa_pad: u8,
    xa_node: *mut xa_node,
    xa_alloc: *mut xa_node,
    xa_update: Option<unsafe extern "C" fn(*mut xa_node)>,
    xa_lru: *mut list_lru,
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

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
// XA_STATE() - Declare an XArray operation state.
// @name: Name of this operation state (usually xas).
// @array: Array to operate on.
// @index: Initial index of interest.
//
// Declare and initialise an xa_state on the stack.
fn xas_not_node(node: *mut xa_node) -> bool {
    (node as u64) & 3 != 0 || ::slate_support::opaque_is_null(node)
}

fn xas_reset(xas: *mut xa_state) {
    unsafe {
        (*xas).xa_node = 3u64 as *mut xa_node;
    }
}

fn xas_retry(xas: *mut xa_state, entry: *const ()) -> bool {
    if xa_is_zero(entry) {
        return true;
    }
    if !xa_is_retry(entry) {
        return false;
    }
    xas_reset(xas);
    true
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

fn xas_reload(xas: *mut xa_state) -> *mut () {
    let node: *mut xa_node = unsafe { (*xas).xa_node };
    let mut entry: *mut () = core::ptr::null_mut();
    let mut offset: u8 = 0;
    if ::slate_support::opaque_is_null(node) {
        return xa_head(unsafe { (*xas).xa as *const xarray });
    }
    if IS_ENABLED__2!() != 0 {
        offset = ((unsafe { (*xas).xa_index >> ((*node).shift as i32) })
            & (1u64 << if IS_ENABLED!() != 0 { 4i32 } else { 6i32 }).wrapping_sub(1))
            as u8;
        entry = xa_entry(
            unsafe { (*xas).xa as *const xarray },
            node as *const xa_node,
            offset as u32,
        );
        if !xa_is_sibling(entry as *const ()) {
            return entry;
        }
        offset = xa_to_sibling(entry as *const ()) as u8;
    } else {
        offset = unsafe { (*xas).xa_offset };
    }
    xa_entry(
        unsafe { (*xas).xa as *const xarray },
        node as *const xa_node,
        offset as u32,
    )
}

fn xas_next_entry(xas: *mut xa_state, max: u64) -> *mut () {
    let node: *mut xa_node = unsafe { (*xas).xa_node };
    let mut entry: *mut () = core::ptr::null_mut();
    if unlikely!(
        xas_not_node(node) || (unsafe { (*node).shift }) != 0
            || (unsafe { (*xas).xa_offset as u64 })
                != (unsafe { (*xas).xa_index })
                    & (1u64 << if IS_ENABLED!() != 0 { 4i32 } else { 6i32 })
                        .wrapping_sub(1)
    ) != 0 {
        return unsafe { xas_find(xas, max) };
    }
    loop {
        if unlikely!((unsafe { (*xas).xa_index }) >= max) != 0 {
            return unsafe { xas_find(xas, max) };
        }
        if unlikely!(
            (unsafe { (*xas).xa_offset as u64 })
                == (1u64 << if IS_ENABLED!() != 0 { 4i32 } else { 6i32 }).wrapping_sub(1)
        ) != 0 {
            return unsafe { xas_find(xas, max) };
        }
        entry = unsafe {
            xa_entry(
                (*xas).xa as *const xarray,
                node as *const xa_node,
                ((*xas).xa_offset as i32).wrapping_add(1) as u32,
            )
        };
        if unlikely!(xa_is_internal(entry as *const ())) != 0 {
            return unsafe { xas_find(xas, max) };
        }
        unsafe {
            (*xas).xa_offset = ((*xas).xa_offset as i32).wrapping_add(1) as u8;
            (*xas).xa_index = (*xas).xa_index.wrapping_add(1);
        }
        if !::slate_support::opaque_is_null(entry) {
            break;
        }
    }
    entry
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

// xas_for_each() - Iterate over a range of an XArray.
// @xas: XArray operation state.
// @entry: Entry retrieved from the array.
// @max: Maximum index to retrieve from array.
//
// The loop body will be executed for each entry present in the xarray
// between the current xas position and @max.  @entry will be set to
// the entry retrieved from the xarray.  It is safe to delete entries
// from the array in the loop body.  You should hold either the RCU lock
// or the xa_lock while iterating.  If you need to drop the lock, call
// xas_pause() first.
fn xas_next(xas: *mut xa_state) -> *mut () {
    let node: *mut xa_node = unsafe { (*xas).xa_node };
    if unlikely!(
        xas_not_node(node) || (unsafe { (*node).shift }) != 0
            || (unsafe { (*xas).xa_offset as u64 })
                == (1u64 << if IS_ENABLED!() != 0 { 4i32 } else { 6i32 }).wrapping_sub(1)
    ) != 0 {
        return unsafe { __xas_next(xas) };
    }
    unsafe {
        (*xas).xa_index = (*xas).xa_index.wrapping_add(1);
        (*xas).xa_offset = ((*xas).xa_offset as i32).wrapping_add(1) as u8;
    }
    unsafe {
        xa_entry(
            (*xas).xa as *const xarray,
            node as *const xa_node,
            (*xas).xa_offset as u32,
        )
    }
}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct list_lru_one {
    list: list_head,
    nr_items: i64,
    lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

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
fn should_fail_usercopy() -> bool {
    false
}

#[inline(always)]
fn clac() {
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 9*32+20)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tclac\n775:\n.popsection\n",
            options(nostack, att_syntax),
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

#[inline(always)]
fn stac() {
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 9*32+20)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tstac\n775:\n.popsection\n",
            options(nostack, att_syntax),
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct poll_table_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_info_struct {}

fn mask_user_address(ptr: *const ()) -> *mut () {
    let mut ret: *mut () = core::ptr::null_mut();
    let mut __v0: u64;
    let mut __ret: u64 = 0;
    unsafe {
        core::arch::asm!(
            "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr_USER_PTR_MAX,\"a\"\n\t.long 1b - {2} - .\n.popsection",
            lateout(reg) __ret,
            const 81985529216486895u64,
            const 8u64,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v0 = __ret;
    unsafe {
        core::arch::asm!(
            "cmp {1:r},{0:r}\n\tcmova {1:r},{0:r}",
            inlateout(reg) ptr => ret,
            in(reg) __v0,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    ret
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fsnotify_mark_connector {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_parameter_spec {}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_kattr {}

fn __access_ok(ptr: *const (), size: u64) -> bool {
    if (unsafe { __slate_intrinsic_1cfe0293d0a2af8d(size <= PAGE_SIZE!()) })
        && size <= PAGE_SIZE!() {
        let mut __v0: u64;
        let mut __ret: u64 = 0;
        unsafe {
            core::arch::asm!(
                "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr_USER_PTR_MAX,\"a\"\n\t.long 1b - {2} - .\n.popsection",
                lateout(reg) __ret,
                const 81985529216486895u64,
                const 8u64,
                options(pure, nomem, nostack, att_syntax),
            );
        }
        __v0 = __ret;
        return (((ptr as u64) <= __v0) as i64) != 0;
    } else {
        let sum: u64 = size.wrapping_add(ptr as u64);
        let mut __v1: u64;
        let mut __ret: u64 = 0;
        unsafe {
            core::arch::asm!(
                "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr_USER_PTR_MAX,\"a\"\n\t.long 1b - {2} - .\n.popsection",
                lateout(reg) __ret,
                const 81985529216486895u64,
                const 8u64,
                options(pure, nomem, nostack, att_syntax),
            );
        }
        __v1 = __ret;
        return ((sum <= __v1) as i64) != 0 && sum >= (ptr as u64);
    }
}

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

#[inline(always)]
fn copy_user_generic(mut to: *mut (), mut from: *const (), mut len: u64) -> u64 {
    stac();
    // If CPU has FSRM feature, use 'rep movs'.
    // Otherwise, use rep_movs_alternative.
    unsafe {
        core::arch::asm!(
            "1:\n\t# ALT: oldinstr\n771:\n\trep movsb\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte (((1 << 0) << 16) | ((18*32+ 4)))\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tcall rep_movs_alternative\n775:\n.popsection\n2:\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long (2b) - .\n .long 3 \n .popsection\n",
            inlateout("cx") len => len,
            inlateout("di") to => to,
            inlateout("si") from => from,
            out("ax") _,
            options(att_syntax),
        );
    }
    clac();
    len
}

#[inline(always)]
fn raw_copy_from_user(dst: *mut (), src: *const (), size: u64) -> u64 {
    copy_user_generic(dst, (src as *mut ()) as *const (), size)
}

#[inline(always)]
fn raw_copy_to_user(dst: *mut (), src: *const (), size: u64) -> u64 {
    copy_user_generic(dst, src, size)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

fn copy_from_user_inatomic_nontemporal(
    dst: *mut (),
    mut src: *const (),
    size: u32,
) -> i32 {
    let mut ret: i64 = 0;
    kasan_check_write(dst as *const (), size);
    src = mask_user_address(src) as *const ();
    stac();
    ret = unsafe { copy_to_nontemporal(dst, src, size as u64) as i64 };
    clac();
    ret as i32
}

fn copy_from_user_flushcache(dst: *mut (), src: *const (), size: u64) -> u64 {
    kasan_check_write(dst as *const (), size as u32);
    unsafe { copy_user_flushcache(dst, src, size) }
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

#[inline(always)]
fn __clear_user(mut addr: *mut (), mut size: u64) -> u64 {
    might_fault();
    stac();
    // No memory constraint because it doesn't change any memory gcc
    // knows about.
    unsafe {
        core::arch::asm!(
            "1:\n\t# ALT: oldinstr\n771:\n\trep stosb\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte (((1 << 0) << 16) | ((12*32+11)))\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tcall rep_stos_alternative\n775:\n.popsection\n2:\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long (2b) - .\n .long 3 \n .popsection\n",
            inlateout("cx") size => size,
            inlateout("di") addr => addr,
            in("ax") 0i32,
            options(att_syntax),
        );
    }
    clac();
    size
}

#[inline(always)]
fn clear_user(to: *mut (), n: u64) -> u64 {
    if __access_ok(to as *const (), n) {
        return __clear_user(to, n);
    }
    n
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

// This is the smallest unsigned integer type that can fit a value
// (up to 'long long')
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
#[repr(C)]
#[derive(Clone, Copy)]
struct __large_struct {
    buf: [u64; 100],
}

#[inline(always)]
fn user_access_begin(ptr: *const (), len: u64) -> bool {
    if unlikely!(!(access_ok__2!(ptr, len) != 0)) != 0 {
        return false;
    }
    stac();
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte (20*32+ 2)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tlfence\n775:\n.popsection\n",
            options(nostack, att_syntax),
        );
    }
    true
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_cmd {}

#[inline(always)]
fn pagefault_disabled_inc() {
    let __v0: *mut task_struct = get_current();
    unsafe {
        (*__v0).pagefault_disabled = (*__v0).pagefault_disabled.wrapping_add(1);
    }
}

#[inline(always)]
fn pagefault_disabled_dec() {
    let __v0: *mut task_struct = get_current();
    unsafe {
        (*__v0).pagefault_disabled = (*__v0).pagefault_disabled.wrapping_sub(1);
    }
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

fn pagefault_disable() {
    pagefault_disabled_inc();
    // make sure to have issued the store before a pagefault
    // can hit.
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
}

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

fn pagefault_enable() {
    // make sure to issue those last loads/stores before enabling
    // the pagefault handler again.
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    pagefault_disabled_dec();
}

// Wrap the architecture implementation so that @label can be outside of a
// cleanup() scope. A regular C goto works correctly, but ASM goto does
// not. Clang rejects such an attempt, but GCC silently emits buggy code.
//
// Some architectures use internal local labels already, but this extra
// indirection here is harmless because the compiler optimizes it out
// completely in any case. This construct just ensures that the ASM GOTO
// target is always in the local scope. The C goto 'label' works correctly
// when leaving a cleanup() scope.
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
union __SlateRecord_uio_h_58 {
    __ubuf_iovec: iovec,
    __slate_anon_1: __SlateRecord_uio_h_65,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uio_h_65 {
    __slate_anon_0: __SlateRecord_uio_h_66,
    count: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_uio_h_66 {
    __iov: *const iovec,
    kvec: *const kvec,
    bvec: *const bio_vec,
    folioq: *const folio_queue,
    xarray: *mut xarray,
    ubuf: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_uio_h_78 {
    nr_segs: u64,
    folioq_slot: u8,
    xarray_start: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_vmalloc_h_53 {
    next: *mut vm_struct,
    llnode: llist_node,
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
struct __SlateRecord_pipe_fs_i_h_58 {
    head: u32,
    tail: u32,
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

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const FOLL_WRITE: u32 = 1;

const FOLL_NOFAULT: u32 = 32;

const FOLL_PCI_P2PDMA: u32 = 1024;

const PG_head: u32 = 6;

const PGTY_hugetlb: u32 = 244;

const PGTY_slab: u32 = 245;

const PGTY_large_kmalloc: u32 = 248;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const ITER_UBUF: u32 = 0;

const ITER_IOVEC: u32 = 1;

const ITER_BVEC: u32 = 2;

const ITER_KVEC: u32 = 3;

const ITER_FOLIOQ: u32 = 4;

const ITER_XARRAY: u32 = 5;

const ITER_DISCARD: u32 = 6;

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits259U0 {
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
    pub struct __SlateBits63U0 {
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
    pub struct __SlateBits63U1 {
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
    pub struct __SlateBits262U0 {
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
    pub struct __SlateBits63U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits107U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits108U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits525U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits378U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits107U0 {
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
    __slate_bits_0: __slate_bits::__SlateBits262U0,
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
        unsafe { __compiletime_assert_359() };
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

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_fault_in_iov_iter_readable: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_fault_in_iov_iter_writeable: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_init: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__copy_to_iter: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__copy_mc_to_iter: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__copy_from_iter: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__copy_from_iter_nocache: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__copy_from_iter_flushcache: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_copy_page_to_iter: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_copy_page_to_iter_nofault: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_copy_page_from_iter: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_zero: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_copy_folio_from_iter_atomic: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_advance: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_revert: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_single_seg_count: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_kvec: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {16} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_bvec: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_folio_queue: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {18} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_xarray: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {19} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_discard: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {20} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_alignment: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {21} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_gap_alignment: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {22} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_get_pages2: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {23} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_get_pages_alloc2: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {24} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_npages: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {25} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_dup_iter: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {26} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_import_iovec: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {27} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_import_ubuf: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {28} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_restore: ; .asciz \"GPL\" ; .ascii \"module:\" \"vmw_vsock_virtio_transport_common\" \"\\0\" ; .balign 8 ; .quad {29} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_extract_pages: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {30} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_iov_iter_extract_bvecs: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {31} ; .previous",
    sym fault_in_iov_iter_readable,
    sym fault_in_iov_iter_writeable,
    sym iov_iter_init,
    sym _copy_to_iter,
    sym _copy_mc_to_iter,
    sym _copy_from_iter,
    sym _copy_from_iter_nocache,
    sym _copy_from_iter_flushcache,
    sym copy_page_to_iter,
    sym copy_page_to_iter_nofault,
    sym copy_page_from_iter,
    sym iov_iter_zero,
    sym copy_folio_from_iter_atomic,
    sym iov_iter_advance,
    sym iov_iter_revert,
    sym iov_iter_single_seg_count,
    sym iov_iter_kvec,
    sym iov_iter_bvec,
    sym iov_iter_folio_queue,
    sym iov_iter_xarray,
    sym iov_iter_discard,
    sym iov_iter_alignment,
    sym iov_iter_gap_alignment,
    sym iov_iter_get_pages2,
    sym iov_iter_get_pages_alloc2,
    sym iov_iter_npages,
    sym dup_iter,
    sym import_iovec,
    sym import_ubuf,
    sym iov_iter_restore,
    sym iov_iter_extract_pages,
    sym iov_iter_extract_bvecs,
    options(att_syntax),
);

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
        unsafe { __compiletime_assert_384() };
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
struct percpu_ref_data {
    count: __SlateRecord_types_h_195,
    release: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    confirm_switch: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    __slate_bits_0: __slate_bits::__SlateBits525U0,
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
            unsafe { __compiletime_assert_390() };
            unsafe { core::hint::unreachable_unchecked() };
        }
    } else {
        unsafe {
            core::arch::asm!(
                "391: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 391b - ., 3; .popsection\n# {0}",
                const 391i32,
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

// __alloc_objs - Allocate objects of a given type using
// @KMALLOC: which size-based kmalloc wrapper to allocate with.
// @GFP: GFP flags for the allocation.
// @TYPE: type to allocate space for.
// @COUNT: how many @TYPE objects to allocate.
//
// Returns: Newly allocated pointer to (first) @TYPE of @COUNT-many
// allocated @TYPE objects, or NULL on failure.
// kmalloc_objs - Allocate an array of the given type
// @VAR_OR_TYPE: Variable or type to allocate an array of.
// @COUNT: How many elements in the array.
// @...: optional GFP flags for the allocation (GFP_KERNEL when not specified).
//
// Returns: newly allocated pointer to array of @VAR_OR_TYPE on success,
// or NULL on failure.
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

// XArray tags, for tagging dirty and writeback pages in the pagecache.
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

#[repr(C)]
#[derive(Clone, Copy)]
struct fasync_struct {
    fa_lock: rwlock,
    magic: i32,
    fa_fd: i32,
    fa_next: *mut fasync_struct,
    fa_file: *mut file,
    fa_rcu: callback_head,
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

fn __page_ref_mod(page: *mut page, v: i32) {}

fn page_ref_count(page: *const page) -> i32 {
    atomic_read(unsafe { core::ptr::addr_of!((*page)._refcount) })
}

fn folio_ref_count(folio: *const folio) -> i32 {
    page_ref_count(unsafe { core::ptr::addr_of!((*folio).__slate_anon_0.page) })
}

fn page_ref_inc(page: *mut page) {
    atomic_inc(unsafe { core::ptr::addr_of_mut!((*page)._refcount) });
    if page_ref_tracepoint_active!() != 0 {
        __page_ref_mod(page, 1i32);
    }
}

fn folio_ref_inc(folio: *mut folio) {
    page_ref_inc(unsafe { core::ptr::addr_of_mut!((*folio).__slate_anon_0.page) });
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

fn folio_page_idx(folio: *const folio, page: *const page) -> u64 {
    unsafe {
        (page
            .offset_from(
                core::ptr::addr_of!((*folio).__slate_anon_0.page) as *const page,
            ) as i64) as u64
    }
}

// Bits set in the VMA until the stack is in its final location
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
fn folio_large_order(folio: *const folio) -> u32 {
    ((unsafe { (*folio).__slate_anon_1.__slate_anon_0._flags_1 }) & 0xff) as u32
}

fn folio_large_nr_pages(folio: *const folio) -> u64 {
    (1i64 << folio_large_order(folio)) as u64
}

fn compound_order(page: *const page) -> u32 {
    let folio: *const folio = (page as *mut folio) as *const folio;
    if (unsafe {
        test_bit__9!(
            PG_head as i32,
            core::ptr::addr_of!((*folio).__slate_anon_0.__slate_anon_0.flags.f)
        )
    }) == 0 {
        return 0;
    }
    folio_large_order(folio)
}

fn folio_order(folio: *const folio) -> u32 {
    if !folio_test_large(folio) {
        return 0;
    }
    folio_large_order(folio)
}

fn page_size(page: *const page) -> u64 {
    PAGE_SIZE!() << compound_order(page)
}

// 127: arbitrary random number, small enough to assemble well
fn folio_get(folio: *mut folio) {
    VM_BUG_ON_FOLIO!();
    folio_ref_inc(folio);
}

fn get_page(page: *mut page) {
    let folio: *mut folio = page_folio!(page);
    let mut __v0: i64;
    let __ret_warn_on: i32 = folio_test_slab(folio as *const folio) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "461: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 461b - ., 3; .popsection\n# {0}",
                const 461i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_get_page_1,
                sym __slate_asm_string_get_page_2,
                const 2128i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "462: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 462b - ., 4; .popsection\n# {0}",
                const 462i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return;
    }
    let mut __v3: i64;
    let __ret_warn_on: i32 = folio_test_large_kmalloc(folio as *const folio) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "463: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 463b - ., 3; .popsection\n# {0}",
                const 463i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_get_page_4,
                sym __slate_asm_string_get_page_5,
                const 2130i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "464: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 464b - ., 4; .popsection\n# {0}",
                const 464i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v3 = (__ret_warn_on != 0) as i64;
    if __v3 != 0 {
        return;
    }
    folio_get(folio);
}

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
fn folio_nr_pages(folio: *const folio) -> u64 {
    if !folio_test_large(folio) {
        return 1;
    }
    folio_large_nr_pages(folio)
}

fn folio_size(folio: *const folio) -> u64 {
    PAGE_SIZE!() << folio_order(folio)
}

#[inline(always)]
fn lowmem_page_address(page: *const page) -> *mut () {
    page_to_virt!(page)
}

fn folio_address(folio: *const folio) -> *mut () {
    unsafe { page_address!(core::ptr::addr_of!((*folio).__slate_anon_0.page)) }
}

// Mask used for checking in page_pool_page_is_pp() below. page->pp_magic is
// OR'ed with PP_SIGNATURE after the allocation in order to preserve bit 0 for
// the head page of compound page and bit 1 for pfmemalloc page, as well as the
// bits used for the DMA index. page_is_pfmemalloc() is checked in
// __page_pool_put_page() to avoid recycling the pfmemalloc page.
fn kmap_local_page(page: *const page) -> *mut () {
    page_address!(page)
}

fn kmap_local_folio(folio: *const folio, offset: u64) -> *mut () {
    unsafe {
        (folio_address(folio) as *const u8).wrapping_offset(offset as isize) as *mut ()
    }
}

fn __kunmap_local(addr: *const ()) {}

// kunmap_local - Unmap a page mapped via kmap_local_page().
// @__addr: An address within the page mapped
//
// @__addr can be any address within the mapped page.  Commonly it is the
// address return from kmap_local_page(), but it can also include offsets.
//
// Unmapping should be done in the reverse order of the mapping.  See
// kmap_local_page() for details.
#[repr(C)]
#[derive(Clone, Copy)]
struct bio_vec {
    bv_page: *mut page,
    bv_len: u32,
    bv_offset: u32,
}

fn bvec_set_page(bv: *mut bio_vec, page: *mut page, len: u32, offset: u32) {
    unsafe {
        (*bv).bv_page = page;
        (*bv).bv_len = len;
        (*bv).bv_offset = offset;
    }
}

#[repr(C, packed(4))]
#[derive(Clone, Copy)]
struct bvec_iter {
    bi_sector: u64,
    bi_size: u32,
    bi_idx: u32,
    bi_offset: u32,
}

impl bvec_iter {
    const ZERO: Self = Self {
        bi_sector: 0u64,
        bi_size: 0u32,
        bi_idx: 0u32,
        bi_offset: 0u32,
    };
}

#[inline(always)]
fn __bvec_iter_bvec(bvecs: *const bio_vec, iter: bvec_iter) -> *const bio_vec {
    bvecs.wrapping_offset(iter.bi_idx as isize)
}

#[inline(always)]
fn mp_bvec_iter_page(bvecs: *const bio_vec, iter: bvec_iter) -> *mut page {
    unsafe { (*__bvec_iter_bvec(bvecs, iter)).bv_page }
}

#[inline(always)]
fn mp_bvec_iter_len(bvecs: *const bio_vec, iter: bvec_iter) -> u32 {
    let mut __v0: u32;
    let __UNIQUE_ID_x__521: u32 = unsafe {
        (*__bvec_iter_bvec(bvecs, iter)).bv_len.wrapping_sub(iter.bi_offset)
    };
    let __UNIQUE_ID_y__522: u32 = iter.bi_size;
    if __types_ok__2!(__UNIQUE_ID_x__521, __UNIQUE_ID_y__522) == 0 {
        unsafe { __compiletime_assert_523() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_x__521 < __UNIQUE_ID_y__522 {
        __UNIQUE_ID_x__521
    } else {
        __UNIQUE_ID_y__522
    };
    __v0
}

#[inline(always)]
fn mp_bvec_iter_offset(bvecs: *const bio_vec, iter: bvec_iter) -> u32 {
    unsafe { (*__bvec_iter_bvec(bvecs, iter)).bv_offset.wrapping_add(iter.bi_offset) }
}

#[inline(always)]
fn mp_bvec_iter_page_idx(bvecs: *const bio_vec, iter: bvec_iter) -> u32 {
    ((mp_bvec_iter_offset(bvecs, iter) as u64) / PAGE_SIZE!()) as u32
}

#[inline(always)]
fn bvec_iter_offset(bvecs: *const bio_vec, iter: bvec_iter) -> u32 {
    ((mp_bvec_iter_offset(bvecs, iter) as u64) % PAGE_SIZE!()) as u32
}

#[inline(always)]
fn bvec_iter_len(bvecs: *const bio_vec, iter: bvec_iter) -> u32 {
    let mut __v0: u64;
    let __UNIQUE_ID_x__524: u32 = mp_bvec_iter_len(bvecs, iter);
    let __UNIQUE_ID_y__525: u64 = PAGE_SIZE!()
        .wrapping_sub(bvec_iter_offset(bvecs, iter) as u64);
    if __types_ok__5!(__UNIQUE_ID_x__524, __UNIQUE_ID_y__525) == 0 {
        unsafe { __compiletime_assert_526() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if (__UNIQUE_ID_x__524 as u64) < __UNIQUE_ID_y__525 {
        __UNIQUE_ID_x__524 as u64
    } else {
        __UNIQUE_ID_y__525
    };
    __v0 as u32
}

#[inline(always)]
fn bvec_iter_page(bvecs: *const bio_vec, iter: bvec_iter) -> *mut page {
    mp_bvec_iter_page(bvecs, iter)
        .wrapping_offset(mp_bvec_iter_page_idx(bvecs, iter) as isize)
}

#[inline(always)]
fn bvec_iter_bvec(bvecs: *const bio_vec, iter: bvec_iter) -> bio_vec {
    let mut __slate_compound_0: bio_vec = unsafe { core::mem::zeroed() };
    return unsafe {
        *{
            __slate_compound_0 = bio_vec {
                bv_page: bvec_iter_page(bvecs, iter),
                bv_len: bvec_iter_len(bvecs, iter),
                bv_offset: bvec_iter_offset(bvecs, iter),
            };
            core::ptr::addr_of_mut!(__slate_compound_0)
        }
    };
}

fn bvec_iter_advance_single(bv: *const bio_vec, iter: &mut bvec_iter, bytes: u32) {
    let mut done: u32 = unsafe {
        (*(iter as *mut bvec_iter)).bi_offset.wrapping_add(bytes)
    };
    if done
        == unsafe {
            (*bv.wrapping_offset((*(iter as *mut bvec_iter)).bi_idx as isize)).bv_len
        } {
        done = 0;
        unsafe {
            (*(iter as *mut bvec_iter)).bi_idx = (*(iter as *mut bvec_iter)).bi_idx
                .wrapping_add(1);
        }
    }
    unsafe {
        (*(iter as *mut bvec_iter)).bi_offset = done;
        (*(iter as *mut bvec_iter)).bi_size = (*(iter as *mut bvec_iter)).bi_size
            .wrapping_sub(bytes);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct iovec {
    iov_base: *mut (),
    iov_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kvec {
    iov_base: *mut (),
    iov_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct iov_iter_state {
    iov_offset: u64,
    count: u64,
    nr_segs: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct iov_iter {
    iter_type: u8,
    nofault: bool,
    data_source: bool,
    iov_offset: u64,
    __slate_anon_4: __SlateRecord_uio_h_58,
    __slate_anon_5: __SlateRecord_uio_h_78,
}

fn iter_iov(iter: *const iov_iter) -> *const iovec {
    if (unsafe { (*iter).iter_type as i32 }) == (ITER_UBUF as i32) {
        return unsafe { core::ptr::addr_of!((*iter).__slate_anon_4.__ubuf_iovec) };
    }
    unsafe { (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.__iov }
}

fn iter_iov_len(i: *const iov_iter) -> u64 {
    if (unsafe { (*i).iter_type as i32 }) == (ITER_UBUF as i32) {
        return unsafe { (*i).__slate_anon_4.__slate_anon_1.count };
    }
    unsafe { (*iter_iov(i)).iov_len.wrapping_sub((*i).iov_offset) }
}

fn iov_iter_type(i: *const iov_iter) -> u32 {
    unsafe { (*i).iter_type as u32 }
}

fn iter_is_ubuf(i: *const iov_iter) -> bool {
    iov_iter_type(i) == ITER_UBUF
}

fn iter_is_iovec(i: *const iov_iter) -> bool {
    iov_iter_type(i) == ITER_IOVEC
}

fn iov_iter_is_kvec(i: *const iov_iter) -> bool {
    iov_iter_type(i) == ITER_KVEC
}

fn iov_iter_is_bvec(i: *const iov_iter) -> bool {
    iov_iter_type(i) == ITER_BVEC
}

fn iov_iter_is_discard(i: *const iov_iter) -> bool {
    iov_iter_type(i) == ITER_DISCARD
}

fn iov_iter_is_folioq(i: *const iov_iter) -> bool {
    iov_iter_type(i) == ITER_FOLIOQ
}

fn iov_iter_is_xarray(i: *const iov_iter) -> bool {
    iov_iter_type(i) == ITER_XARRAY
}

fn iov_iter_rw(i: *const iov_iter) -> u8 {
    (if unsafe { (*i).data_source } { WRITE } else { READ }) as u8
}

fn user_backed_iter(i: *const iov_iter) -> bool {
    iter_is_ubuf(i) || iter_is_iovec(i)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.fault_in_iov_iter_readable")]
extern "C" fn fault_in_iov_iter_readable(i: *const iov_iter, mut size: u64) -> u64 {
    if iter_is_ubuf(i) {
        let mut __v0: u64;
        let __UNIQUE_ID_x__589: u64 = size;
        let __UNIQUE_ID_y__590: u64 = iov_iter_count(i);
        if __types_ok!(__UNIQUE_ID_x__589, __UNIQUE_ID_y__590) == 0 {
            unsafe { __compiletime_assert_591() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__589 < __UNIQUE_ID_y__590 {
            __UNIQUE_ID_x__589
        } else {
            __UNIQUE_ID_y__590
        };
        let mut n: u64 = __v0;
        n = n
            .wrapping_sub(
                unsafe {
                    fault_in_readable(
                        (((*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.ubuf
                                as *const u8)
                            .wrapping_offset((*i).iov_offset as isize) as *mut ())
                            as *const u8,
                        n,
                    )
                },
            );
        return size.wrapping_sub(n);
    } else {
        if iter_is_iovec(i) {
            let mut __v1: u64;
            let __UNIQUE_ID_x__592: u64 = size;
            let __UNIQUE_ID_y__593: u64 = iov_iter_count(i);
            if __types_ok!(__UNIQUE_ID_x__592, __UNIQUE_ID_y__593) == 0 {
                unsafe { __compiletime_assert_594() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_x__592 < __UNIQUE_ID_y__593 {
                __UNIQUE_ID_x__592
            } else {
                __UNIQUE_ID_y__593
            };
            let mut count: u64 = __v1;
            let mut p: *const iovec = core::ptr::null();
            let mut skip: u64 = 0;
            size = size.wrapping_sub(count);
            p = iter_iov(i);
            skip = unsafe { (*i).iov_offset };
            while count != 0 {
                let mut __v2: u64;
                let __UNIQUE_ID_x__595: u64 = count;
                let __UNIQUE_ID_y__596: u64 = unsafe { (*p).iov_len.wrapping_sub(skip) };
                if __types_ok!(__UNIQUE_ID_x__595, __UNIQUE_ID_y__596) == 0 {
                    unsafe { __compiletime_assert_597() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v2 = if __UNIQUE_ID_x__595 < __UNIQUE_ID_y__596 {
                    __UNIQUE_ID_x__595
                } else {
                    __UNIQUE_ID_y__596
                };
                let len: u64 = __v2;
                let mut ret: u64 = 0;
                if unlikely!(!(len != 0)) == 0 {
                    ret = unsafe {
                        fault_in_readable(
                            (((*p).iov_base as *const u8).wrapping_offset(skip as isize)
                                as *mut ()) as *const u8,
                            len,
                        )
                    };
                    count = count.wrapping_sub(len.wrapping_sub(ret));
                    if ret != 0 {
                        break;
                    }
                }
                p = p.wrapping_offset(1 as isize);
                skip = 0;
            }
            return count.wrapping_add(size);
        }
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.fault_in_iov_iter_writeable")]
extern "C" fn fault_in_iov_iter_writeable(i: *const iov_iter, mut size: u64) -> u64 {
    if iter_is_ubuf(i) {
        let mut __v0: u64;
        let __UNIQUE_ID_x__599: u64 = size;
        let __UNIQUE_ID_y__600: u64 = iov_iter_count(i);
        if __types_ok!(__UNIQUE_ID_x__599, __UNIQUE_ID_y__600) == 0 {
            unsafe { __compiletime_assert_601() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__599 < __UNIQUE_ID_y__600 {
            __UNIQUE_ID_x__599
        } else {
            __UNIQUE_ID_y__600
        };
        let mut n: u64 = __v0;
        n = n
            .wrapping_sub(
                unsafe {
                    fault_in_safe_writeable(
                        (((*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.ubuf
                                as *const u8)
                            .wrapping_offset((*i).iov_offset as isize) as *mut ())
                            as *const u8,
                        n,
                    )
                },
            );
        return size.wrapping_sub(n);
    } else {
        if iter_is_iovec(i) {
            let mut __v1: u64;
            let __UNIQUE_ID_x__602: u64 = size;
            let __UNIQUE_ID_y__603: u64 = iov_iter_count(i);
            if __types_ok!(__UNIQUE_ID_x__602, __UNIQUE_ID_y__603) == 0 {
                unsafe { __compiletime_assert_604() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_x__602 < __UNIQUE_ID_y__603 {
                __UNIQUE_ID_x__602
            } else {
                __UNIQUE_ID_y__603
            };
            let mut count: u64 = __v1;
            let mut p: *const iovec = core::ptr::null();
            let mut skip: u64 = 0;
            size = size.wrapping_sub(count);
            p = iter_iov(i);
            skip = unsafe { (*i).iov_offset };
            while count != 0 {
                let mut __v2: u64;
                let __UNIQUE_ID_x__605: u64 = count;
                let __UNIQUE_ID_y__606: u64 = unsafe { (*p).iov_len.wrapping_sub(skip) };
                if __types_ok!(__UNIQUE_ID_x__605, __UNIQUE_ID_y__606) == 0 {
                    unsafe { __compiletime_assert_607() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v2 = if __UNIQUE_ID_x__605 < __UNIQUE_ID_y__606 {
                    __UNIQUE_ID_x__605
                } else {
                    __UNIQUE_ID_y__606
                };
                let len: u64 = __v2;
                let mut ret: u64 = 0;
                if unlikely!(!(len != 0)) == 0 {
                    ret = unsafe {
                        fault_in_safe_writeable(
                            (((*p).iov_base as *const u8).wrapping_offset(skip as isize)
                                as *mut ()) as *const u8,
                            len,
                        )
                    };
                    count = count.wrapping_sub(len.wrapping_sub(ret));
                    if ret != 0 {
                        break;
                    }
                }
                p = p.wrapping_offset(1 as isize);
                skip = 0;
            }
            return count.wrapping_add(size);
        }
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_single_seg_count")]
extern "C" fn iov_iter_single_seg_count(i: *const iov_iter) -> u64 {
    if (unsafe { (*i).__slate_anon_5.nr_segs }) > 1 {
        if ((iter_is_iovec(i) || iov_iter_is_kvec(i)) as i64) != 0 {
            let mut __v0: u64;
            let __UNIQUE_ID_x__658: u64 = unsafe {
                (*i).__slate_anon_4.__slate_anon_1.count
            };
            let __UNIQUE_ID_y__659: u64 = unsafe {
                (*iter_iov(i)).iov_len.wrapping_sub((*i).iov_offset)
            };
            if __types_ok!(__UNIQUE_ID_x__658, __UNIQUE_ID_y__659) == 0 {
                unsafe { __compiletime_assert_660() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v0 = if __UNIQUE_ID_x__658 < __UNIQUE_ID_y__659 {
                __UNIQUE_ID_x__658
            } else {
                __UNIQUE_ID_y__659
            };
            return __v0;
        }
        if iov_iter_is_bvec(i) {
            let mut __v1: u64;
            let __UNIQUE_ID_x__661: u64 = unsafe {
                (*i).__slate_anon_4.__slate_anon_1.count
            };
            let __UNIQUE_ID_y__662: u64 = unsafe {
                ((*(*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec).bv_len as u64)
                    .wrapping_sub((*i).iov_offset)
            };
            if __types_ok!(__UNIQUE_ID_x__661, __UNIQUE_ID_y__662) == 0 {
                unsafe { __compiletime_assert_663() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_x__661 < __UNIQUE_ID_y__662 {
                __UNIQUE_ID_x__661
            } else {
                __UNIQUE_ID_y__662
            };
            return __v1;
        }
    }
    if unlikely!(iov_iter_is_folioq(i)) != 0 {
        let __v2: u64 = if (unsafe { (*i).__slate_anon_4.__slate_anon_1.count }) == 0 {
            0
        } else {
            let mut __v3: u64;
            let __UNIQUE_ID_x__664: u64 = unsafe {
                folioq_folio_size(
                        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.folioq,
                        (*i).__slate_anon_5.folioq_slot as u32,
                    )
                    .wrapping_add(0)
                    .wrapping_add(0)
                    .wrapping_add(0)
            };
            let __UNIQUE_ID_y__665: u64 = unsafe {
                (*i).__slate_anon_4.__slate_anon_1.count
                    .wrapping_add(0)
                    .wrapping_add(0)
                    .wrapping_add(0)
            };
            if __types_ok!(__UNIQUE_ID_x__664, __UNIQUE_ID_y__665) == 0 {
                unsafe { __compiletime_assert_666() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v3 = if __UNIQUE_ID_x__664 < __UNIQUE_ID_y__665 {
                __UNIQUE_ID_x__664
            } else {
                __UNIQUE_ID_y__665
            };
            __v3
        };
        return __v2;
    }
    unsafe { (*i).__slate_anon_4.__slate_anon_1.count }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.copy_page_to_iter")]
extern "C" fn copy_page_to_iter(
    mut page: *mut page,
    mut offset: u64,
    mut bytes: u64,
    i: *mut iov_iter,
) -> u64 {
    let mut res: u64 = 0;
    if !page_copy_sane(page, offset, bytes) {
        return 0;
    }
    let mut __v0: i64;
    let __ret_warn_on: i32 = unsafe { (*i).data_source as i32 };
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "629: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 629b - ., 3; .popsection\n# {0}",
                const 629i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_copy_page_to_iter_1,
                sym __slate_asm_string_copy_page_to_iter_2,
                const 367i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "630: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 630b - ., 4; .popsection\n# {0}",
                const 630i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return 0;
    }
    page = page.wrapping_offset((offset / PAGE_SIZE!()) as isize); // first subpage
    offset %= PAGE_SIZE!();
    loop {
        let kaddr: *mut () = kmap_local_page(page as *const page);
        let mut __v3: u64;
        let __UNIQUE_ID_x__631: u64 = bytes;
        let __UNIQUE_ID_y__632: u64 = (PAGE_SIZE!() as u64).wrapping_sub(offset);
        if __types_ok!(__UNIQUE_ID_x__631, __UNIQUE_ID_y__632) == 0 {
            unsafe { __compiletime_assert_633() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = if __UNIQUE_ID_x__631 < __UNIQUE_ID_y__632 {
            __UNIQUE_ID_x__631
        } else {
            __UNIQUE_ID_y__632
        };
        let mut n: u64 = __v3;
        n = _copy_to_iter(
            unsafe {
                ((kaddr as *const u8).wrapping_offset(offset as isize) as *mut ())
                    as *const ()
            },
            n,
            i,
        );
        if __same_type!() != 0 {
            unsafe { __compiletime_assert_634() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __kunmap_local(kaddr as *const ());
        res = res.wrapping_add(n);
        bytes = bytes.wrapping_sub(n);
        if bytes == 0 || n == 0 {
            break;
        }
        offset = offset.wrapping_add(n);
        if offset == PAGE_SIZE!() {
            page = page.wrapping_offset(1 as isize);
            offset = 0;
        }
    }
    res
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.copy_page_from_iter")]
extern "C" fn copy_page_from_iter(
    mut page: *mut page,
    mut offset: u64,
    mut bytes: u64,
    i: *mut iov_iter,
) -> u64 {
    let mut res: u64 = 0;
    if !page_copy_sane(page, offset, bytes) {
        return 0;
    }
    page = page.wrapping_offset((offset / PAGE_SIZE!()) as isize); // first subpage
    offset %= PAGE_SIZE!();
    loop {
        let kaddr: *mut () = kmap_local_page(page as *const page);
        let mut __v0: u64;
        let __UNIQUE_ID_x__643: u64 = bytes;
        let __UNIQUE_ID_y__644: u64 = (PAGE_SIZE!() as u64).wrapping_sub(offset);
        if __types_ok!(__UNIQUE_ID_x__643, __UNIQUE_ID_y__644) == 0 {
            unsafe { __compiletime_assert_645() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__643 < __UNIQUE_ID_y__644 {
            __UNIQUE_ID_x__643
        } else {
            __UNIQUE_ID_y__644
        };
        let mut n: u64 = __v0;
        n = _copy_from_iter(
            unsafe { (kaddr as *const u8).wrapping_offset(offset as isize) as *mut () },
            n,
            i,
        );
        if __same_type!() != 0 {
            unsafe { __compiletime_assert_646() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __kunmap_local(kaddr as *const ());
        res = res.wrapping_add(n);
        bytes = bytes.wrapping_sub(n);
        if bytes == 0 || n == 0 {
            break;
        }
        offset = offset.wrapping_add(n);
        if offset == PAGE_SIZE!() {
            page = page.wrapping_offset(1 as isize);
            offset = 0;
        }
    }
    res
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.copy_folio_from_iter_atomic")]
extern "C" fn copy_folio_from_iter_atomic(
    folio: *mut folio,
    mut offset: u64,
    bytes: u64,
    i: *mut iov_iter,
) -> u64 {
    let mut n: u64 = 0;
    let mut copied: u64 = 0;
    if !page_copy_sane(
        unsafe { core::ptr::addr_of_mut!((*folio).__slate_anon_0.page) },
        offset,
        bytes,
    ) {
        return 0;
    }
    let mut __v0: i64;
    let __ret_warn_on: i32 = !unsafe { (*i).data_source } as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "649: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 649b - ., 3; .popsection\n# {0}",
                const 649i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_copy_folio_from_iter_atomic_1,
                sym __slate_asm_string_copy_folio_from_iter_atomic_2,
                const 479i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "650: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 650b - ., 4; .popsection\n# {0}",
                const 650i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return 0;
    }
    loop {
        let to: *mut u8 = kmap_local_folio(folio as *const folio, offset) as *mut u8;
        n = bytes.wrapping_sub(copied);
        if folio_test_partial_kmap!(folio)
            && n > PAGE_SIZE!().wrapping_sub(offset_in_page!(offset)) {
            n = PAGE_SIZE!().wrapping_sub(offset_in_page!(offset));
        }
        pagefault_disable();
        n = __copy_from_iter(to as *mut (), n, i);
        pagefault_enable();
        if __same_type!() != 0 {
            unsafe { __compiletime_assert_651() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __kunmap_local(to as *const ());
        copied = copied.wrapping_add(n);
        offset = offset.wrapping_add(n);
        if !(copied != bytes && n > 0) {
            break;
        }
    }
    copied
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.copy_page_to_iter_nofault")]
extern "C" fn copy_page_to_iter_nofault(
    mut page: *mut page,
    mut offset: u32,
    mut bytes: u64,
    i: *mut iov_iter,
) -> u64 {
    let mut res: u64 = 0;
    if !page_copy_sane(page, offset as u64, bytes) {
        return 0;
    }
    let mut __v0: i64;
    let __ret_warn_on: i32 = unsafe { (*i).data_source as i32 };
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "636: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 636b - ., 3; .popsection\n# {0}",
                const 636i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_copy_page_to_iter_nofault_1,
                sym __slate_asm_string_copy_page_to_iter_nofault_2,
                const 397i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "637: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 637b - ., 4; .popsection\n# {0}",
                const 637i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return 0;
    }
    page = page
        .wrapping_offset(((offset as u64) / PAGE_SIZE!()) as isize); // first subpage
    offset = ((offset as u64) % PAGE_SIZE!()) as u32;
    loop {
        let kaddr: *mut () = kmap_local_page(page as *const page);
        let mut __v3: u64;
        let __UNIQUE_ID_x__638: u64 = bytes;
        let __UNIQUE_ID_y__639: u64 = (PAGE_SIZE!() as u64).wrapping_sub(offset as u64);
        if __types_ok!(__UNIQUE_ID_x__638, __UNIQUE_ID_y__639) == 0 {
            unsafe { __compiletime_assert_640() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = if __UNIQUE_ID_x__638 < __UNIQUE_ID_y__639 {
            __UNIQUE_ID_x__638
        } else {
            __UNIQUE_ID_y__639
        };
        let mut n: u64 = __v3;
        n = iterate_and_advance(
            i,
            n,
            unsafe { (kaddr as *const u8).wrapping_offset(offset as isize) as *mut () },
            Some(copy_to_user_iter_nofault),
            Some(memcpy_to_iter),
        );
        if __same_type!() != 0 {
            unsafe { __compiletime_assert_641() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __kunmap_local(kaddr as *const ());
        res = res.wrapping_add(n);
        bytes = bytes.wrapping_sub(n);
        if bytes == 0 || n == 0 {
            break;
        }
        offset = (offset as u64).wrapping_add(n) as u32;
        if (offset as u64) == PAGE_SIZE!() {
            page = page.wrapping_offset(1 as isize);
            offset = 0;
        }
    }
    res
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_npages")]
extern "C" fn iov_iter_npages(i: *const iov_iter, maxpages: i32) -> i32 {
    if unlikely!(!((unsafe { (*i).__slate_anon_4.__slate_anon_1.count }) != 0)) != 0 {
        return 0;
    }
    if likely!(iter_is_ubuf(i)) != 0 {
        let offs: u32 = unsafe {
            offset_in_page!(
                ((*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.ubuf as *const u8)
                    .wrapping_offset((*i).iov_offset as isize) as *mut ()
            ) as u32
        };
        let npages: i32 = ((offs as u64)
            .wrapping_add(unsafe { (*i).__slate_anon_4.__slate_anon_1.count })
            .wrapping_add(1u64 << 12i32)
            .wrapping_sub(1) / (1u64 << 12i32)) as i32;
        let mut __v0: i32;
        let __UNIQUE_ID_x__710: i32 = npages;
        let __UNIQUE_ID_y__711: i32 = maxpages;
        if __types_ok__3!(__UNIQUE_ID_x__710, __UNIQUE_ID_y__711) == 0 {
            unsafe { __compiletime_assert_712() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__710 < __UNIQUE_ID_y__711 {
            __UNIQUE_ID_x__710
        } else {
            __UNIQUE_ID_y__711
        };
        return __v0;
    }
    // iovec and kvec have identical layouts
    if ((iter_is_iovec(i) || iov_iter_is_kvec(i)) as i64) != 0 {
        return iov_npages(i, maxpages);
    }
    if iov_iter_is_bvec(i) {
        return bvec_npages(i, maxpages);
    }
    if iov_iter_is_folioq(i) {
        let offset: u32 = ((unsafe { (*i).iov_offset }) % PAGE_SIZE!()) as u32;
        let npages: i32 = ((offset as u64)
            .wrapping_add(unsafe { (*i).__slate_anon_4.__slate_anon_1.count })
            .wrapping_add(1u64 << 12i32)
            .wrapping_sub(1) / (1u64 << 12i32)) as i32;
        let mut __v1: i32;
        let __UNIQUE_ID_x__713: i32 = npages;
        let __UNIQUE_ID_y__714: i32 = maxpages;
        if __types_ok__3!(__UNIQUE_ID_x__713, __UNIQUE_ID_y__714) == 0 {
            unsafe { __compiletime_assert_715() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = if __UNIQUE_ID_x__713 < __UNIQUE_ID_y__714 {
            __UNIQUE_ID_x__713
        } else {
            __UNIQUE_ID_y__714
        };
        return __v1;
    }
    if iov_iter_is_xarray(i) {
        let offset: u32 = ((unsafe {
            ((*i).__slate_anon_5.xarray_start as u64).wrapping_add((*i).iov_offset)
        }) % PAGE_SIZE!()) as u32;
        let npages: i32 = ((offset as u64)
            .wrapping_add(unsafe { (*i).__slate_anon_4.__slate_anon_1.count })
            .wrapping_add(1u64 << 12i32)
            .wrapping_sub(1) / (1u64 << 12i32)) as i32;
        let mut __v2: i32;
        let __UNIQUE_ID_x__716: i32 = npages;
        let __UNIQUE_ID_y__717: i32 = maxpages;
        if __types_ok__3!(__UNIQUE_ID_x__716, __UNIQUE_ID_y__717) == 0 {
            unsafe { __compiletime_assert_718() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = if __UNIQUE_ID_x__716 < __UNIQUE_ID_y__717 {
            __UNIQUE_ID_x__716
        } else {
            __UNIQUE_ID_y__717
        };
        return __v2;
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_restore")]
extern "C" fn iov_iter_restore(i: *mut iov_iter, state: *mut iov_iter_state) {
    let mut __v0: i64;
    let __ret_warn_on: i32 = (!iov_iter_is_bvec(i as *const iov_iter)
        && !iter_is_iovec(i as *const iov_iter) && !iter_is_ubuf(i as *const iov_iter))
        as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "723: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 723b - ., 3; .popsection\n# {0}",
                const 723i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_iov_iter_restore_1,
                sym __slate_asm_string_iov_iter_restore_2,
                const 1472i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "724: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 724b - ., 4; .popsection\n# {0}",
                const 724i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 && !iov_iter_is_kvec(i as *const iov_iter) {
        return;
    }
    unsafe {
        (*i).iov_offset = (*state).iov_offset;
        (*i).__slate_anon_4.__slate_anon_1.count = (*state).count;
    }
    if iter_is_ubuf(i as *const iov_iter) {
        return;
    }
    // For the *vec iters, nr_segs + iov is constant - if we increment
    // the vec, then we also decrement the nr_segs count. Hence we don't
    // need to track both of these, just one is enough and we can deduct
    // the other from that. ITER_KVEC and ITER_IOVEC are the same struct
    // size, so we can just increment the iov pointer as they are unionzed.
    // ITER_BVEC _may_ be the same size on some archs, but on others it is
    // not. Be safe and handle it separately.
    if ((const { core::mem::size_of::<iovec>() }) as u64)
        != ((const { core::mem::size_of::<kvec>() }) as u64) {
        unsafe { __compiletime_assert_725() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if iov_iter_is_bvec(i as *const iov_iter) {
        unsafe {
            (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec = (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec
                .wrapping_offset(
                    -((*state).nr_segs.wrapping_sub((*i).__slate_anon_5.nr_segs)
                        as isize),
                );
        }
    } else {
        unsafe {
            (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.__iov = (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.__iov
                .wrapping_offset(
                    -((*state).nr_segs.wrapping_sub((*i).__slate_anon_5.nr_segs)
                        as isize),
                );
        }
    }
    unsafe {
        (*i).__slate_anon_5.nr_segs = (*state).nr_segs;
    }
}

fn iov_iter_count(i: *const iov_iter) -> u64 {
    unsafe { (*i).__slate_anon_4.__slate_anon_1.count }
}

fn iov_iter_ubuf(i: *mut iov_iter, direction: u32, buf: *mut (), count: u64) {
    let mut __slate_compound_2: iov_iter = unsafe { core::mem::zeroed() };
    let __ret_warn_on: i32 = (direction & (!(READ | WRITE) as u32) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "532: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 532b - ., 3; .popsection\n# {0}",
                const 532i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_iov_iter_ubuf_0,
                sym __slate_asm_string_iov_iter_ubuf_1,
                const 375i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "533: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 533b - ., 4; .popsection\n# {0}",
                const 533i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        *i = *{
            __slate_compound_2 = {
                let mut __t0: iov_iter = core::mem::zeroed();
                __t0.iter_type = ITER_UBUF as u8;
                __t0.data_source = direction != 0;
                __t0.__slate_anon_4 = {
                    let mut __t1: __SlateRecord_uio_h_58 = core::mem::zeroed();
                    __t1.__slate_anon_1 = __SlateRecord_uio_h_65 {
                        __slate_anon_0: __SlateRecord_uio_h_66 {
                            ubuf: buf,
                        },
                        count: count,
                    };
                    __t1
                };
                __t0.__slate_anon_5 = __SlateRecord_uio_h_78 {
                    nr_segs: 1,
                };
                __t0
            };
            core::ptr::addr_of_mut!(__slate_compound_2)
        };
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_extract_bvecs")]
extern "C" fn iov_iter_extract_bvecs(
    iter: *mut iov_iter,
    bv: *mut bio_vec,
    max_size: u64,
    nr_vecs: *mut u16,
    max_vecs: u16,
    mem_align_mask: u32,
    extraction_flags: u32,
) -> i64 {
    let entries_left: u16 = (max_vecs as i32).wrapping_sub(unsafe { *nr_vecs as i32 })
        as u16;
    let mut nr_pages: u16 = 0;
    let mut i: u16 = 0;
    let mut left: u64 = 0;
    let mut offset: u64 = 0;
    let mut len: u64 = 0;
    let mut pages: *mut *mut page = core::ptr::null_mut();
    let mut size: i64 = 0;
    // DMA engines typically have both memory address and length alignment
    // requirements, so check these against the alignment mask.  For UBUF,
    // IOVEC and KVEC, only the current segment will be extracted from; for
    // everything else we might extract from multiple segments, so we need
    // to check those too.
    if ((iter_is_ubuf(iter as *const iov_iter) || iter_is_iovec(iter as *const iov_iter)
        || iov_iter_is_kvec(iter as *const iov_iter)) as i64) != 0 {
        let start: u64 = iter_iov_addr!(iter) as u64;
        if (start | iter_iov_len(iter as *const iov_iter)) & (mem_align_mask as u64)
            != 0 {
            return EINVAL.wrapping_neg() as i64;
        }
    } else {
        if iov_iter_alignment(iter as *const iov_iter) & (mem_align_mask as u64) != 0 {
            return EINVAL.wrapping_neg() as i64;
        }
    }
    // Move page array up in the allocated memory for the bio vecs as far as
    // possible so that we can start filling biovecs from the beginning
    // without overwriting the temporary page array.
    if ((const { core::mem::size_of::<bio_vec>() }) as u64)
        / ((const { core::mem::size_of::<*mut page>() }) as u64) < 2 {
        unsafe { __compiletime_assert_758() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    pages = (bv.wrapping_offset(unsafe { *nr_vecs as isize }) as *mut *mut page)
        .wrapping_offset(
            (entries_left as u64)
                .wrapping_mul(
                    ((core::mem::size_of::<bio_vec>() as u64)
                            / (core::mem::size_of::<*mut page>() as u64))
                        .wrapping_sub(1),
                ) as isize,
        );
    size = iov_iter_extract_pages(
        iter,
        core::ptr::addr_of_mut!(pages),
        max_size,
        entries_left as u32,
        extraction_flags,
        core::ptr::addr_of_mut!(offset),
    );
    if unlikely!(size <= 0) != 0 {
        return if size != 0 { size } else { EFAULT.wrapping_neg() as i64 };
    }
    nr_pages = (offset
        .wrapping_add(size as u64)
        .wrapping_add(1u64 << 12i32)
        .wrapping_sub(1) / (1u64 << 12i32)) as u16;
    left = size as u64;
    while left > 0 {
        let mut nr_to_add: u32 = 0;
        if (unsafe { *nr_vecs as i32 }) > 0
            && !unsafe {
                zone_device_pages_have_same_pgmap(
                    (*bv
                        .wrapping_offset(
                            (*nr_vecs as i32).wrapping_sub(1) as isize,
                        )).bv_page as *const page,
                    *pages.wrapping_offset(i as isize) as *const page,
                )
            } {
            break;
        }
        len = get_contig_folio_len(
            pages.wrapping_offset(i as isize),
            &mut nr_to_add,
            left,
            offset,
        ) as u64;
        bvec_set_page(
            bv.wrapping_offset(unsafe { *nr_vecs as isize }),
            unsafe { *pages.wrapping_offset(i as isize) },
            len as u32,
            offset as u32,
        );
        i = (i as u32).wrapping_add(nr_to_add) as u16;
        unsafe {
            *nr_vecs = (*nr_vecs as i32).wrapping_add(1) as u16;
        }
        offset = 0;
        left = left.wrapping_sub(len);
    }
    iov_iter_revert(iter, left);
    if iov_iter_extract_will_pin(iter as *const iov_iter) {
        while (i as i32) < (nr_pages as i32) {
            let __v1: u16 = i;
            i = (__v1 as i32).wrapping_add(1) as u16;
            unsafe { unpin_user_page(*pages.wrapping_offset(__v1 as isize)) };
        }
    }
    (size as u64).wrapping_sub(left) as i64
}

fn iov_iter_extract_will_pin(iter: *const iov_iter) -> bool {
    user_backed_iter(iter)
}

fn folio_file_page(folio: *mut folio, index: u64) -> *mut page {
    folio_page!(folio, index & folio_nr_pages(folio as *const folio).wrapping_sub(1))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_page_queue {
    folio: *mut folio,
    bit_nr: i32,
    wait: wait_queue_entry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct readahead_control {
    file: *mut file,
    mapping: *mut address_space,
    ra: *mut file_ra_state,
    _index: u64,
    _nr_pages: u32,
    _batch_count: u32,
    dropbehind: bool,
    _workingset: bool,
    _pflags: u64,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct pipe_buffer {
    page: *mut page,
    offset: u32,
    len: u32,
    ops: *const pipe_buf_operations,
    flags: u32,
    private: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union pipe_index {
    head_tail: u64,
    __slate_anon_1: __SlateRecord_pipe_fs_i_h_58,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct anon_pipe_prealloc {
    pages: [*mut page; 8],
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pipe_inode_info {
    mutex: mutex,
    rd_wait: wait_queue_head,
    wr_wait: wait_queue_head,
    __slate_anon_3: pipe_index,
    max_usage: u32,
    ring_size: u32,
    nr_accounted: u32,
    readers: u32,
    writers: u32,
    files: u32,
    r_counter: u32,
    w_counter: u32,
    pseudo_edgetrigger: bool,
    prealloc: anon_pipe_prealloc,
    fasync_readers: *mut fasync_struct,
    fasync_writers: *mut fasync_struct,
    bufs: *mut pipe_buffer,
    user: *mut user_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pipe_buf_operations {
    confirm: Option<unsafe extern "C" fn(*mut pipe_inode_info, *mut pipe_buffer) -> i32>,
    release: Option<unsafe extern "C" fn(*mut pipe_inode_info, *mut pipe_buffer)>,
    try_steal: Option<unsafe extern "C" fn(*mut pipe_inode_info, *mut pipe_buffer) -> bool>,
    get: Option<unsafe extern "C" fn(*mut pipe_inode_info, *mut pipe_buffer) -> bool>,
}

fn in_x32_syscall() -> bool {
    false
}

fn in_32bit_syscall() -> bool {
    let __v0: bool = IS_ENABLED__2!() != 0
        && (unsafe { (*current_thread_info!()).status }) & 0x0002 != 0;
    __v0 || in_x32_syscall()
}

fn in_compat_syscall() -> bool {
    in_32bit_syscall()
}

// override the generic impl
#[repr(C)]
#[derive(Clone, Copy)]
struct compat_iovec {
    iov_base: u32,
    iov_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct compat_robust_list {
    next: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct compat_robust_list_head {
    list: compat_robust_list,
    futex_offset: i32,
    list_op_pending: u32,
}

fn compat_ptr(uptr: u32) -> *mut () {
    (uptr as u64) as *mut ()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct folio_batch {
    nr: u8,
    i: u8,
    percpu_pvec_drained: bool,
    folios: [*mut folio; 31],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct folio_queue {
    vec: folio_batch,
    orders: [u8; 31],
    next: *mut folio_queue,
    prev: *mut folio_queue,
    marks: u64,
    marks2: u64,
    rreq_id: u32,
    debug_id: u32,
}

fn folioq_nr_slots(folioq: *const folio_queue) -> u32 {
    FOLIO_BATCH_SIZE as u32
}

fn folioq_folio(folioq: *const folio_queue, slot: u32) -> *mut folio {
    unsafe { *(*folioq).vec.folios.as_ptr().wrapping_offset(slot as isize) }
}

fn folioq_folio_order(folioq: *const folio_queue, slot: u32) -> u32 {
    unsafe { *(*folioq).orders.as_ptr().wrapping_offset(slot as isize) as u32 }
}

fn folioq_folio_size(folioq: *const folio_queue, slot: u32) -> u64 {
    PAGE_SIZE!() << folioq_folio_order(folioq, slot)
}

#[inline(always)]
fn iterate_ubuf(
    iter: *mut iov_iter,
    len: u64,
    r#priv: *mut (),
    priv2: *mut (),
    step: Option<unsafe extern "C" fn(*mut (), u64, u64, *mut (), *mut ()) -> u64>,
) -> u64 {
    let base: *mut () = unsafe {
        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.ubuf
    };
    let mut progress: u64 = 0;
    let mut remain: u64 = 0;
    remain = unsafe {
        step
            .unwrap()(
            (base as *const u8).wrapping_offset((*iter).iov_offset as isize) as *mut (),
            0u64,
            len,
            r#priv,
            priv2,
        )
    };
    progress = len.wrapping_sub(remain);
    unsafe {
        (*iter).iov_offset = (*iter).iov_offset.wrapping_add(progress);
        (*iter).__slate_anon_4.__slate_anon_1.count = (*iter).__slate_anon_4.__slate_anon_1.count
            .wrapping_sub(progress);
    }
    progress
}

#[inline(always)]
fn iterate_iovec(
    iter: *mut iov_iter,
    mut len: u64,
    r#priv: *mut (),
    priv2: *mut (),
    step: Option<unsafe extern "C" fn(*mut (), u64, u64, *mut (), *mut ()) -> u64>,
) -> u64 {
    let mut p: *const iovec = unsafe {
        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.__iov
    };
    let mut progress: u64 = 0;
    let mut skip: u64 = unsafe { (*iter).iov_offset };
    loop {
        let mut remain: u64 = 0;
        let mut consumed: u64 = 0;
        let mut __v0: u64;
        let __UNIQUE_ID_x__564: u64 = len;
        let __UNIQUE_ID_y__565: u64 = unsafe { (*p).iov_len.wrapping_sub(skip) };
        if __types_ok!(__UNIQUE_ID_x__564, __UNIQUE_ID_y__565) == 0 {
            unsafe { __compiletime_assert_566() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__564 < __UNIQUE_ID_y__565 {
            __UNIQUE_ID_x__564
        } else {
            __UNIQUE_ID_y__565
        };
        let part: u64 = __v0;
        if likely__2!(part) != 0 {
            remain = unsafe {
                step
                    .unwrap()(
                    ((*p).iov_base as *const u8).wrapping_offset(skip as isize)
                        as *mut (),
                    progress,
                    part,
                    r#priv,
                    priv2,
                )
            };
            consumed = part.wrapping_sub(remain);
            progress = progress.wrapping_add(consumed);
            skip = skip.wrapping_add(consumed);
            len = len.wrapping_sub(consumed);
            if skip < unsafe { (*p).iov_len } {
                break;
            }
        }
        p = p.wrapping_offset(1 as isize);
        skip = 0;
        if len == 0 {
            break;
        }
    }
    unsafe {
        (*iter).__slate_anon_5.nr_segs = (*iter).__slate_anon_5.nr_segs
            .wrapping_sub(
                (p
                    .offset_from(
                        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.__iov
                            as *const iovec,
                    ) as i64) as u64,
            );
        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.__iov = p;
        (*iter).iov_offset = skip;
        (*iter).__slate_anon_4.__slate_anon_1.count = (*iter).__slate_anon_4.__slate_anon_1.count
            .wrapping_sub(progress);
    }
    progress
}

#[inline(always)]
fn iterate_kvec(
    iter: *mut iov_iter,
    mut len: u64,
    r#priv: *mut (),
    priv2: *mut (),
    step: Option<unsafe extern "C" fn(*mut (), u64, u64, *mut (), *mut ()) -> u64>,
) -> u64 {
    let mut p: *const kvec = unsafe {
        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.kvec
    };
    let mut progress: u64 = 0;
    let mut skip: u64 = unsafe { (*iter).iov_offset };
    loop {
        let mut remain: u64 = 0;
        let mut consumed: u64 = 0;
        let mut __v0: u64;
        let __UNIQUE_ID_x__567: u64 = len;
        let __UNIQUE_ID_y__568: u64 = unsafe { (*p).iov_len.wrapping_sub(skip) };
        if __types_ok!(__UNIQUE_ID_x__567, __UNIQUE_ID_y__568) == 0 {
            unsafe { __compiletime_assert_569() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__567 < __UNIQUE_ID_y__568 {
            __UNIQUE_ID_x__567
        } else {
            __UNIQUE_ID_y__568
        };
        let part: u64 = __v0;
        if likely__2!(part) != 0 {
            remain = unsafe {
                step
                    .unwrap()(
                    ((*p).iov_base as *const u8).wrapping_offset(skip as isize)
                        as *mut (),
                    progress,
                    part,
                    r#priv,
                    priv2,
                )
            };
            consumed = part.wrapping_sub(remain);
            progress = progress.wrapping_add(consumed);
            skip = skip.wrapping_add(consumed);
            len = len.wrapping_sub(consumed);
            if skip < unsafe { (*p).iov_len } {
                break;
            }
        }
        p = p.wrapping_offset(1 as isize);
        skip = 0;
        if len == 0 {
            break;
        }
    }
    unsafe {
        (*iter).__slate_anon_5.nr_segs = (*iter).__slate_anon_5.nr_segs
            .wrapping_sub(
                (p
                    .offset_from(
                        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.kvec
                            as *const kvec,
                    ) as i64) as u64,
            );
        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.kvec = p;
        (*iter).iov_offset = skip;
        (*iter).__slate_anon_4.__slate_anon_1.count = (*iter).__slate_anon_4.__slate_anon_1.count
            .wrapping_sub(progress);
    }
    progress
}

#[inline(always)]
fn iterate_bvec(
    iter: *mut iov_iter,
    mut len: u64,
    r#priv: *mut (),
    priv2: *mut (),
    step: Option<unsafe extern "C" fn(*mut (), u64, u64, *mut (), *mut ()) -> u64>,
) -> u64 {
    let mut p: *const bio_vec = unsafe {
        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec
    };
    let mut progress: u64 = 0;
    let mut skip: u64 = unsafe { (*iter).iov_offset };
    loop {
        let mut remain: u64 = 0;
        let mut consumed: u64 = 0;
        let offset: u64 = unsafe { ((*p).bv_offset as u64).wrapping_add(skip) };
        let mut part: u64 = 0;
        let kaddr: *mut () = kmap_local_page(
            unsafe {
                (*p).bv_page.wrapping_offset((offset / PAGE_SIZE!()) as isize)
                    as *const page
            },
        );
        let mut __v0: u64;
        let __UNIQUE_ID_x__570: u64 = len;
        let __UNIQUE_ID_y__571: u64 = unsafe { ((*p).bv_len as u64).wrapping_sub(skip) };
        let __UNIQUE_ID_z__572: u64 = PAGE_SIZE!().wrapping_sub(offset % PAGE_SIZE!())
            as u64;
        if __types_ok3__3!(__UNIQUE_ID_x__570, __UNIQUE_ID_y__571, __UNIQUE_ID_z__572)
            == 0 {
            unsafe { __compiletime_assert_573() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__570
            < if __UNIQUE_ID_y__571 < __UNIQUE_ID_z__572 {
                __UNIQUE_ID_y__571
            } else {
                __UNIQUE_ID_z__572
            } {
            __UNIQUE_ID_x__570
        } else if __UNIQUE_ID_y__571 < __UNIQUE_ID_z__572 {
            __UNIQUE_ID_y__571
        } else {
            __UNIQUE_ID_z__572
        };
        part = __v0;
        remain = unsafe {
            step
                .unwrap()(
                (kaddr as *const u8).wrapping_offset((offset % PAGE_SIZE!()) as isize)
                    as *mut (),
                progress,
                part,
                r#priv,
                priv2,
            )
        };
        if __same_type!() != 0 {
            unsafe { __compiletime_assert_574() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __kunmap_local(kaddr as *const ());
        consumed = part.wrapping_sub(remain);
        len = len.wrapping_sub(consumed);
        progress = progress.wrapping_add(consumed);
        skip = skip.wrapping_add(consumed);
        if skip >= unsafe { (*p).bv_len as u64 } {
            skip = 0;
            p = p.wrapping_offset(1 as isize);
        }
        if remain != 0 {
            break;
        }
        if len == 0 {
            break;
        }
    }
    unsafe {
        (*iter).__slate_anon_5.nr_segs = (*iter).__slate_anon_5.nr_segs
            .wrapping_sub(
                (p
                    .offset_from(
                        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec
                            as *const bio_vec,
                    ) as i64) as u64,
            );
        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec = p;
        (*iter).iov_offset = skip;
        (*iter).__slate_anon_4.__slate_anon_1.count = (*iter).__slate_anon_4.__slate_anon_1.count
            .wrapping_sub(progress);
    }
    progress
}

#[inline(always)]
fn iterate_folioq(
    iter: *mut iov_iter,
    mut len: u64,
    r#priv: *mut (),
    priv2: *mut (),
    step: Option<unsafe extern "C" fn(*mut (), u64, u64, *mut (), *mut ()) -> u64>,
) -> u64 {
    let mut folioq: *const folio_queue = unsafe {
        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.folioq
    };
    let mut slot: u32 = unsafe { (*iter).__slate_anon_5.folioq_slot as u32 };
    let mut progress: u64 = 0;
    let mut skip: u64 = unsafe { (*iter).iov_offset };
    if slot == folioq_nr_slots(folioq) {
        // The iterator may have been extended.
        folioq = unsafe { (*folioq).next as *const folio_queue };
        slot = 0;
    }
    loop {
        let folio: *mut folio = folioq_folio(folioq, slot);
        let mut part: u64 = 0;
        let mut remain: u64 = 0;
        let mut consumed: u64 = 0;
        let mut fsize: u64 = 0;
        let mut base: *mut () = core::ptr::null_mut();
        if ::slate_support::opaque_is_null(folio) {
            break;
        }
        fsize = folioq_folio_size(folioq, slot);
        if skip < fsize {
            base = kmap_local_folio(folio as *const folio, skip);
            let mut __v1: u64;
            let __UNIQUE_ID_x__575: u64 = len
                .wrapping_add(0)
                .wrapping_add(0)
                .wrapping_add(0);
            let __UNIQUE_ID_y__576: u64 = PAGE_SIZE!()
                .wrapping_sub(skip % PAGE_SIZE!())
                .wrapping_add(0)
                .wrapping_add(0)
                .wrapping_add(0);
            if __types_ok!(__UNIQUE_ID_x__575, __UNIQUE_ID_y__576) == 0 {
                unsafe { __compiletime_assert_577() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_x__575 < __UNIQUE_ID_y__576 {
                __UNIQUE_ID_x__575
            } else {
                __UNIQUE_ID_y__576
            };
            part = __v1;
            remain = unsafe { step.unwrap()(base, progress, part, r#priv, priv2) };
            if __same_type!() != 0 {
                unsafe { __compiletime_assert_578() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __kunmap_local(base as *const ());
            consumed = part.wrapping_sub(remain);
            len = len.wrapping_sub(consumed);
            progress = progress.wrapping_add(consumed);
            skip = skip.wrapping_add(consumed);
        }
        if skip >= fsize {
            skip = 0;
            slot = slot.wrapping_add(1);
            if slot == folioq_nr_slots(folioq)
                && !::slate_support::opaque_is_null(unsafe { (*folioq).next }) {
                folioq = unsafe { (*folioq).next as *const folio_queue };
                slot = 0;
            }
        }
        if remain != 0 {
            break;
        }
        if len == 0 {
            break;
        }
    }
    unsafe {
        (*iter).__slate_anon_5.folioq_slot = slot as u8;
        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.folioq = folioq;
        (*iter).iov_offset = skip;
        (*iter).__slate_anon_4.__slate_anon_1.count = (*iter).__slate_anon_4.__slate_anon_1.count
            .wrapping_sub(progress);
    }
    progress
}

#[inline(always)]
fn iterate_xarray(
    iter: *mut iov_iter,
    mut len: u64,
    r#priv: *mut (),
    priv2: *mut (),
    step: Option<unsafe extern "C" fn(*mut (), u64, u64, *mut (), *mut ()) -> u64>,
) -> u64 {
    let mut folio: *mut folio = core::ptr::null_mut();
    let mut progress: u64 = 0;
    let start: i64 = unsafe {
        ((*iter).__slate_anon_5.xarray_start as u64).wrapping_add((*iter).iov_offset)
            as i64
    };
    let index: u64 = (start as u64) / PAGE_SIZE!();
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = unsafe { (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.xarray };
        __t0.xa_index = index;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    rcu_read_lock();
    folio = unsafe { xas_find(core::ptr::addr_of_mut!(xas), !0u64) as *mut folio };
    '__slate_break_0: while !::slate_support::opaque_is_null(folio) {
        let mut remain: u64 = 0;
        let mut consumed: u64 = 0;
        let mut offset: u64 = 0;
        let mut part: u64 = 0;
        let mut flen: u64 = 0;
        if !xas_retry(core::ptr::addr_of_mut!(xas), folio as *const ()) {
            let mut __v1: i64;
            let __ret_warn_on: i32 = xa_is_value(folio as *const ()) as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                unsafe {
                    core::arch::asm!(
                        "579: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 579b - ., 3; .popsection\n# {0}",
                        const 579i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_iterate_xarray_2,
                        sym __slate_asm_string_iterate_xarray_3,
                        const 219i32,
                        const 2305i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "580: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 580b - ., 4; .popsection\n# {0}",
                        const 580i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            __v1 = (__ret_warn_on != 0) as i64;
            if __v1 != 0 {
                break '__slate_break_0;
            }
            let mut __v4: i64;
            let __ret_warn_on: i32 = folio_test_hugetlb(folio as *const folio) as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                unsafe {
                    core::arch::asm!(
                        "581: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 581b - ., 3; .popsection\n# {0}",
                        const 581i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_iterate_xarray_5,
                        sym __slate_asm_string_iterate_xarray_6,
                        const 221i32,
                        const 2305i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "582: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 582b - ., 4; .popsection\n# {0}",
                        const 582i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            __v4 = (__ret_warn_on != 0) as i64;
            if __v4 != 0 {
                break '__slate_break_0;
            }
            offset = offset_in_folio!(folio, (start as u64).wrapping_add(progress));
            let mut __v7: u64;
            let __UNIQUE_ID_x__583: u64 = folio_size(folio as *const folio)
                .wrapping_sub(offset);
            let __UNIQUE_ID_y__584: u64 = len;
            if __types_ok!(__UNIQUE_ID_x__583, __UNIQUE_ID_y__584) == 0 {
                unsafe { __compiletime_assert_585() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v7 = if __UNIQUE_ID_x__583 < __UNIQUE_ID_y__584 {
                __UNIQUE_ID_x__583
            } else {
                __UNIQUE_ID_y__584
            };
            flen = __v7;
            while flen != 0 {
                let base: *mut () = kmap_local_folio(folio as *const folio, offset);
                part = min_t!(
                    u64,
                    flen,
                    PAGE_SIZE!().wrapping_sub(offset_in_page!(offset))
                );
                remain = unsafe { step.unwrap()(base, progress, part, r#priv, priv2) };
                if __same_type!() != 0 {
                    unsafe { __compiletime_assert_588() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __kunmap_local(base as *const ());
                consumed = part.wrapping_sub(remain);
                progress = progress.wrapping_add(consumed);
                len = len.wrapping_sub(consumed);
                if remain != 0 || len == 0 {
                    break '__slate_break_0;
                }
                flen = flen.wrapping_sub(consumed);
                offset = offset.wrapping_add(consumed);
            }
        }
        folio = xas_next_entry(core::ptr::addr_of_mut!(xas), !0u64) as *mut folio;
    }
    rcu_read_unlock();
    unsafe {
        (*iter).iov_offset = (*iter).iov_offset.wrapping_add(progress);
        (*iter).__slate_anon_4.__slate_anon_1.count = (*iter).__slate_anon_4.__slate_anon_1.count
            .wrapping_sub(progress);
    }
    progress
}

#[inline(always)]
fn iterate_discard(
    iter: *mut iov_iter,
    len: u64,
    r#priv: *mut (),
    priv2: *mut (),
    step: Option<unsafe extern "C" fn(*mut (), u64, u64, *mut (), *mut ()) -> u64>,
) -> u64 {
    let progress: u64 = len;
    unsafe {
        (*iter).__slate_anon_4.__slate_anon_1.count = (*iter).__slate_anon_4.__slate_anon_1.count
            .wrapping_sub(progress);
    }
    progress
}

#[inline(always)]
fn iterate_and_advance2(
    iter: *mut iov_iter,
    mut len: u64,
    r#priv: *mut (),
    priv2: *mut (),
    ustep: Option<unsafe extern "C" fn(*mut (), u64, u64, *mut (), *mut ()) -> u64>,
    step: Option<unsafe extern "C" fn(*mut (), u64, u64, *mut (), *mut ()) -> u64>,
) -> u64 {
    if unlikely!((unsafe { (*iter).__slate_anon_4.__slate_anon_1.count }) < len) != 0 {
        len = unsafe { (*iter).__slate_anon_4.__slate_anon_1.count };
    }
    if unlikely!(!(len != 0)) != 0 {
        return 0;
    }
    if likely!(iter_is_ubuf(iter as *const iov_iter)) != 0 {
        return iterate_ubuf(iter, len, r#priv, priv2, ustep);
    }
    if likely!(iter_is_iovec(iter as *const iov_iter)) != 0 {
        return iterate_iovec(iter, len, r#priv, priv2, ustep);
    }
    if iov_iter_is_bvec(iter as *const iov_iter) {
        return iterate_bvec(iter, len, r#priv, priv2, step);
    }
    if iov_iter_is_kvec(iter as *const iov_iter) {
        return iterate_kvec(iter, len, r#priv, priv2, step);
    }
    if iov_iter_is_folioq(iter as *const iov_iter) {
        return iterate_folioq(iter, len, r#priv, priv2, step);
    }
    if iov_iter_is_xarray(iter as *const iov_iter) {
        return iterate_xarray(iter, len, r#priv, priv2, step);
    }
    iterate_discard(iter, len, r#priv, priv2, step)
}

#[inline(always)]
fn iterate_and_advance(
    iter: *mut iov_iter,
    len: u64,
    r#priv: *mut (),
    ustep: Option<unsafe extern "C" fn(*mut (), u64, u64, *mut (), *mut ()) -> u64>,
    step: Option<unsafe extern "C" fn(*mut (), u64, u64, *mut (), *mut ()) -> u64>,
) -> u64 {
    iterate_and_advance2(iter, len, r#priv, core::ptr::null_mut::<()>(), ustep, step)
}

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.copy_to_user_iter")]
extern "C" fn copy_to_user_iter(
    iter_to: *mut (),
    progress: u64,
    mut len: u64,
    mut from: *mut (),
    priv2: *mut (),
) -> u64 {
    if should_fail_usercopy() {
        return len;
    }
    if access_ok!(iter_to, len) != 0 {
        from = unsafe {
            (from as *const u8).wrapping_offset(progress as isize) as *mut ()
        };
        instrument_copy_to_user(iter_to, from as *const (), len);
        len = raw_copy_to_user(iter_to, from as *const (), len);
    }
    len
}

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.copy_to_user_iter_nofault")]
extern "C" fn copy_to_user_iter_nofault(
    iter_to: *mut (),
    progress: u64,
    len: u64,
    mut from: *mut (),
    priv2: *mut (),
) -> u64 {
    let mut res: i64 = 0;
    if should_fail_usercopy() {
        return len;
    }
    from = unsafe { (from as *const u8).wrapping_offset(progress as isize) as *mut () };
    res = unsafe { copy_to_user_nofault(iter_to, from as *const (), len) };
    if res < 0 { len } else { res as u64 }
}

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.copy_from_user_iter")]
extern "C" fn copy_from_user_iter(
    mut iter_from: *mut (),
    progress: u64,
    len: u64,
    mut to: *mut (),
    priv2: *mut (),
) -> u64 {
    let mut res: u64 = len;
    if should_fail_usercopy() {
        return len;
    }
    if can_do_masked_user_access!() != 0 {
        iter_from = mask_user_address(iter_from as *const ());
    } else {
        if access_ok!(iter_from, len) == 0 {
            return res;
        }
        // Ensure that bad access_ok() speculation will not
        // lead to nasty side effects *after* the copy is
        // finished:
        unsafe {
            core::arch::asm!(
                "# ALT: oldinstr\n771:\n\t\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte (20*32+ 2)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tlfence\n775:\n.popsection\n",
                options(nostack, att_syntax),
            );
        }
    }
    to = unsafe { (to as *const u8).wrapping_offset(progress as isize) as *mut () };
    instrument_copy_from_user_before(to as *const (), iter_from as *const (), len);
    res = raw_copy_from_user(to, iter_from as *const (), len);
    instrument_copy_from_user_after(to as *const (), iter_from as *const (), len, res);
    res
}

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.memcpy_to_iter")]
extern "C" fn memcpy_to_iter(
    iter_to: *mut (),
    progress: u64,
    len: u64,
    from: *mut (),
    priv2: *mut (),
) -> u64 {
    unsafe {
        memcpy(
            iter_to,
            ((from as *const u8).wrapping_offset(progress as isize) as *mut ())
                as *const (),
            len,
        )
    };
    0
}

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.memcpy_from_iter")]
extern "C" fn memcpy_from_iter(
    iter_from: *mut (),
    progress: u64,
    len: u64,
    to: *mut (),
    priv2: *mut (),
) -> u64 {
    unsafe {
        memcpy(
            (to as *const u8).wrapping_offset(progress as isize) as *mut (),
            iter_from as *const (),
            len,
        )
    };
    0
}

// fault_in_iov_iter_readable - fault in iov iterator for reading
// @i: iterator
// @size: maximum length
//
// Fault in one or more iovecs of the given iov_iter, to a maximum length of
// @size.  For each iovec, fault in each page that constitutes the iovec.
//
// Returns the number of bytes not faulted in (like copy_to_user() and
// copy_from_user()).
//
// Always returns 0 for non-userspace iterators.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_fault_in_iov_iter_readable_598: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const iov_iter, u64) -> u64>, *mut ()>(
        Some(fault_in_iov_iter_readable),
    )
};

// fault_in_iov_iter_writeable - fault in iov iterator for writing
// @i: iterator
// @size: maximum length
//
// Faults in the iterator using get_user_pages(), i.e., without triggering
// hardware page faults.  This is primarily useful when we already know that
// some or all of the pages in @i aren't in memory.
//
// Returns the number of bytes not faulted in, like copy_to_user() and
// copy_from_user().
//
// Always returns 0 for non-user-space iterators.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_fault_in_iov_iter_writeable_608: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const iov_iter, u64) -> u64>, *mut ()>(
        Some(fault_in_iov_iter_writeable),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_init")]
extern "C" fn iov_iter_init(
    i: *mut iov_iter,
    direction: u32,
    iov: *const iovec,
    nr_segs: u64,
    count: u64,
) {
    let mut __slate_compound_2: iov_iter = unsafe { core::mem::zeroed() };
    let __ret_warn_on: i32 = (direction & (!(READ | WRITE) as u32) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "609: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 609b - ., 3; .popsection\n# {0}",
                const 609i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_iov_iter_init_0,
                sym __slate_asm_string_iov_iter_init_1,
                const 178i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "610: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 610b - ., 4; .popsection\n# {0}",
                const 610i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        *i = *{
            __slate_compound_2 = {
                let mut __t0: iov_iter = core::mem::zeroed();
                __t0.iter_type = ITER_IOVEC as u8;
                __t0.nofault = false;
                __t0.data_source = direction != 0;
                __t0.iov_offset = 0u64;
                __t0.__slate_anon_4 = {
                    let mut __t1: __SlateRecord_uio_h_58 = core::mem::zeroed();
                    __t1.__slate_anon_1 = __SlateRecord_uio_h_65 {
                        __slate_anon_0: __SlateRecord_uio_h_66 {
                            __iov: iov,
                        },
                        count: count,
                    };
                    __t1
                };
                __t0.__slate_anon_5 = __SlateRecord_uio_h_78 {
                    nr_segs: nr_segs,
                };
                __t0
            };
            core::ptr::addr_of_mut!(__slate_compound_2)
        };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_init_611: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, u32, *const iovec, u64, u64)>, *mut ()>(
        Some(iov_iter_init),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter._copy_to_iter")]
extern "C" fn _copy_to_iter(addr: *const (), bytes: u64, i: *mut iov_iter) -> u64 {
    let mut __v0: i64;
    let __ret_warn_on: i32 = unsafe { (*i).data_source as i32 };
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "612: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 612b - ., 3; .popsection\n# {0}",
                const 612i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string__copy_to_iter_1,
                sym __slate_asm_string__copy_to_iter_2,
                const 193i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "613: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 613b - ., 4; .popsection\n# {0}",
                const 613i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return 0;
    }
    if user_backed_iter(i as *const iov_iter) {
        might_fault();
    }
    iterate_and_advance(
        i,
        bytes,
        addr as *mut (),
        Some(copy_to_user_iter),
        Some(memcpy_to_iter),
    )
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__copy_to_iter_614: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const (), u64, *mut iov_iter) -> u64>, *mut ()>(
        Some(_copy_to_iter),
    )
};

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.copy_to_user_iter_mc")]
extern "C" fn copy_to_user_iter_mc(
    iter_to: *mut (),
    progress: u64,
    mut len: u64,
    mut from: *mut (),
    priv2: *mut (),
) -> u64 {
    if access_ok!(iter_to, len) != 0 {
        from = unsafe {
            (from as *const u8).wrapping_offset(progress as isize) as *mut ()
        };
        instrument_copy_to_user(iter_to, from as *const (), len);
        len = unsafe { copy_mc_to_user(iter_to, from as *const (), len as u32) };
    }
    len
}

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.memcpy_to_iter_mc")]
extern "C" fn memcpy_to_iter_mc(
    iter_to: *mut (),
    progress: u64,
    len: u64,
    from: *mut (),
    priv2: *mut (),
) -> u64 {
    unsafe {
        copy_mc_to_kernel(
            iter_to,
            ((from as *const u8).wrapping_offset(progress as isize) as *mut ())
                as *const (),
            len as u32,
        )
    }
}

/// _copy_mc_to_iter - copy to iter with source memory error exception handling
/// @addr: source kernel address
/// @bytes: total transfer length
/// @i: destination iterator
///
/// The pmem driver deploys this for the dax operation
/// (dax_copy_to_iter()) for dax reads (bypass page-cache and the
/// block-layer). Upon #MC read(2) aborts and returns EIO or the bytes
/// successfully copied.
///
/// The main differences between this and typical _copy_to_iter().
///
/// * Typical tail/residue handling after a fault retries the copy
///   byte-by-byte until the fault happens again. Re-triggering machine
///   checks is potentially fatal so the implementation uses source
///   alignment and poison alignment assumptions to avoid re-triggering
///   hardware exceptions.
///
/// * ITER_KVEC and ITER_BVEC can return short copies.  Compare to
///   copy_to_iter() where only ITER_IOVEC attempts might return a short copy.
///
/// Return: number of bytes copied (may be %0)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter._copy_mc_to_iter")]
extern "C" fn _copy_mc_to_iter(addr: *const (), bytes: u64, i: *mut iov_iter) -> u64 {
    let mut __v0: i64;
    let __ret_warn_on: i32 = unsafe { (*i).data_source as i32 };
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "615: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 615b - ., 3; .popsection\n# {0}",
                const 615i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string__copy_mc_to_iter_1,
                sym __slate_asm_string__copy_mc_to_iter_2,
                const 248i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "616: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 616b - ., 4; .popsection\n# {0}",
                const 616i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return 0;
    }
    if user_backed_iter(i as *const iov_iter) {
        might_fault();
    }
    iterate_and_advance(
        i,
        bytes,
        addr as *mut (),
        Some(copy_to_user_iter_mc),
        Some(memcpy_to_iter_mc),
    )
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__copy_mc_to_iter_617: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const (), u64, *mut iov_iter) -> u64>, *mut ()>(
        Some(_copy_mc_to_iter),
    )
};

#[inline(always)]
fn __copy_from_iter(addr: *mut (), bytes: u64, i: *mut iov_iter) -> u64 {
    iterate_and_advance(
        i,
        bytes,
        addr,
        Some(copy_from_user_iter),
        Some(memcpy_from_iter),
    )
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter._copy_from_iter")]
extern "C" fn _copy_from_iter(addr: *mut (), bytes: u64, i: *mut iov_iter) -> u64 {
    let mut __v0: i64;
    let __ret_warn_on: i32 = !unsafe { (*i).data_source } as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "618: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 618b - ., 3; .popsection\n# {0}",
                const 618i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string__copy_from_iter_1,
                sym __slate_asm_string__copy_from_iter_2,
                const 267i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "619: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 619b - ., 4; .popsection\n# {0}",
                const 619i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return 0;
    }
    if user_backed_iter(i as *const iov_iter) {
        might_fault();
    }
    __copy_from_iter(addr, bytes, i)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__copy_from_iter_620: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u64, *mut iov_iter) -> u64>, *mut ()>(
        Some(_copy_from_iter),
    )
};

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.copy_from_user_iter_nocache")]
extern "C" fn copy_from_user_iter_nocache(
    iter_from: *mut (),
    progress: u64,
    len: u64,
    to: *mut (),
    priv2: *mut (),
) -> u64 {
    copy_from_user_inatomic_nontemporal(
        unsafe { (to as *const u8).wrapping_offset(progress as isize) as *mut () },
        iter_from as *const (),
        len as u32,
    ) as u64
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter._copy_from_iter_nocache")]
extern "C" fn _copy_from_iter_nocache(
    addr: *mut (),
    bytes: u64,
    i: *mut iov_iter,
) -> u64 {
    let mut __v0: i64;
    let __ret_warn_on: i32 = !unsafe { (*i).data_source } as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "621: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 621b - ., 3; .popsection\n# {0}",
                const 621i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string__copy_from_iter_nocache_1,
                sym __slate_asm_string__copy_from_iter_nocache_2,
                const 285i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "622: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 622b - ., 4; .popsection\n# {0}",
                const 622i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return 0;
    }
    iterate_and_advance(
        i,
        bytes,
        addr,
        Some(copy_from_user_iter_nocache),
        Some(memcpy_from_iter),
    )
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__copy_from_iter_nocache_623: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u64, *mut iov_iter) -> u64>, *mut ()>(
        Some(_copy_from_iter_nocache),
    )
};

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.copy_from_user_iter_flushcache")]
extern "C" fn copy_from_user_iter_flushcache(
    iter_from: *mut (),
    progress: u64,
    len: u64,
    to: *mut (),
    priv2: *mut (),
) -> u64 {
    copy_from_user_flushcache(
        unsafe { (to as *const u8).wrapping_offset(progress as isize) as *mut () },
        iter_from as *const (),
        len,
    )
}

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.memcpy_from_iter_flushcache")]
extern "C" fn memcpy_from_iter_flushcache(
    iter_from: *mut (),
    progress: u64,
    len: u64,
    to: *mut (),
    priv2: *mut (),
) -> u64 {
    memcpy_flushcache(
        unsafe { (to as *const u8).wrapping_offset(progress as isize) as *mut () },
        iter_from as *const (),
        len,
    );
    0
}

/// _copy_from_iter_flushcache - write destination through cpu cache
/// @addr: destination kernel address
/// @bytes: total transfer length
/// @i: source iterator
///
/// The pmem driver arranges for filesystem-dax to use this facility via
/// dax_copy_from_iter() for ensuring that writes to persistent memory
/// are flushed through the CPU cache. It is differentiated from
/// _copy_from_iter_nocache() in that guarantees all data is flushed for
/// all iterator types. The _copy_from_iter_nocache() only attempts to
/// bypass the cache for the ITER_IOVEC case, and on some archs may use
/// instructions that strand dirty-data in the cache.
///
/// Return: number of bytes copied (may be %0)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter._copy_from_iter_flushcache")]
extern "C" fn _copy_from_iter_flushcache(
    addr: *mut (),
    bytes: u64,
    i: *mut iov_iter,
) -> u64 {
    let mut __v0: i64;
    let __ret_warn_on: i32 = !unsafe { (*i).data_source } as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "624: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 624b - ., 3; .popsection\n# {0}",
                const 624i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string__copy_from_iter_flushcache_1,
                sym __slate_asm_string__copy_from_iter_flushcache_2,
                const 328i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "625: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 625b - ., 4; .popsection\n# {0}",
                const 625i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return 0;
    }
    iterate_and_advance(
        i,
        bytes,
        addr,
        Some(copy_from_user_iter_flushcache),
        Some(memcpy_from_iter_flushcache),
    )
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__copy_from_iter_flushcache_626: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u64, *mut iov_iter) -> u64>, *mut ()>(
        Some(_copy_from_iter_flushcache),
    )
};

fn page_copy_sane(page: *mut page, offset: u64, n: u64) -> bool {
    let mut head: *mut page = core::ptr::null_mut();
    let mut v: u64 = n.wrapping_add(offset);
    // The general case needs to access the page order in order
    // to compute the page size.
    // However, we mostly deal with order-0 pages and thus can
    // avoid a possible cache line miss for requests that fit all
    // page orders.
    if n <= v && v <= PAGE_SIZE!() {
        return true;
    }
    head = compound_head!(page);
    v = v
        .wrapping_add(
            ((unsafe { page.offset_from(head as *mut page) as i64 }) << PAGE_SHIFT)
                as u64,
        );
    let mut __v0: i64;
    let __ret_warn_on: i32 = (n > v || v > page_size(head as *const page)) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "627: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 627b - ., 3; .popsection\n# {0}",
                const 627i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_page_copy_sane_1,
                sym __slate_asm_string_page_copy_sane_2,
                const 356i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "628: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 628b - ., 4; .popsection\n# {0}",
                const 628i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return false;
    }
    true
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_copy_page_to_iter_635: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut page, u64, u64, *mut iov_iter) -> u64>, *mut ()>(
        Some(copy_page_to_iter),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_copy_page_to_iter_nofault_642: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut page, u32, u64, *mut iov_iter) -> u64>, *mut ()>(
        Some(copy_page_to_iter_nofault),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_copy_page_from_iter_647: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut page, u64, u64, *mut iov_iter) -> u64>, *mut ()>(
        Some(copy_page_from_iter),
    )
};

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.zero_to_user_iter")]
extern "C" fn zero_to_user_iter(
    iter_to: *mut (),
    progress: u64,
    len: u64,
    r#priv: *mut (),
    priv2: *mut (),
) -> u64 {
    clear_user(iter_to, len)
}

#[inline(always)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.zero_to_iter")]
extern "C" fn zero_to_iter(
    iter_to: *mut (),
    progress: u64,
    len: u64,
    r#priv: *mut (),
    priv2: *mut (),
) -> u64 {
    unsafe { memset(iter_to, 0i32, len) };
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_zero")]
extern "C" fn iov_iter_zero(bytes: u64, i: *mut iov_iter) -> u64 {
    iterate_and_advance(
        i,
        bytes,
        core::ptr::null_mut::<()>(),
        Some(zero_to_user_iter),
        Some(zero_to_iter),
    )
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_zero_648: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u64, *mut iov_iter) -> u64>, *mut ()>(
        Some(iov_iter_zero),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_copy_folio_from_iter_atomic_652: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut folio, u64, u64, *mut iov_iter) -> u64>, *mut ()>(
        Some(copy_folio_from_iter_atomic),
    )
};

fn iov_iter_bvec_advance(i: *mut iov_iter, mut size: u64) {
    let mut bvec: *const bio_vec = core::ptr::null();
    let mut end: *const bio_vec = core::ptr::null();
    if (unsafe { (*i).__slate_anon_4.__slate_anon_1.count }) == 0 {
        return;
    }
    unsafe {
        (*i).__slate_anon_4.__slate_anon_1.count = (*i).__slate_anon_4.__slate_anon_1.count
            .wrapping_sub(size);
    }
    size = size.wrapping_add(unsafe { (*i).iov_offset });
    bvec = unsafe { (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec };
    end = bvec.wrapping_offset(unsafe { (*i).__slate_anon_5.nr_segs as isize });
    while bvec < end {
        if likely!(size < unsafe { (*bvec).bv_len as u64 }) != 0 {
            break;
        }
        size = size.wrapping_sub(unsafe { (*bvec).bv_len as u64 });
        bvec = bvec.wrapping_offset(1 as isize);
    }
    unsafe {
        (*i).iov_offset = size;
        (*i).__slate_anon_5.nr_segs = (*i).__slate_anon_5.nr_segs
            .wrapping_sub(
                (bvec
                    .offset_from(
                        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec
                            as *const bio_vec,
                    ) as i64) as u64,
            );
        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec = bvec;
    }
}

fn iov_iter_iovec_advance(i: *mut iov_iter, mut size: u64) {
    let mut iov: *const iovec = core::ptr::null();
    let mut end: *const iovec = core::ptr::null();
    if (unsafe { (*i).__slate_anon_4.__slate_anon_1.count }) == 0 {
        return;
    }
    unsafe {
        (*i).__slate_anon_4.__slate_anon_1.count = (*i).__slate_anon_4.__slate_anon_1.count
            .wrapping_sub(size);
    }
    size = size
        .wrapping_add(unsafe { (*i).iov_offset }); // from beginning of current segment
    iov = iter_iov(i as *const iov_iter);
    end = iov.wrapping_offset(unsafe { (*i).__slate_anon_5.nr_segs as isize });
    while iov < end {
        if likely!(size < unsafe { (*iov).iov_len }) != 0 {
            break;
        }
        size = size.wrapping_sub(unsafe { (*iov).iov_len });
        iov = iov.wrapping_offset(1 as isize);
    }
    unsafe {
        (*i).iov_offset = size;
    }
    let __v1: i64 = unsafe {
        iov.offset_from(iter_iov(i as *const iov_iter) as *const iovec) as i64
    };
    unsafe {
        (*i).__slate_anon_5.nr_segs = (*i).__slate_anon_5.nr_segs
            .wrapping_sub(__v1 as u64);
        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.__iov = iov;
    }
}

fn iov_iter_folioq_advance(i: *mut iov_iter, mut size: u64) {
    let mut folioq: *const folio_queue = unsafe {
        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.folioq
    };
    let mut slot: u32 = unsafe { (*i).__slate_anon_5.folioq_slot as u32 };
    if (unsafe { (*i).__slate_anon_4.__slate_anon_1.count }) == 0 {
        return;
    }
    unsafe {
        (*i).__slate_anon_4.__slate_anon_1.count = (*i).__slate_anon_4.__slate_anon_1.count
            .wrapping_sub(size);
    }
    if slot >= folioq_nr_slots(folioq) {
        folioq = unsafe { (*folioq).next as *const folio_queue };
        slot = 0;
    }
    size = size
        .wrapping_add(unsafe { (*i).iov_offset }); // From beginning of current segment.
    loop {
        let fsize: u64 = folioq_folio_size(folioq, slot);
        if likely!(size < fsize) != 0 {
            break;
        }
        size = size.wrapping_sub(fsize);
        slot = slot.wrapping_add(1);
        if slot >= folioq_nr_slots(folioq)
            && !::slate_support::opaque_is_null(unsafe { (*folioq).next }) {
            folioq = unsafe { (*folioq).next as *const folio_queue };
            slot = 0;
        }
        if size == 0 {
            break;
        }
    }
    unsafe {
        (*i).iov_offset = size;
        (*i).__slate_anon_5.folioq_slot = slot as u8;
        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.folioq = folioq;
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_advance")]
extern "C" fn iov_iter_advance(i: *mut iov_iter, mut size: u64) {
    if unlikely!((unsafe { (*i).__slate_anon_4.__slate_anon_1.count }) < size) != 0 {
        size = unsafe { (*i).__slate_anon_4.__slate_anon_1.count };
    }
    if likely!(iter_is_ubuf(i as *const iov_iter)) != 0
        || unlikely!(iov_iter_is_xarray(i as *const iov_iter)) != 0 {
        unsafe {
            (*i).iov_offset = (*i).iov_offset.wrapping_add(size);
            (*i).__slate_anon_4.__slate_anon_1.count = (*i).__slate_anon_4.__slate_anon_1.count
                .wrapping_sub(size);
        }
    } else {
        if ((iter_is_iovec(i as *const iov_iter)
            || iov_iter_is_kvec(i as *const iov_iter)) as i64) != 0 {
            // iovec and kvec have identical layouts
            iov_iter_iovec_advance(i, size);
        } else {
            if iov_iter_is_bvec(i as *const iov_iter) {
                iov_iter_bvec_advance(i, size);
            } else {
                if iov_iter_is_folioq(i as *const iov_iter) {
                    iov_iter_folioq_advance(i, size);
                } else {
                    if iov_iter_is_discard(i as *const iov_iter) {
                        unsafe {
                            (*i).__slate_anon_4.__slate_anon_1.count = (*i).__slate_anon_4.__slate_anon_1.count
                                .wrapping_sub(size);
                        }
                    }
                }
            }
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_advance_653: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, u64)>, *mut ()>(
        Some(iov_iter_advance),
    )
};

fn iov_iter_folioq_revert(i: *mut iov_iter, mut unroll: u64) {
    let mut folioq: *const folio_queue = unsafe {
        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.folioq
    };
    let mut slot: u32 = unsafe { (*i).__slate_anon_5.folioq_slot as u32 };
    loop {
        let mut fsize: u64 = 0;
        if slot == 0 {
            folioq = unsafe { (*folioq).prev as *const folio_queue };
            slot = folioq_nr_slots(folioq);
        }
        slot = slot.wrapping_sub(1);
        fsize = folioq_folio_size(folioq, slot);
        if unroll <= fsize {
            unsafe {
                (*i).iov_offset = fsize.wrapping_sub(unroll);
            }
            break;
        }
        unroll = unroll.wrapping_sub(fsize);
    }
    unsafe {
        (*i).__slate_anon_5.folioq_slot = slot as u8;
        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.folioq = folioq;
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_revert")]
extern "C" fn iov_iter_revert(i: *mut iov_iter, mut unroll: u64) {
    if unroll == 0 {
        return;
    }
    let mut __v0: i64;
    let __ret_warn_on: i32 = (unroll > MAX_RW_COUNT!()) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "654: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 654b - ., 3; .popsection\n# {0}",
                const 654i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_iov_iter_revert_1,
                sym __slate_asm_string_iov_iter_revert_2,
                const 624i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "655: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 655b - ., 4; .popsection\n# {0}",
                const 655i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return;
    }
    unsafe {
        (*i).__slate_anon_4.__slate_anon_1.count = (*i).__slate_anon_4.__slate_anon_1.count
            .wrapping_add(unroll);
    }
    if unlikely!(iov_iter_is_discard(i as *const iov_iter)) != 0 {
        return;
    }
    if unroll <= unsafe { (*i).iov_offset } {
        unsafe {
            (*i).iov_offset = (*i).iov_offset.wrapping_sub(unroll);
        }
        return;
    }
    unroll = unroll.wrapping_sub(unsafe { (*i).iov_offset });
    if iov_iter_is_xarray(i as *const iov_iter) || iter_is_ubuf(i as *const iov_iter) {
        unsafe {
            core::arch::asm!(
                "656: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 656b - ., 3; .popsection\n# {0}",
                const 656i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_iov_iter_revert_3,
                sym __slate_asm_string_iov_iter_revert_4,
                const 635i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
        // We should never go beyond the start of the specified
        // range since we might then be straying into pages that
        // aren't pinned.
    } else {
        if iov_iter_is_bvec(i as *const iov_iter) {
            let mut bvec: *const bio_vec = unsafe {
                (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec
            };
            loop {
                let __v5: *const bio_vec = bvec.wrapping_offset(-(1 as isize));
                bvec = __v5;
                let n: u64 = unsafe { (*__v5).bv_len as u64 };
                unsafe {
                    (*i).__slate_anon_5.nr_segs = (*i).__slate_anon_5.nr_segs
                        .wrapping_add(1);
                }
                if unroll <= n {
                    unsafe {
                        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec = bvec;
                        (*i).iov_offset = n.wrapping_sub(unroll);
                    }
                    return;
                }
                unroll = unroll.wrapping_sub(n);
            }
        } else {
            if iov_iter_is_folioq(i as *const iov_iter) {
                unsafe {
                    (*i).iov_offset = 0;
                }
                iov_iter_folioq_revert(i, unroll);
            } else {
                // same logics for iovec and kvec
                let mut iov: *const iovec = iter_iov(i as *const iov_iter);
                loop {
                    let __v7: *const iovec = iov.wrapping_offset(-(1 as isize));
                    iov = __v7;
                    let n: u64 = unsafe { (*__v7).iov_len };
                    unsafe {
                        (*i).__slate_anon_5.nr_segs = (*i).__slate_anon_5.nr_segs
                            .wrapping_add(1);
                    }
                    if unroll <= n {
                        unsafe {
                            (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.__iov = iov;
                            (*i).iov_offset = n.wrapping_sub(unroll);
                        }
                        return;
                    }
                    unroll = unroll.wrapping_sub(n);
                }
            }
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_revert_657: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, u64)>, *mut ()>(
        Some(iov_iter_revert),
    )
};

// Return the count of just the current iov_iter segment.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_single_seg_count_667: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const iov_iter) -> u64>, *mut ()>(
        Some(iov_iter_single_seg_count),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_kvec")]
extern "C" fn iov_iter_kvec(
    i: *mut iov_iter,
    direction: u32,
    kvec: *const kvec,
    nr_segs: u64,
    count: u64,
) {
    let mut __slate_compound_2: iov_iter = unsafe { core::mem::zeroed() };
    let __ret_warn_on: i32 = (direction & (!(READ | WRITE) as u32) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "668: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 668b - ., 3; .popsection\n# {0}",
                const 668i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_iov_iter_kvec_0,
                sym __slate_asm_string_iov_iter_kvec_1,
                const 692i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "669: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 669b - ., 4; .popsection\n# {0}",
                const 669i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        *i = *{
            __slate_compound_2 = {
                let mut __t0: iov_iter = core::mem::zeroed();
                __t0.iter_type = ITER_KVEC as u8;
                __t0.data_source = direction != 0;
                __t0.iov_offset = 0u64;
                __t0.__slate_anon_4 = {
                    let mut __t1: __SlateRecord_uio_h_58 = core::mem::zeroed();
                    __t1.__slate_anon_1 = __SlateRecord_uio_h_65 {
                        __slate_anon_0: __SlateRecord_uio_h_66 {
                            kvec: kvec,
                        },
                        count: count,
                    };
                    __t1
                };
                __t0.__slate_anon_5 = __SlateRecord_uio_h_78 {
                    nr_segs: nr_segs,
                };
                __t0
            };
            core::ptr::addr_of_mut!(__slate_compound_2)
        };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_kvec_670: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, u32, *const kvec, u64, u64)>, *mut ()>(
        Some(iov_iter_kvec),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_bvec")]
extern "C" fn iov_iter_bvec(
    i: *mut iov_iter,
    direction: u32,
    bvec: *const bio_vec,
    nr_segs: u64,
    count: u64,
) {
    let mut __slate_compound_2: iov_iter = unsafe { core::mem::zeroed() };
    let __ret_warn_on: i32 = (direction & (!(READ | WRITE) as u32) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "671: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 671b - ., 3; .popsection\n# {0}",
                const 671i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_iov_iter_bvec_0,
                sym __slate_asm_string_iov_iter_bvec_1,
                const 708i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "672: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 672b - ., 4; .popsection\n# {0}",
                const 672i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        *i = *{
            __slate_compound_2 = {
                let mut __t0: iov_iter = core::mem::zeroed();
                __t0.iter_type = ITER_BVEC as u8;
                __t0.data_source = direction != 0;
                __t0.iov_offset = 0u64;
                __t0.__slate_anon_4 = {
                    let mut __t1: __SlateRecord_uio_h_58 = core::mem::zeroed();
                    __t1.__slate_anon_1 = __SlateRecord_uio_h_65 {
                        __slate_anon_0: __SlateRecord_uio_h_66 {
                            bvec: bvec,
                        },
                        count: count,
                    };
                    __t1
                };
                __t0.__slate_anon_5 = __SlateRecord_uio_h_78 {
                    nr_segs: nr_segs,
                };
                __t0
            };
            core::ptr::addr_of_mut!(__slate_compound_2)
        };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_bvec_673: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, u32, *const bio_vec, u64, u64)>, *mut ()>(
        Some(iov_iter_bvec),
    )
};

/// iov_iter_folio_queue - Initialise an I/O iterator to use the folios in a folio queue
/// @i: The iterator to initialise.
/// @direction: The direction of the transfer.
/// @folioq: The starting point in the folio queue.
/// @first_slot: The first slot in the folio queue to use
/// @offset: The offset into the folio in the first slot to start at
/// @count: The size of the I/O buffer in bytes.
///
/// Set up an I/O iterator to either draw data out of the pages attached to an
/// inode or to inject data into those pages.  The pages *must* be prevented
/// from evaporation, either by taking a ref on them or locking them by the
/// caller.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_folio_queue")]
extern "C" fn iov_iter_folio_queue(
    i: *mut iov_iter,
    direction: u32,
    folioq: *const folio_queue,
    first_slot: u32,
    offset: u32,
    count: u64,
) {
    let mut __slate_compound_2: iov_iter = unsafe { core::mem::zeroed() };
    if unlikely__2!(direction & (!1i32 as u32)) != 0 {
        unsafe {
            core::arch::asm!(
                "674: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 674b - ., 3; .popsection\n# {0}",
                const 674i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_iov_iter_folio_queue_0,
                sym __slate_asm_string_iov_iter_folio_queue_1,
                const 738i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        *i = *{
            __slate_compound_2 = {
                let mut __t0: iov_iter = core::mem::zeroed();
                __t0.iter_type = ITER_FOLIOQ as u8;
                __t0.data_source = direction != 0;
                __t0.iov_offset = offset as u64;
                __t0.__slate_anon_4 = {
                    let mut __t1: __SlateRecord_uio_h_58 = core::mem::zeroed();
                    __t1.__slate_anon_1 = __SlateRecord_uio_h_65 {
                        __slate_anon_0: __SlateRecord_uio_h_66 {
                            folioq: folioq,
                        },
                        count: count,
                    };
                    __t1
                };
                __t0.__slate_anon_5 = {
                    let mut __t2: __SlateRecord_uio_h_78 = core::mem::zeroed();
                    __t2.folioq_slot = first_slot as u8;
                    __t2
                };
                __t0
            };
            core::ptr::addr_of_mut!(__slate_compound_2)
        };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_folio_queue_675: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, u32, *const folio_queue, u32, u32, u64)>, *mut ()>(
        Some(iov_iter_folio_queue),
    )
};

/// iov_iter_xarray - Initialise an I/O iterator to use the pages in an xarray
/// @i: The iterator to initialise.
/// @direction: The direction of the transfer.
/// @xarray: The xarray to access.
/// @start: The start file position.
/// @count: The size of the I/O buffer in bytes.
///
/// Set up an I/O iterator to either draw data out of the pages attached to an
/// inode or to inject data into those pages.  The pages *must* be prevented
/// from evaporation, either by taking a ref on them or locking them by the
/// caller.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_xarray")]
extern "C" fn iov_iter_xarray(
    i: *mut iov_iter,
    direction: u32,
    xarray: *mut xarray,
    start: i64,
    count: u64,
) {
    let mut __slate_compound_2: iov_iter = unsafe { core::mem::zeroed() };
    if unlikely__2!(direction & (!1i32 as u32)) != 0 {
        unsafe {
            core::arch::asm!(
                "676: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 676b - ., 3; .popsection\n# {0}",
                const 676i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_iov_iter_xarray_0,
                sym __slate_asm_string_iov_iter_xarray_1,
                const 766i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        *i = *{
            __slate_compound_2 = {
                let mut __t0: iov_iter = core::mem::zeroed();
                __t0.iter_type = ITER_XARRAY as u8;
                __t0.data_source = direction != 0;
                __t0.iov_offset = 0u64;
                __t0.__slate_anon_4 = {
                    let mut __t1: __SlateRecord_uio_h_58 = core::mem::zeroed();
                    __t1.__slate_anon_1 = __SlateRecord_uio_h_65 {
                        __slate_anon_0: __SlateRecord_uio_h_66 {
                            xarray: xarray,
                        },
                        count: count,
                    };
                    __t1
                };
                __t0.__slate_anon_5 = __SlateRecord_uio_h_78 {
                    xarray_start: start,
                };
                __t0
            };
            core::ptr::addr_of_mut!(__slate_compound_2)
        };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_xarray_677: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, u32, *mut xarray, i64, u64)>, *mut ()>(
        Some(iov_iter_xarray),
    )
};

/// iov_iter_discard - Initialise an I/O iterator that discards data
/// @i: The iterator to initialise.
/// @direction: The direction of the transfer.
/// @count: The size of the I/O buffer in bytes.
///
/// Set up an I/O iterator that just discards everything that's written to it.
/// It's only available as a READ iterator.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_discard")]
extern "C" fn iov_iter_discard(i: *mut iov_iter, direction: u32, count: u64) {
    let mut __slate_compound_2: iov_iter = unsafe { core::mem::zeroed() };
    if unlikely!(direction != (READ as u32)) != 0 {
        unsafe {
            core::arch::asm!(
                "678: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 678b - ., 3; .popsection\n# {0}",
                const 678i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_iov_iter_discard_0,
                sym __slate_asm_string_iov_iter_discard_1,
                const 789i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        *i = *{
            __slate_compound_2 = {
                let mut __t0: iov_iter = core::mem::zeroed();
                __t0.iter_type = ITER_DISCARD as u8;
                __t0.data_source = false;
                __t0.iov_offset = 0u64;
                __t0.__slate_anon_4 = {
                    let mut __t1: __SlateRecord_uio_h_58 = core::mem::zeroed();
                    __t1.__slate_anon_1 = {
                        let mut __t2: __SlateRecord_uio_h_65 = core::mem::zeroed();
                        __t2.count = count;
                        __t2
                    };
                    __t1
                };
                __t0
            };
            core::ptr::addr_of_mut!(__slate_compound_2)
        };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_discard_679: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, u32, u64)>, *mut ()>(
        Some(iov_iter_discard),
    )
};

fn iov_iter_alignment_iovec(i: *const iov_iter) -> u64 {
    let mut iov: *const iovec = iter_iov(i);
    let mut res: u64 = 0;
    let mut size: u64 = unsafe { (*i).__slate_anon_4.__slate_anon_1.count };
    let mut skip: u64 = unsafe { (*i).iov_offset };
    loop {
        let mut len: u64 = unsafe { (*iov).iov_len.wrapping_sub(skip) };
        if len != 0 {
            res |= unsafe { ((*iov).iov_base as u64).wrapping_add(skip) };
            if len > size {
                len = size;
            }
            res |= len;
            size = size.wrapping_sub(len);
        }
        iov = iov.wrapping_offset(1 as isize);
        skip = 0;
        if size == 0 {
            break;
        }
    }
    res
}

fn iov_iter_alignment_bvec(i: *const iov_iter) -> u64 {
    let mut bvec: *const bio_vec = unsafe {
        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec
    };
    let mut res: u32 = 0;
    let mut size: u64 = unsafe { (*i).__slate_anon_4.__slate_anon_1.count };
    let mut skip: u32 = unsafe { (*i).iov_offset as u32 };
    loop {
        let mut len: u64 = unsafe { (*bvec).bv_len.wrapping_sub(skip) as u64 };
        res = ((res as u64)
            | unsafe { ((*bvec).bv_offset as u64).wrapping_add(skip as u64) }) as u32;
        if len > size {
            len = size;
        }
        res = ((res as u64) | len) as u32;
        bvec = bvec.wrapping_offset(1 as isize);
        size = size.wrapping_sub(len);
        skip = 0;
        if size == 0 {
            break;
        }
    }
    res as u64
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_alignment")]
extern "C" fn iov_iter_alignment(i: *const iov_iter) -> u64 {
    if likely!(iter_is_ubuf(i)) != 0 {
        let size: u64 = unsafe { (*i).__slate_anon_4.__slate_anon_1.count };
        if size != 0 {
            return (unsafe {
                ((*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.ubuf as u64)
                    .wrapping_add((*i).iov_offset)
            }) | size;
        }
        return 0;
    }
    // iovec and kvec have identical layouts
    if ((iter_is_iovec(i) || iov_iter_is_kvec(i)) as i64) != 0 {
        return iov_iter_alignment_iovec(i);
    }
    if iov_iter_is_bvec(i) {
        return iov_iter_alignment_bvec(i);
    }
    // With both xarray and folioq types, we're dealing with whole folios.
    if iov_iter_is_folioq(i) {
        return unsafe { (*i).iov_offset | (*i).__slate_anon_4.__slate_anon_1.count };
    }
    if iov_iter_is_xarray(i) {
        return unsafe {
            ((*i).__slate_anon_5.xarray_start as u64).wrapping_add((*i).iov_offset)
                | (*i).__slate_anon_4.__slate_anon_1.count
        };
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_alignment_680: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const iov_iter) -> u64>, *mut ()>(
        Some(iov_iter_alignment),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_gap_alignment")]
extern "C" fn iov_iter_gap_alignment(i: *const iov_iter) -> u64 {
    let mut res: u64 = 0;
    let mut v: u64 = 0;
    let mut size: u64 = unsafe { (*i).__slate_anon_4.__slate_anon_1.count };
    let mut k: u32 = 0;
    if iter_is_ubuf(i) {
        return 0;
    }
    let mut __v0: i64;
    let __ret_warn_on: i32 = !iter_is_iovec(i) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "681: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 681b - ., 3; .popsection\n# {0}",
                const 681i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_iov_iter_gap_alignment_1,
                sym __slate_asm_string_iov_iter_gap_alignment_2,
                const 878i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "682: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 682b - ., 4; .popsection\n# {0}",
                const 682i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return !0u32 as u64;
    }
    k = 0;
    while (k as u64) < unsafe { (*i).__slate_anon_5.nr_segs } {
        let iov: *const iovec = iter_iov(i).wrapping_offset(k as isize);
        if (unsafe { (*iov).iov_len }) != 0 {
            let base: u64 = unsafe { (*iov).iov_base as u64 };
            if v != 0 {
                res |= base | v;
            } // if not the first one
            // this start | previous end
            v = base.wrapping_add(unsafe { (*iov).iov_len });
            if size <= unsafe { (*iov).iov_len } {
                break;
            }
            size = size.wrapping_sub(unsafe { (*iov).iov_len });
        }
        k = k.wrapping_add(1);
    }
    res
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_gap_alignment_683: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const iov_iter) -> u64>, *mut ()>(
        Some(iov_iter_gap_alignment),
    )
};

fn want_pages_array(
    res: *mut *mut *mut page,
    size: u64,
    start: u64,
    maxpages: u32,
) -> i32 {
    let mut count: u32 = (size
        .wrapping_add(start)
        .wrapping_add(1u64 << 12i32)
        .wrapping_sub(1) / (1u64 << 12i32)) as u32;
    if count > maxpages {
        count = maxpages;
    }
    let __ret_warn_on: i32 = (count == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "684: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 684b - ., 3; .popsection\n# {0}",
                const 684i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_want_pages_array_0,
                sym __slate_asm_string_want_pages_array_1,
                const 904i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "685: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 685b - ., 4; .popsection\n# {0}",
                const 685i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64; // caller should've prevented that
    if ::slate_support::opaque_is_null(unsafe { *res }) {
        let mut __v2: *mut *mut page;
        let __obj_size: u64 = size_mul(
            core::mem::size_of::<*mut page>() as u64,
            count as u64,
        );
        let mut __v3: *mut ();
        let mut __v4: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = unsafe {
                __kvmalloc_node_noprof(
                    __obj_size,
                    1u64,
                    ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                        | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                    -1i32,
                )
            };
            alloc_tag_restore!();
        } else {
            _res = unsafe {
                __kvmalloc_node_noprof(
                    __obj_size,
                    1u64,
                    ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                        | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                    -1i32,
                )
            };
        }
        __v4 = _res;
        __v3 = __v4;
        __v2 = __v3 as *mut *mut page;
        unsafe {
            *res = __v2;
        }
        if ::slate_support::opaque_is_null(unsafe { *res }) {
            return 0;
        }
    }
    count as i32
}

fn iter_folioq_get_pages(
    iter: *mut iov_iter,
    ppages: *mut *mut *mut page,
    maxsize: u64,
    mut maxpages: u32,
    _start_offset: *mut u64,
) -> i64 {
    let mut folioq: *const folio_queue = unsafe {
        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.folioq
    };
    let mut pages: *mut *mut page = core::ptr::null_mut();
    let mut slot: u32 = unsafe { (*iter).__slate_anon_5.folioq_slot as u32 };
    let mut extracted: u64 = 0;
    let mut count: u64 = unsafe { (*iter).__slate_anon_4.__slate_anon_1.count };
    let mut iov_offset: u64 = unsafe { (*iter).iov_offset };
    if slot >= folioq_nr_slots(folioq) {
        folioq = unsafe { (*folioq).next as *const folio_queue };
        slot = 0;
        let mut __v0: i64;
        let __ret_warn_on: i32 = (iov_offset != 0) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
            unsafe {
                core::arch::asm!(
                    "686: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 686b - ., 3; .popsection\n# {0}",
                    const 686i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_iter_folioq_get_pages_1,
                    sym __slate_asm_string_iter_folioq_get_pages_2,
                    const 925i32,
                    const 2305i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "687: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 687b - ., 4; .popsection\n# {0}",
                    const 687i32,
                    options(nostack, att_syntax),
                );
            }
        }
        __v0 = (__ret_warn_on != 0) as i64;
        if __v0 != 0 {
            return EIO.wrapping_neg() as i64;
        }
    }
    maxpages = want_pages_array(ppages, maxsize, iov_offset & !PAGE_MASK!(), maxpages)
        as u32;
    if maxpages == 0 {
        return ENOMEM.wrapping_neg() as i64;
    }
    unsafe {
        *_start_offset = iov_offset & !PAGE_MASK!();
    }
    pages = unsafe { *ppages };
    loop {
        let folio: *mut folio = folioq_folio(folioq, slot);
        let offset: u64 = iov_offset;
        let fsize: u64 = folioq_folio_size(folioq, slot);
        let mut part: u64 = PAGE_SIZE!().wrapping_sub(offset % PAGE_SIZE!());
        if offset < fsize {
            let mut __v3: u64;
            let __UNIQUE_ID_x__691: u64 = part
                .wrapping_add(0)
                .wrapping_add(0)
                .wrapping_add(0);
            let mut __v4: u64;
            let __UNIQUE_ID_x__688: u64 = maxsize
                .wrapping_sub(extracted)
                .wrapping_add(0)
                .wrapping_add(0)
                .wrapping_add(0);
            let __UNIQUE_ID_y__689: u64 = fsize
                .wrapping_sub(offset)
                .wrapping_add(0)
                .wrapping_add(0)
                .wrapping_add(0);
            if __types_ok!(__UNIQUE_ID_x__688, __UNIQUE_ID_y__689) == 0 {
                unsafe { __compiletime_assert_690() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v4 = if __UNIQUE_ID_x__688 < __UNIQUE_ID_y__689 {
                __UNIQUE_ID_x__688
            } else {
                __UNIQUE_ID_y__689
            };
            let __UNIQUE_ID_y__692: u64 = __v4
                .wrapping_add(0)
                .wrapping_add(0)
                .wrapping_add(0);
            if __types_ok!(__UNIQUE_ID_x__691, __UNIQUE_ID_y__692) == 0 {
                unsafe { __compiletime_assert_693() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v3 = if __UNIQUE_ID_x__691 < __UNIQUE_ID_y__692 {
                __UNIQUE_ID_x__691
            } else {
                __UNIQUE_ID_y__692
            };
            part = __v3;
            count = count.wrapping_sub(part);
            iov_offset = iov_offset.wrapping_add(part);
            extracted = extracted.wrapping_add(part);
            unsafe {
                *pages = folio_page!(folio, offset / PAGE_SIZE!());
            }
            get_page(unsafe { *pages });
            pages = pages.wrapping_offset(1 as isize);
            maxpages = maxpages.wrapping_sub(1);
        }
        if maxpages == 0 || extracted >= maxsize {
            break;
        }
        if iov_offset >= fsize {
            iov_offset = 0;
            slot = slot.wrapping_add(1);
            if slot == folioq_nr_slots(folioq)
                && !::slate_support::opaque_is_null(unsafe { (*folioq).next }) {
                folioq = unsafe { (*folioq).next as *const folio_queue };
                slot = 0;
            }
        }
    }
    unsafe {
        (*iter).__slate_anon_4.__slate_anon_1.count = count;
        (*iter).iov_offset = iov_offset;
        (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.folioq = folioq;
        (*iter).__slate_anon_5.folioq_slot = slot as u8;
    }
    extracted as i64
}

fn iter_xarray_populate_pages(
    pages: *mut *mut page,
    xa: *mut xarray,
    index: u64,
    nr_pages: u32,
) -> i64 {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut folio: *mut folio = core::ptr::null_mut();
    let mut ret: u32 = 0;
    rcu_read_lock();
    folio = unsafe { xas_load(core::ptr::addr_of_mut!(xas)) as *mut folio };
    while !::slate_support::opaque_is_null(folio) {
        if !xas_retry(core::ptr::addr_of_mut!(xas), folio as *const ()) {
            // Has the folio moved or been split?
            if unlikely!(
                folio != (xas_reload(core::ptr::addr_of_mut!(xas)) as *mut folio)
            ) != 0 {
                xas_reset(core::ptr::addr_of_mut!(xas));
            } else {
                unsafe {
                    *pages.wrapping_offset(ret as isize) = folio_file_page(
                        folio,
                        xas.xa_index,
                    );
                }
                folio_get(folio);
                let __v1: u32 = ret.wrapping_add(1);
                ret = __v1;
                if __v1 == nr_pages {
                    break;
                }
            }
        }
        folio = xas_next(core::ptr::addr_of_mut!(xas)) as *mut folio;
    }
    rcu_read_unlock();
    ret as i64
}

fn iter_xarray_get_pages(
    i: *mut iov_iter,
    pages: *mut *mut *mut page,
    mut maxsize: u64,
    maxpages: u32,
    _start_offset: *mut u64,
) -> i64 {
    let mut nr: u32 = 0;
    let mut offset: u32 = 0;
    let mut count: u32 = 0;
    let mut index: u64 = 0;
    let mut pos: i64 = 0;
    pos = unsafe {
        ((*i).__slate_anon_5.xarray_start as u64).wrapping_add((*i).iov_offset) as i64
    };
    index = (pos >> PAGE_SHIFT) as u64;
    offset = ((pos as u64) & !PAGE_MASK!()) as u32;
    unsafe {
        *_start_offset = offset as u64;
    }
    count = want_pages_array(pages, maxsize, offset as u64, maxpages) as u32;
    if count == 0 {
        return ENOMEM.wrapping_neg() as i64;
    }
    nr = unsafe {
        iter_xarray_populate_pages(
            *pages,
            (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.xarray,
            index,
            count,
        ) as u32
    };
    if nr == 0 {
        return 0;
    }
    maxsize = min_t!(
        u64,
        (nr as u64).wrapping_mul(PAGE_SIZE!()).wrapping_sub(offset as u64),
        maxsize
    );
    unsafe {
        (*i).iov_offset = (*i).iov_offset.wrapping_add(maxsize);
        (*i).__slate_anon_4.__slate_anon_1.count = (*i).__slate_anon_4.__slate_anon_1.count
            .wrapping_sub(maxsize);
    }
    maxsize as i64
}

/// must be done on non-empty ITER_UBUF or ITER_IOVEC one
fn first_iovec_segment(i: *const iov_iter, size: &mut u64) -> u64 {
    let mut skip: u64 = 0;
    let mut k: i64 = 0;
    if iter_is_ubuf(i) {
        return unsafe {
            ((*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.ubuf as u64)
                .wrapping_add((*i).iov_offset)
        };
    }
    k = 0;
    skip = unsafe { (*i).iov_offset };
    while (k as u64) < unsafe { (*i).__slate_anon_5.nr_segs } {
        let iov: *const iovec = iter_iov(i).wrapping_offset(k as isize);
        let len: u64 = unsafe { (*iov).iov_len.wrapping_sub(skip) };
        if unlikely!(!(len != 0)) == 0 {
            if *size > len {
                *size = len;
            }
            return unsafe { ((*iov).iov_base as u64).wrapping_add(skip) };
        }
        k = k.wrapping_add(1);
        skip = 0;
    }
    unsafe {
        core::arch::asm!(
            "696: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 696b - ., 3; .popsection\n# {0}",
            const 696i32,
            options(nostack, att_syntax),
        );
        core::arch::asm!(
            "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
            sym __slate_asm_string_first_iovec_segment_1,
            sym __slate_asm_string_first_iovec_segment_2,
            const 1044i32,
            const 0i32,
            const 16u64,
            options(nostack, att_syntax),
        );
    }
    unsafe {
        core::hint::unreachable_unchecked()
    }; // if it had been empty, we wouldn't get called
    unsafe { core::mem::zeroed() }
}

/// must be done on non-empty ITER_BVEC one
fn first_bvec_segment(i: *const iov_iter, size: &mut u64, start: *mut u64) -> *mut page {
    let mut page: *mut page = core::ptr::null_mut();
    let mut skip: u64 = unsafe { (*i).iov_offset };
    let mut len: u64 = 0;
    len = unsafe {
        ((*(*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec).bv_len as u64)
            .wrapping_sub(skip)
    };
    if *size > len {
        *size = len;
    }
    skip = skip
        .wrapping_add(
            unsafe {
                (*(*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec).bv_offset
                    as u64
            },
        );
    page = unsafe {
        (*(*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec).bv_page
            .wrapping_offset((skip / PAGE_SIZE!()) as isize)
    };
    unsafe {
        *start = skip % PAGE_SIZE!();
    }
    page
}

fn __iov_iter_get_pages_alloc(
    i: *mut iov_iter,
    pages: *mut *mut *mut page,
    mut maxsize: u64,
    maxpages: u32,
    start: *mut u64,
) -> i64 {
    let mut n: u32 = 0;
    let mut gup_flags: u32 = 0;
    if maxsize > unsafe { (*i).__slate_anon_4.__slate_anon_1.count } {
        maxsize = unsafe { (*i).__slate_anon_4.__slate_anon_1.count };
    }
    if maxsize == 0 {
        return 0;
    }
    if maxsize > MAX_RW_COUNT!() {
        maxsize = MAX_RW_COUNT!();
    }
    if likely!(user_backed_iter(i as *const iov_iter)) != 0 {
        let mut addr: u64 = 0;
        let mut res: i32 = 0;
        if (iov_iter_rw(i as *const iov_iter) as i32) != WRITE {
            gup_flags |= FOLL_WRITE;
        }
        if unsafe { (*i).nofault } {
            gup_flags |= FOLL_NOFAULT;
        }
        addr = first_iovec_segment(i as *const iov_iter, &mut maxsize);
        unsafe {
            *start = addr % PAGE_SIZE!();
        }
        addr &= PAGE_MASK!();
        n = want_pages_array(pages, maxsize, unsafe { *start }, maxpages) as u32;
        if n == 0 {
            return ENOMEM.wrapping_neg() as i64;
        }
        res = unsafe { get_user_pages_fast(addr, n as i32, gup_flags, *pages) };
        if unlikely!(res <= 0) != 0 {
            return res as i64;
        }
        maxsize = min_t!(
            u64,
            maxsize,
            (res as u64).wrapping_mul(PAGE_SIZE!()).wrapping_sub(unsafe { *start })
        );
        iov_iter_advance(i, maxsize);
        return maxsize as i64;
    }
    if iov_iter_is_bvec(i as *const iov_iter) {
        let mut p: *mut *mut page = core::ptr::null_mut();
        let mut page: *mut page = core::ptr::null_mut();
        page = first_bvec_segment(i as *const iov_iter, &mut maxsize, start);
        n = want_pages_array(pages, maxsize, unsafe { *start }, maxpages) as u32;
        if n == 0 {
            return ENOMEM.wrapping_neg() as i64;
        }
        p = unsafe { *pages };
        let mut k: i32 = 0;
        while (k as u32) < n {
            let folio: *mut folio = page_folio!(page.wrapping_offset(k as isize));
            unsafe {
                *p.wrapping_offset(k as isize) = page.wrapping_offset(k as isize);
            }
            if !folio_test_slab(folio as *const folio) {
                folio_get(folio);
            }
            k = k.wrapping_add(1);
        }
        maxsize = min_t!(
            u64,
            maxsize,
            (n as u64).wrapping_mul(PAGE_SIZE!()).wrapping_sub(unsafe { *start })
        );
        unsafe {
            (*i).__slate_anon_4.__slate_anon_1.count = (*i).__slate_anon_4.__slate_anon_1.count
                .wrapping_sub(maxsize);
            (*i).iov_offset = (*i).iov_offset.wrapping_add(maxsize);
        }
        if unsafe {
            (*i).iov_offset
                == ((*(*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec).bv_len
                    as u64)
        } {
            unsafe {
                (*i).iov_offset = 0;
                (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec = (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec
                    .wrapping_offset(1 as isize);
                (*i).__slate_anon_5.nr_segs = (*i).__slate_anon_5.nr_segs
                    .wrapping_sub(1);
            }
        }
        return maxsize as i64;
    }
    if iov_iter_is_folioq(i as *const iov_iter) {
        return iter_folioq_get_pages(i, pages, maxsize, maxpages, start);
    }
    if iov_iter_is_xarray(i as *const iov_iter) {
        return iter_xarray_get_pages(i, pages, maxsize, maxpages, start);
    }
    EFAULT.wrapping_neg() as i64
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_get_pages2")]
extern "C" fn iov_iter_get_pages2(
    i: *mut iov_iter,
    mut pages: *mut *mut page,
    maxsize: u64,
    maxpages: u32,
    start: *mut u64,
) -> i64 {
    if maxpages == 0 {
        return 0;
    }
    if unlikely!(pages.is_null()) != 0 {
        unsafe {
            core::arch::asm!(
                "701: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 701b - ., 3; .popsection\n# {0}",
                const 701i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_iov_iter_get_pages2_0,
                sym __slate_asm_string_iov_iter_get_pages2_1,
                const 1135i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    __iov_iter_get_pages_alloc(
        i,
        core::ptr::addr_of_mut!(pages),
        maxsize,
        maxpages,
        start,
    )
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_get_pages2_702: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, *mut *mut page, u64, u32, *mut u64) -> i64>, *mut ()>(
        Some(iov_iter_get_pages2),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_get_pages_alloc2")]
extern "C" fn iov_iter_get_pages_alloc2(
    i: *mut iov_iter,
    pages: *mut *mut *mut page,
    maxsize: u64,
    start: *mut u64,
) -> i64 {
    let mut len: i64 = 0;
    unsafe {
        *pages = core::ptr::null_mut::<*mut page>();
    }
    len = __iov_iter_get_pages_alloc(i, pages, maxsize, !0u32, start);
    if len <= 0 {
        unsafe { kvfree(*pages as *const ()) };
        unsafe {
            *pages = core::ptr::null_mut::<*mut page>();
        }
    }
    len
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_get_pages_alloc2_703: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, *mut *mut *mut page, u64, *mut u64) -> i64>, *mut ()>(
        Some(iov_iter_get_pages_alloc2),
    )
};

fn iov_npages(i: *const iov_iter, maxpages: i32) -> i32 {
    let mut skip: u64 = unsafe { (*i).iov_offset };
    let mut size: u64 = unsafe { (*i).__slate_anon_4.__slate_anon_1.count };
    let mut p: *const iovec = core::ptr::null();
    let mut npages: i32 = 0;
    p = iter_iov(i);
    while size != 0 {
        let offs: u32 = unsafe {
            offset_in_page!(
                ((*p).iov_base as *const u8).wrapping_offset(skip as isize) as *mut ()
            ) as u32
        };
        let mut __v0: u64;
        let __UNIQUE_ID_x__704: u64 = unsafe { (*p).iov_len.wrapping_sub(skip) };
        let __UNIQUE_ID_y__705: u64 = size;
        if __types_ok!(__UNIQUE_ID_x__704, __UNIQUE_ID_y__705) == 0 {
            unsafe { __compiletime_assert_706() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__704 < __UNIQUE_ID_y__705 {
            __UNIQUE_ID_x__704
        } else {
            __UNIQUE_ID_y__705
        };
        let len: u64 = __v0;
        if len != 0 {
            size = size.wrapping_sub(len);
            npages = (npages as u64)
                .wrapping_add(
                    (offs as u64)
                        .wrapping_add(len)
                        .wrapping_add(1u64 << 12i32)
                        .wrapping_sub(1) / (1u64 << 12i32),
                ) as i32;
            if unlikely!(npages > maxpages) != 0 {
                return maxpages;
            }
        }
        skip = 0;
        p = p.wrapping_offset(1 as isize);
    }
    npages
}

fn bvec_npages(i: *const iov_iter, maxpages: i32) -> i32 {
    let mut skip: u64 = unsafe { (*i).iov_offset };
    let mut size: u64 = unsafe { (*i).__slate_anon_4.__slate_anon_1.count };
    let mut p: *const bio_vec = core::ptr::null();
    let mut npages: i32 = 0;
    p = unsafe { (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec };
    while size != 0 {
        let offs: u32 = ((unsafe { ((*p).bv_offset as u64).wrapping_add(skip) })
            % PAGE_SIZE!()) as u32;
        let mut __v0: u64;
        let __UNIQUE_ID_x__707: u64 = unsafe { ((*p).bv_len as u64).wrapping_sub(skip) };
        let __UNIQUE_ID_y__708: u64 = size;
        if __types_ok!(__UNIQUE_ID_x__707, __UNIQUE_ID_y__708) == 0 {
            unsafe { __compiletime_assert_709() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__707 < __UNIQUE_ID_y__708 {
            __UNIQUE_ID_x__707
        } else {
            __UNIQUE_ID_y__708
        };
        let len: u64 = __v0;
        size = size.wrapping_sub(len);
        npages = (npages as u64)
            .wrapping_add(
                (offs as u64)
                    .wrapping_add(len)
                    .wrapping_add(1u64 << 12i32)
                    .wrapping_sub(1) / (1u64 << 12i32),
            ) as i32;
        if unlikely!(npages > maxpages) != 0 {
            return maxpages;
        }
        skip = 0;
        p = p.wrapping_offset(1 as isize);
    }
    npages
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_npages_719: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const iov_iter, i32) -> i32>, *mut ()>(
        Some(iov_iter_npages),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.dup_iter")]
extern "C" fn dup_iter(new: *mut iov_iter, old: *mut iov_iter, flags: u32) -> *const () {
    unsafe {
        *new = *old;
    }
    if iov_iter_is_bvec(new as *const iov_iter) {
        let __v0: *const bio_vec = unsafe {
            kmemdup_array(
                (*new).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec as *const (),
                (*new).__slate_anon_5.nr_segs,
                core::mem::size_of::<bio_vec>() as u64,
                flags,
            ) as *const bio_vec
        };
        unsafe {
            (*new).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec = __v0;
        }
        return __v0 as *const ();
    } else {
        if iov_iter_is_kvec(new as *const iov_iter)
            || iter_is_iovec(new as *const iov_iter) {
            let __v1: *const iovec = unsafe {
                kmemdup_array(
                    (*new).__slate_anon_4.__slate_anon_1.__slate_anon_0.__iov
                        as *const (),
                    (*new).__slate_anon_5.nr_segs,
                    core::mem::size_of::<iovec>() as u64,
                    flags,
                ) as *const iovec
            };
            unsafe {
                (*new).__slate_anon_4.__slate_anon_1.__slate_anon_0.__iov = __v1;
            }
            return __v1 as *const ();
        }
    } // iovec and kvec have identical layout
    core::ptr::null::<()>()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_dup_iter_720: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, *mut iov_iter, u32) -> *const ()>, *mut ()>(
        Some(dup_iter),
    )
};

fn copy_compat_iovec_from_user(
    iov: *mut iovec,
    uvec: *const iovec,
    nr_segs: u32,
) -> i32 {
    let uiov: *const compat_iovec = uvec as *const compat_iovec;
    let mut ret: i32 = EFAULT.wrapping_neg();
    let mut i: u32 = 0;
    if !user_access_begin!(
        uiov,
        (nr_segs as u64).wrapping_mul(core::mem::size_of::<compat_iovec>() as u64)
    ) {
        return EFAULT.wrapping_neg();
    }
    let mut x_u8___1: u8 = 0;
    let mut __gu_val_1: u32 = 0;
    let mut x_u8__: u8 = 0;
    let mut __gu_val: u32 = 0;
    let mut len: i32 = 0;
    let mut buf: u32 = 0;
    i = 0;
    '__join_0: {
        '__join_4: {
            while i < nr_segs {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(buf) as *mut u32)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize)
                };
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(len) as *mut i32)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize)
                };
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(__gu_val) as *mut u32)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize)
                };
                __chk_user_ptr!();
                let mut __slate_asm_target: bool = false;
                unsafe {
                    core::arch::asm!(
                        "\n1:\tmovl ({1:r}),{0:e}\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                        lateout(reg) __gu_val,
                        in(reg) core::ptr::addr_of!((*uiov
                            .wrapping_offset(i as isize)).iov_len)
                            as *mut __large_struct,
                        label {
                            __slate_asm_target = true;
                        },
                        options(nostack, att_syntax),
                    );
                }
                if __slate_asm_target {
                    break '__join_0;
                } else {
                    instrument_get_user__2!(__gu_val);
                    len = (__gu_val as u32) as i32;
                    if false {
                        break '__join_0;
                    } else {
                        let __slate_auto_bytes = (core::ptr::addr_of_mut!(__gu_val_1)
                            as *mut u32) as *mut u8;
                        unsafe {
                            core::ptr::write_bytes(
                                __slate_auto_bytes.add(0usize),
                                0u8,
                                4usize,
                            )
                        };
                        __chk_user_ptr!();
                        let mut __slate_asm_target: bool = false;
                        unsafe {
                            core::arch::asm!(
                                "\n1:\tmovl ({1:r}),{0:e}\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                lateout(reg) __gu_val_1,
                                in(reg) core::ptr::addr_of!((*uiov
                                    .wrapping_offset(i as isize)).iov_base)
                                    as *mut __large_struct,
                                label {
                                    __slate_asm_target = true;
                                },
                                options(nostack, att_syntax),
                            );
                        }
                        if __slate_asm_target {
                            break '__join_0;
                        } else {
                            instrument_get_user__2!(__gu_val_1);
                            buf = __gu_val_1 as u32;
                            if false {
                                break '__join_0;
                            } else {
                                // check for compat_size_t not fitting in compat_ssize_t ..
                                if len < 0 {
                                    break '__join_4;
                                } else {
                                    unsafe {
                                        (*iov.wrapping_offset(i as isize)).iov_base = compat_ptr(
                                            buf,
                                        );
                                        (*iov.wrapping_offset(i as isize)).iov_len = len as u64;
                                    }
                                    i = i.wrapping_add(1);
                                }
                            }
                        }
                    }
                }
            }
            ret = 0;
            break '__join_0;
        }
        ret = EINVAL.wrapping_neg();
    }
    user_access_end!();
    ret
}

fn copy_iovec_from_user(
    mut iov: *mut iovec,
    mut uiov: *const iovec,
    mut nr_segs: u64,
) -> i32 {
    let mut ret: i32 = EFAULT.wrapping_neg();
    if !user_access_begin!(
        uiov,
        nr_segs.wrapping_mul(core::mem::size_of::<iovec>() as u64)
    ) {
        return EFAULT.wrapping_neg();
    }
    let mut x_u8___1: u8 = 0;
    let mut __gu_val_1: u64 = 0;
    let mut x_u8__: u8 = 0;
    let mut __gu_val: u64 = 0;
    let mut len: i64 = 0;
    let mut buf: *mut () = core::ptr::null_mut();
    '__join_0: {
        '__join_3: {
            loop {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(buf) as *mut *mut ())
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize)
                };
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(len) as *mut i64)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize)
                };
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(__gu_val) as *mut u64)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize)
                };
                __chk_user_ptr!();
                let mut __slate_asm_target: bool = false;
                unsafe {
                    core::arch::asm!(
                        "\n1:\tmovq ({1:r}),{0:r}\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                        lateout(reg) __gu_val,
                        in(reg) core::ptr::addr_of!((*uiov).iov_len)
                            as *mut __large_struct,
                        label {
                            __slate_asm_target = true;
                        },
                        options(nostack, att_syntax),
                    );
                }
                if __slate_asm_target {
                    break '__join_0;
                } else {
                    instrument_get_user!(__gu_val);
                    len = (__gu_val as u64) as i64;
                    if false {
                        break '__join_0;
                    } else {
                        let __slate_auto_bytes = (core::ptr::addr_of_mut!(__gu_val_1)
                            as *mut u64) as *mut u8;
                        unsafe {
                            core::ptr::write_bytes(
                                __slate_auto_bytes.add(0usize),
                                0u8,
                                8usize,
                            )
                        };
                        __chk_user_ptr!();
                        let mut __slate_asm_target: bool = false;
                        unsafe {
                            core::arch::asm!(
                                "\n1:\tmovq ({1:r}),{0:r}\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                lateout(reg) __gu_val_1,
                                in(reg) core::ptr::addr_of!((*uiov).iov_base)
                                    as *mut __large_struct,
                                label {
                                    __slate_asm_target = true;
                                },
                                options(nostack, att_syntax),
                            );
                        }
                        if __slate_asm_target {
                            break '__join_0;
                        } else {
                            instrument_get_user!(__gu_val_1);
                            buf = __gu_val_1 as *mut ();
                            if false {
                                break '__join_0;
                            } else {
                                // check for size_t not fitting in ssize_t ..
                                if unlikely!(len < 0) != 0 {
                                    break '__join_3;
                                } else {
                                    unsafe {
                                        (*iov).iov_base = buf;
                                        (*iov).iov_len = len as u64;
                                    }
                                    uiov = uiov.wrapping_offset(1 as isize);
                                    iov = iov.wrapping_offset(1 as isize);
                                    let mut __v0: u64 = nr_segs.wrapping_sub(1);
                                    nr_segs = __v0;
                                    if !(__v0 != 0) {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ret = 0;
            break '__join_0;
        }
        ret = EINVAL.wrapping_neg();
    }
    user_access_end!();
    ret
}

#[unsafe(no_mangle)]
extern "C" fn iovec_from_user(
    uvec: *const iovec,
    nr_segs: u64,
    fast_segs: u64,
    fast_iov: *mut iovec,
    compat: bool,
) -> *mut iovec {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut iov: *mut iovec = fast_iov;
    let mut ret: i32 = 0;
    // SuS says "The readv() function *may* fail if the iovcnt argument was
    // less than or equal to 0, or greater than {IOV_MAX}.  Linux has
    // traditionally returned zero for zero segments, so...
    if nr_segs == 0 {
        return iov;
    }
    if nr_segs > (UIO_MAXIOV as u64) {
        return ERR_PTR(EINVAL.wrapping_neg() as i64) as *mut iovec;
    }
    if nr_segs > fast_segs {
        let mut __v0: *mut iovec;
        let __obj_size: u64 = size_mul(core::mem::size_of::<iovec>() as u64, nr_segs);
        let mut __v1: *mut ();
        let mut __v2: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = _kmalloc_noprof(
                __obj_size,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                unsafe {
                    *{
                        __slate_compound_3 = __SlateRecord_slab_h_532 {};
                        core::ptr::addr_of_mut!(__slate_compound_3)
                    }
                },
            );
            alloc_tag_restore!();
        } else {
            _res = _kmalloc_noprof(
                __obj_size,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                unsafe {
                    *{
                        __slate_compound_4 = __SlateRecord_slab_h_532 {};
                        core::ptr::addr_of_mut!(__slate_compound_4)
                    }
                },
            );
        }
        __v2 = _res;
        __v1 = __v2;
        __v0 = __v1 as *mut iovec;
        iov = __v0;
        if ::slate_support::opaque_is_null(iov) {
            return ERR_PTR(ENOMEM.wrapping_neg() as i64) as *mut iovec;
        }
    }
    if unlikely!(compat) != 0 {
        ret = copy_compat_iovec_from_user(iov, uvec, nr_segs as u32);
    } else {
        ret = copy_iovec_from_user(iov, uvec, nr_segs);
    }
    if ret != 0 {
        if iov != fast_iov {
            unsafe { kfree(iov as *const ()) };
        }
        return ERR_PTR(ret as i64) as *mut iovec;
    }
    iov
}

/// Single segment iovec supplied by the user, import it as ITER_UBUF.
fn __import_iovec_ubuf(
    r#type: i32,
    uvec: *const iovec,
    iovp: *mut *mut iovec,
    i: *mut iov_iter,
    compat: bool,
) -> i64 {
    let iov: *mut iovec = unsafe { *iovp };
    let mut ret: i64 = 0;
    unsafe {
        *iovp = core::ptr::null_mut::<iovec>();
    }
    if compat {
        ret = copy_compat_iovec_from_user(iov, uvec, 1u32) as i64;
    } else {
        ret = copy_iovec_from_user(iov, uvec, 1u64) as i64;
    }
    if unlikely__2!(ret) != 0 {
        return ret;
    }
    ret = unsafe { import_ubuf(r#type, (*iov).iov_base, (*iov).iov_len, i) as i64 };
    if unlikely__2!(ret) != 0 {
        return ret;
    }
    unsafe { (*i).__slate_anon_4.__slate_anon_1.count as i64 }
}

#[unsafe(no_mangle)]
extern "C" fn __import_iovec(
    r#type: i32,
    uvec: *const iovec,
    nr_segs: u32,
    fast_segs: u32,
    iovp: *mut *mut iovec,
    i: *mut iov_iter,
    compat: bool,
) -> i64 {
    let mut total_len: i64 = 0;
    let mut iov: *mut iovec = core::ptr::null_mut();
    if nr_segs == 1 {
        return __import_iovec_ubuf(r#type, uvec, iovp, i, compat);
    }
    iov = iovec_from_user(
        uvec,
        nr_segs as u64,
        fast_segs as u64,
        unsafe { *iovp },
        compat,
    );
    if IS_ERR(iov as *const ()) {
        unsafe {
            *iovp = core::ptr::null_mut::<iovec>();
        }
        return PTR_ERR(iov as *const ());
    }
    // According to the Single Unix Specification we should return EINVAL if
    // an element length is < 0 when cast to ssize_t or if the total length
    // would overflow the ssize_t return value of the system call.
    //
    // Linux caps all read/write calls to MAX_RW_COUNT, and avoids the
    // overflow case.
    for seg in 0..nr_segs as u64 {
        let mut len: i64 = unsafe {
            (*iov.wrapping_offset(seg as isize)).iov_len as i64
        };
        if (unsafe { access_ok__3!((*iov.wrapping_offset(seg as isize)).iov_base, len) })
            == 0 {
            if iov != unsafe { *iovp } {
                unsafe { kfree(iov as *const ()) };
            }
            unsafe {
                *iovp = core::ptr::null_mut::<iovec>();
            }
            return EFAULT.wrapping_neg() as i64;
        }
        if (len as u64) > MAX_RW_COUNT!().wrapping_sub(total_len as u64) {
            len = MAX_RW_COUNT!().wrapping_sub(total_len as u64) as i64;
            unsafe {
                (*iov.wrapping_offset(seg as isize)).iov_len = len as u64;
            }
        }
        total_len = total_len.wrapping_add(len);
    }
    iov_iter_init(
        i,
        r#type as u32,
        iov as *const iovec,
        nr_segs as u64,
        total_len as u64,
    );
    if iov == unsafe { *iovp } {
        unsafe {
            *iovp = core::ptr::null_mut::<iovec>();
        }
    } else {
        unsafe {
            *iovp = iov;
        }
    }
    total_len
}

/// import_iovec() - Copy an array of &struct iovec from userspace
///     into the kernel, check that it is valid, and initialize a new
///     &struct iov_iter iterator to access it.
///
/// @type: One of %READ or %WRITE.
/// @uvec: Pointer to the userspace array.
/// @nr_segs: Number of elements in userspace array.
/// @fast_segs: Number of elements in @iov.
/// @iovp: (input and output parameter) Pointer to pointer to (usually small
///     on-stack) kernel array.
/// @i: Pointer to iterator that will be initialized on success.
///
/// If the array pointed to by *@iov is large enough to hold all @nr_segs,
/// then this function places %NULL in *@iov on return. Otherwise, a new
/// array will be allocated and the result placed in *@iov. This means that
/// the caller may call kfree() on *@iov regardless of whether the small
/// on-stack array was used or not (and regardless of whether this function
/// returns an error or not).
///
/// Return: Negative error code on error, bytes imported on success
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.import_iovec")]
extern "C" fn import_iovec(
    r#type: i32,
    uvec: *const iovec,
    nr_segs: u32,
    fast_segs: u32,
    iovp: *mut *mut iovec,
    i: *mut iov_iter,
) -> i64 {
    __import_iovec(r#type, uvec, nr_segs, fast_segs, iovp, i, in_compat_syscall())
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_import_iovec_721: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(i32, *const iovec, u32, u32, *mut *mut iovec, *mut iov_iter) -> i64>, *mut ()>(
        Some(import_iovec),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.import_ubuf")]
extern "C" fn import_ubuf(rw: i32, buf: *mut (), mut len: u64, i: *mut iov_iter) -> i32 {
    if len > MAX_RW_COUNT!() {
        len = MAX_RW_COUNT!();
    }
    if unlikely!(!(access_ok!(buf, len) != 0)) != 0 {
        return EFAULT.wrapping_neg();
    }
    iov_iter_ubuf(i, rw as u32, buf, len);
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_import_ubuf_722: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(i32, *mut (), u64, *mut iov_iter) -> i32>, *mut ()>(
        Some(import_ubuf),
    )
};

// iov_iter_restore() - Restore a &struct iov_iter to the same state as when
//     iov_iter_save_state() was called.
//
// @i: &struct iov_iter to restore
// @state: state to restore from
//
// Used after iov_iter_save_state() to bring restore @i, if operations may
// have advanced it.
//
// Note: only works on ITER_IOVEC, ITER_BVEC, and ITER_KVEC
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_restore_726: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, *mut iov_iter_state)>, *mut ()>(
        Some(iov_iter_restore),
    )
};

// Extract a list of contiguous pages from an ITER_FOLIOQ iterator.  This does
// not get references on the pages, nor does it get a pin on them.
fn iov_iter_extract_folioq_pages(
    i: *mut iov_iter,
    pages: *mut *mut *mut page,
    maxsize: u64,
    mut maxpages: u32,
    extraction_flags: u32,
    offset0: *mut u64,
) -> i64 {
    let mut folioq: *const folio_queue = unsafe {
        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.folioq
    };
    let mut p: *mut *mut page = core::ptr::null_mut();
    let mut nr: u32 = 0;
    let mut extracted: u64 = 0;
    let mut offset: u64 = 0;
    let mut slot: u64 = unsafe { (*i).__slate_anon_5.folioq_slot as u64 };
    if slot >= (folioq_nr_slots(folioq) as u64) {
        folioq = unsafe { (*folioq).next as *const folio_queue };
        slot = 0;
        let mut __v0: i64;
        let __ret_warn_on: i32 = ((unsafe { (*i).iov_offset }) != 0) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
            unsafe {
                core::arch::asm!(
                    "727: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 727b - ., 3; .popsection\n# {0}",
                    const 727i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_iov_iter_extract_folioq_pages_1,
                    sym __slate_asm_string_iov_iter_extract_folioq_pages_2,
                    const 1514i32,
                    const 2305i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "728: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 728b - ., 4; .popsection\n# {0}",
                    const 728i32,
                    options(nostack, att_syntax),
                );
            }
        }
        __v0 = (__ret_warn_on != 0) as i64;
        if __v0 != 0 {
            return EIO.wrapping_neg() as i64;
        }
    }
    offset = (unsafe { (*i).iov_offset }) & !PAGE_MASK!();
    unsafe {
        *offset0 = offset;
    }
    maxpages = want_pages_array(pages, maxsize, offset, maxpages) as u32;
    if maxpages == 0 {
        return ENOMEM.wrapping_neg() as i64;
    }
    p = unsafe { *pages };
    loop {
        let folio: *mut folio = folioq_folio(folioq, slot as u32);
        let offset: u64 = unsafe { (*i).iov_offset };
        let fsize: u64 = folioq_folio_size(folioq, slot as u32);
        let mut part: u64 = PAGE_SIZE!().wrapping_sub(offset % PAGE_SIZE!());
        if offset < fsize {
            let mut __v3: u64;
            let __UNIQUE_ID_x__732: u64 = part
                .wrapping_add(0)
                .wrapping_add(0)
                .wrapping_add(0);
            let mut __v4: u64;
            let __UNIQUE_ID_x__729: u64 = maxsize
                .wrapping_sub(extracted)
                .wrapping_add(0)
                .wrapping_add(0)
                .wrapping_add(0);
            let __UNIQUE_ID_y__730: u64 = fsize
                .wrapping_sub(offset)
                .wrapping_add(0)
                .wrapping_add(0)
                .wrapping_add(0);
            if __types_ok!(__UNIQUE_ID_x__729, __UNIQUE_ID_y__730) == 0 {
                unsafe { __compiletime_assert_731() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v4 = if __UNIQUE_ID_x__729 < __UNIQUE_ID_y__730 {
                __UNIQUE_ID_x__729
            } else {
                __UNIQUE_ID_y__730
            };
            let __UNIQUE_ID_y__733: u64 = __v4
                .wrapping_add(0)
                .wrapping_add(0)
                .wrapping_add(0);
            if __types_ok!(__UNIQUE_ID_x__732, __UNIQUE_ID_y__733) == 0 {
                unsafe { __compiletime_assert_734() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v3 = if __UNIQUE_ID_x__732 < __UNIQUE_ID_y__733 {
                __UNIQUE_ID_x__732
            } else {
                __UNIQUE_ID_y__733
            };
            part = __v3;
            unsafe {
                (*i).__slate_anon_4.__slate_anon_1.count = (*i).__slate_anon_4.__slate_anon_1.count
                    .wrapping_sub(part);
                (*i).iov_offset = (*i).iov_offset.wrapping_add(part);
            }
            extracted = extracted.wrapping_add(part);
            let __v5: u32 = nr;
            nr = __v5.wrapping_add(1);
            unsafe {
                *p.wrapping_offset(__v5 as isize) = folio_page!(
                    folio,
                    offset / PAGE_SIZE!()
                );
            }
        }
        if nr >= maxpages || extracted >= maxsize {
            break;
        }
        if (unsafe { (*i).iov_offset }) >= fsize {
            unsafe {
                (*i).iov_offset = 0;
            }
            slot = slot.wrapping_add(1);
            if slot == (folioq_nr_slots(folioq) as u64)
                && !::slate_support::opaque_is_null(unsafe { (*folioq).next }) {
                folioq = unsafe { (*folioq).next as *const folio_queue };
                slot = 0;
            }
        }
    }
    unsafe {
        (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.folioq = folioq;
        (*i).__slate_anon_5.folioq_slot = slot as u8;
    }
    extracted as i64
}

/// Extract a list of contiguous pages from an ITER_XARRAY iterator.  This does not
/// get references on the pages, nor does it get a pin on them.
fn iov_iter_extract_xarray_pages(
    i: *mut iov_iter,
    pages: *mut *mut *mut page,
    mut maxsize: u64,
    mut maxpages: u32,
    extraction_flags: u32,
    offset0: *mut u64,
) -> i64 {
    let mut p: *mut *mut page = core::ptr::null_mut();
    let mut folio: *mut folio = core::ptr::null_mut();
    let mut nr: u32 = 0;
    let mut offset: u32 = 0;
    let pos: i64 = unsafe {
        ((*i).__slate_anon_5.xarray_start as u64).wrapping_add((*i).iov_offset) as i64
    };
    let will_alloc: bool = ::slate_support::opaque_is_null(unsafe { *pages });
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = unsafe { (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.xarray };
        __t0.xa_index = (pos >> PAGE_SHIFT) as u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    offset = ((pos as u64) & !PAGE_MASK!()) as u32;
    unsafe {
        *offset0 = offset as u64;
    }
    maxpages = want_pages_array(pages, maxsize, offset as u64, maxpages) as u32;
    if maxpages == 0 {
        return ENOMEM.wrapping_neg() as i64;
    }
    p = unsafe { *pages };
    rcu_read_lock();
    folio = unsafe { xas_load(core::ptr::addr_of_mut!(xas)) as *mut folio };
    while !::slate_support::opaque_is_null(folio) {
        if !xas_retry(core::ptr::addr_of_mut!(xas), folio as *const ()) {
            // Has the folio moved or been split?
            if unlikely!(
                folio != (xas_reload(core::ptr::addr_of_mut!(xas)) as *mut folio)
            ) != 0 {
                xas_reset(core::ptr::addr_of_mut!(xas));
            } else {
                let __v1: u32 = nr;
                nr = __v1.wrapping_add(1);
                unsafe {
                    *p.wrapping_offset(__v1 as isize) = folio_file_page(
                        folio,
                        xas.xa_index,
                    );
                }
                if nr == maxpages {
                    break;
                }
            }
        }
        folio = xas_next(core::ptr::addr_of_mut!(xas)) as *mut folio;
    }
    rcu_read_unlock();
    if nr == 0 {
        if will_alloc {
            unsafe { kvfree(*pages as *const ()) };
            unsafe {
                *pages = core::ptr::null_mut::<*mut page>();
            }
        }
        return 0;
    }
    maxsize = min_t!(
        u64,
        (nr as u64).wrapping_mul(PAGE_SIZE!()).wrapping_sub(offset as u64),
        maxsize
    );
    iov_iter_advance(i, maxsize);
    maxsize as i64
}

/// Extract a list of virtually contiguous pages from an ITER_BVEC iterator.
/// This does not get references on the pages, nor does it get a pin on them.
fn iov_iter_extract_bvec_pages(
    i: *mut iov_iter,
    pages: *mut *mut *mut page,
    maxsize: u64,
    mut maxpages: u32,
    extraction_flags: u32,
    offset0: *mut u64,
) -> i64 {
    let mut skip: u64 = unsafe { (*i).iov_offset };
    let mut size: u64 = 0;
    let mut bi: bvec_iter = bvec_iter::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bi) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 20usize) };
    }
    let mut k: i32 = 0;
    if (unsafe { (*i).__slate_anon_5.nr_segs }) == 0 {
        return 0;
    }
    if unsafe {
        (*i).iov_offset
            == ((*(*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec).bv_len as u64)
    } {
        unsafe {
            (*i).iov_offset = 0;
            (*i).__slate_anon_5.nr_segs = (*i).__slate_anon_5.nr_segs.wrapping_sub(1);
            (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec = (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec
                .wrapping_offset(1 as isize);
        }
        skip = 0;
    }
    bi.bi_idx = 0;
    bi.bi_size = maxsize as u32;
    bi.bi_offset = skip as u32;
    maxpages = want_pages_array(pages, maxsize, skip, maxpages) as u32;
    if maxpages == 0 {
        return ENOMEM.wrapping_neg() as i64;
    }
    while bi.bi_size != 0
        && (bi.bi_idx as u64) < unsafe { (*i).__slate_anon_5.nr_segs } {
        let bv: bio_vec = bvec_iter_bvec(
            unsafe { (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec },
            bi,
        );
        // The iov_iter_extract_pages interface only allows an offset
        // into the first page.  Break out of the loop if we see an
        // offset into subsequent pages, the caller will have to call
        // iov_iter_extract_pages again for the reminder.
        if k != 0 {
            if bv.bv_offset != 0 {
                break;
            }
        } else {
            unsafe {
                *offset0 = bv.bv_offset as u64;
            }
        }
        let __v1: i32 = k;
        k = __v1.wrapping_add(1);
        unsafe {
            *(*pages).wrapping_offset(__v1 as isize) = bv.bv_page;
        }
        size = size.wrapping_add(bv.bv_len as u64);
        if (k as u32) >= maxpages {
            break;
        }
        // We are done when the end of the bvec doesn't align to a page
        // boundary as that would create a hole in the returned space.
        // The caller will handle this with another call to
        // iov_iter_extract_pages.
        if (bv.bv_offset.wrapping_add(bv.bv_len) as u64) != PAGE_SIZE!() {
            break;
        }
        {
            let __t0 = unsafe { (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.bvec };
            let __t1 = bv.bv_len;
            bvec_iter_advance_single(__t0, &mut bi, __t1)
        };
    }
    iov_iter_advance(i, size);
    size as i64
}

// Extract a list of virtually contiguous pages from an ITER_KVEC iterator.
// This does not get references on the pages, nor does it get a pin on them.
fn iov_iter_extract_kvec_pages(
    i: *mut iov_iter,
    pages: *mut *mut *mut page,
    maxsize: u64,
    mut maxpages: u32,
    extraction_flags: u32,
    offset0: *mut u64,
) -> i64 {
    let mut p: *mut *mut page = core::ptr::null_mut();
    let mut page: *mut page = core::ptr::null_mut();
    let mut kaddr: *const () = core::ptr::null();
    let mut skip: u64 = unsafe { (*i).iov_offset };
    let mut offset: u64 = 0;
    let mut len: u64 = 0;
    let mut size: u64 = 0;
    let mut k: i32 = 0;
    loop {
        if (unsafe { (*i).__slate_anon_5.nr_segs }) == 0 {
            return 0;
        }
        let mut __v0: u64;
        let __UNIQUE_ID_x__737: u64 = maxsize;
        let __UNIQUE_ID_y__738: u64 = unsafe {
            (*(*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.kvec).iov_len
                .wrapping_sub(skip)
        };
        if __types_ok!(__UNIQUE_ID_x__737, __UNIQUE_ID_y__738) == 0 {
            unsafe { __compiletime_assert_739() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__737 < __UNIQUE_ID_y__738 {
            __UNIQUE_ID_x__737
        } else {
            __UNIQUE_ID_y__738
        };
        size = __v0;
        if size != 0 {
            break;
        }
        unsafe {
            (*i).iov_offset = 0;
            (*i).__slate_anon_5.nr_segs = (*i).__slate_anon_5.nr_segs.wrapping_sub(1);
            (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.kvec = (*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.kvec
                .wrapping_offset(1 as isize);
        }
        skip = 0;
    }
    kaddr = unsafe {
        (((*(*i).__slate_anon_4.__slate_anon_1.__slate_anon_0.kvec).iov_base
                as *const u8)
            .wrapping_offset(skip as isize) as *mut ()) as *const ()
    };
    offset = (kaddr as u64) & !PAGE_MASK!();
    unsafe {
        *offset0 = offset;
    }
    maxpages = want_pages_array(pages, size, offset, maxpages) as u32;
    if maxpages == 0 {
        return ENOMEM.wrapping_neg() as i64;
    }
    p = unsafe { *pages };
    kaddr = unsafe {
        (kaddr as *const u8).wrapping_offset(-(offset as isize)) as *const ()
    };
    len = offset.wrapping_add(size);
    k = 0;
    while (k as u32) < maxpages {
        let seg: u64 = min_t!(u64, len, PAGE_SIZE!());
        if (unsafe { is_vmalloc_or_module_addr(kaddr) }) != 0 {
            page = unsafe { vmalloc_to_page(kaddr) };
        } else {
            page = virt_to_page!(kaddr);
        }
        unsafe {
            *p.wrapping_offset(k as isize) = page;
        }
        len = len.wrapping_sub(seg);
        kaddr = unsafe {
            (kaddr as *const u8).wrapping_offset(PAGE_SIZE!() as isize) as *const ()
        };
        k = k.wrapping_add(1);
    }
    size = min_t!(
        u64,
        size,
        (maxpages as u64).wrapping_mul(PAGE_SIZE!()).wrapping_sub(offset)
    );
    iov_iter_advance(i, size);
    size as i64
}

/// Extract a list of contiguous pages from a user iterator and get a pin on
/// each of them.  This should only be used if the iterator is user-backed
/// (IOBUF/UBUF).
///
/// It does not get refs on the pages, but the pages must be unpinned by the
/// caller once the transfer is complete.
///
/// This is safe to be used where background IO/DMA *is* going to be modifying
/// the buffer; using a pin rather than a ref makes forces fork() to give the
/// child a copy of the page.
fn iov_iter_extract_user_pages(
    i: *mut iov_iter,
    pages: *mut *mut *mut page,
    mut maxsize: u64,
    mut maxpages: u32,
    extraction_flags: u32,
    offset0: *mut u64,
) -> i64 {
    let mut addr: u64 = 0;
    let mut gup_flags: u32 = 0;
    let mut offset: u64 = 0;
    let will_alloc: bool = ::slate_support::opaque_is_null(unsafe { *pages });
    let mut res: i32 = 0;
    if (unsafe { (*i).data_source as i32 }) == ITER_DEST {
        gup_flags |= FOLL_WRITE;
    }
    if extraction_flags & ITER_ALLOW_P2PDMA != 0 {
        gup_flags |= FOLL_PCI_P2PDMA;
    }
    if unsafe { (*i).nofault } {
        gup_flags |= FOLL_NOFAULT;
    }
    addr = first_iovec_segment(i as *const iov_iter, &mut maxsize);
    let __v0: u64 = addr % PAGE_SIZE!();
    offset = __v0;
    unsafe {
        *offset0 = __v0;
    }
    addr &= PAGE_MASK!();
    maxpages = want_pages_array(pages, maxsize, offset, maxpages) as u32;
    if maxpages == 0 {
        return ENOMEM.wrapping_neg() as i64;
    }
    res = unsafe { pin_user_pages_fast(addr, maxpages as i32, gup_flags, *pages) };
    if unlikely!(res <= 0) != 0 {
        if will_alloc {
            unsafe { kvfree(*pages as *const ()) };
            unsafe {
                *pages = core::ptr::null_mut::<*mut page>();
            }
        }
        return res as i64;
    }
    maxsize = min_t!(
        u64,
        maxsize,
        (res as u64).wrapping_mul(PAGE_SIZE!()).wrapping_sub(offset)
    );
    iov_iter_advance(i, maxsize);
    maxsize as i64
}

/// iov_iter_extract_pages - Extract a list of contiguous pages from an iterator
/// @i: The iterator to extract from
/// @pages: Where to return the list of pages
/// @maxsize: The maximum amount of iterator to extract
/// @maxpages: The maximum size of the list of pages
/// @extraction_flags: Flags to qualify request
/// @offset0: Where to return the starting offset into (*@pages)[0]
///
/// Extract a list of contiguous pages from the current point of the iterator,
/// advancing the iterator.  The maximum number of pages and the maximum amount
/// of page contents can be set.
///
/// If *@pages is NULL, a page list will be allocated to the required size and
/// *@pages will be set to its base.  If *@pages is not NULL, it will be assumed
/// that the caller allocated a page list at least @maxpages in size and this
/// will be filled in.
///
/// @extraction_flags can have ITER_ALLOW_P2PDMA set to request peer-to-peer DMA
/// be allowed on the pages extracted.
///
/// The iov_iter_extract_will_pin() function can be used to query how cleanup
/// should be performed.
///
/// Extra refs or pins on the pages may be obtained as follows:
///
///  (*) If the iterator is user-backed (ITER_IOVEC/ITER_UBUF), pins will be
///      added to the pages, but refs will not be taken.
///      iov_iter_extract_will_pin() will return true.
///
///  (*) If the iterator is ITER_KVEC, ITER_BVEC, ITER_FOLIOQ or ITER_XARRAY, the
///      pages are merely listed; no extra refs or pins are obtained.
///      iov_iter_extract_will_pin() will return 0.
///
/// Note also:
///
///  (*) Use with ITER_DISCARD is not supported as that has no content.
///
/// On success, the function sets *@pages to the new pagelist, if allocated, and
/// sets *offset0 to the offset into the first page.
///
/// It may also return -ENOMEM and -EFAULT.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.iov_iter.iov_iter_extract_pages")]
extern "C" fn iov_iter_extract_pages(
    i: *mut iov_iter,
    pages: *mut *mut *mut page,
    mut maxsize: u64,
    maxpages: u32,
    extraction_flags: u32,
    offset0: *mut u64,
) -> i64 {
    maxsize = unsafe {
        min_t__4!(
            u64,
            min_t!(u64, maxsize, (*i).__slate_anon_4.__slate_anon_1.count),
            MAX_RW_COUNT!()
        )
    };
    if maxsize == 0 {
        return 0;
    }
    if likely!(user_backed_iter(i as *const iov_iter)) != 0 {
        return iov_iter_extract_user_pages(
            i,
            pages,
            maxsize,
            maxpages,
            extraction_flags,
            offset0,
        );
    }
    if iov_iter_is_kvec(i as *const iov_iter) {
        return iov_iter_extract_kvec_pages(
            i,
            pages,
            maxsize,
            maxpages,
            extraction_flags,
            offset0,
        );
    }
    if iov_iter_is_bvec(i as *const iov_iter) {
        return iov_iter_extract_bvec_pages(
            i,
            pages,
            maxsize,
            maxpages,
            extraction_flags,
            offset0,
        );
    }
    if iov_iter_is_folioq(i as *const iov_iter) {
        return iov_iter_extract_folioq_pages(
            i,
            pages,
            maxsize,
            maxpages,
            extraction_flags,
            offset0,
        );
    }
    if iov_iter_is_xarray(i as *const iov_iter) {
        return iov_iter_extract_xarray_pages(
            i,
            pages,
            maxsize,
            maxpages,
            extraction_flags,
            offset0,
        );
    }
    EFAULT.wrapping_neg() as i64
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_extract_pages_750: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, *mut *mut *mut page, u64, u32, u32, *mut u64) -> i64>, *mut ()>(
        Some(iov_iter_extract_pages),
    )
};

fn get_contig_folio_len(
    pages: *mut *mut page,
    num_pages: &mut u32,
    mut left: u64,
    offset: u64,
) -> u32 {
    let folio: *mut folio = unsafe { page_folio!(*pages.wrapping_offset(0 as isize)) };
    let mut contig_sz: u64 = min_t!(u64, PAGE_SIZE!().wrapping_sub(offset), left);
    let mut max_pages: u32 = 0;
    let mut i: u32 = 0;
    let mut folio_offset: u64 = 0;
    let mut len: u64 = 0;
    folio_offset = PAGE_SIZE!()
        .wrapping_mul(
            folio_page_idx(
                folio as *const folio,
                unsafe { *pages.wrapping_offset(0 as isize) as *const page },
            ),
        )
        .wrapping_add(offset);
    let mut __v1: u64;
    let __UNIQUE_ID_x__753: u64 = folio_size(folio as *const folio)
        .wrapping_sub(folio_offset);
    let __UNIQUE_ID_y__754: u64 = left;
    if __types_ok!(__UNIQUE_ID_x__753, __UNIQUE_ID_y__754) == 0 {
        unsafe { __compiletime_assert_755() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = if __UNIQUE_ID_x__753 < __UNIQUE_ID_y__754 {
        __UNIQUE_ID_x__753
    } else {
        __UNIQUE_ID_y__754
    };
    len = __v1;
    // We might COW a single page in the middle of a large folio, so we have
    // to check that all pages belong to the same folio.
    left = left.wrapping_sub(contig_sz);
    max_pages = (offset.wrapping_add(len).wrapping_add(1u64 << 12i32).wrapping_sub(1)
        / (1u64 << 12i32)) as u32;
    i = 1;
    while i < max_pages {
        let next: u64 = min_t!(u64, PAGE_SIZE!(), left);
        if (unsafe { page_folio!(*pages.wrapping_offset(i as isize)) }) != folio
            || unsafe {
                *pages.wrapping_offset(i as isize)
                    != (*pages.wrapping_offset(i.wrapping_sub(1) as isize))
                        .wrapping_offset(1 as isize)
            } {
            break;
        }
        contig_sz = contig_sz.wrapping_add(next);
        left = left.wrapping_sub(next);
        i = i.wrapping_add(1);
    }
    *num_pages = i;
    contig_sz as u32
}

// iov_iter_extract_bvecs - Extract bvecs from an iterator
// @iter:	the iterator to extract from
// @bv:		bvec return array
// @max_size:	maximum size to extract from @iter
// @nr_vecs:	number of vectors in @bv (on in and output)
// @max_vecs:	maximum vectors in @bv, including those filled before calling
// @mem_align_mask:	reject with -EINVAL if the source address or
// 		length is not aligned to this mask
// @extraction_flags: flags to qualify request
//
// Like iov_iter_extract_pages(), but returns physically contiguous ranges
// contained in a single folio as a single bvec instead of multiple entries.
//
// Returns the number of bytes extracted when successful, or a negative errno.
// If @nr_vecs was non-zero on entry, the number of successfully extracted bytes
// can be 0.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_iov_iter_extract_bvecs_759: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut iov_iter, *mut bio_vec, u64, *mut u16, u16, u32, u32) -> i64>, *mut ()>(
        Some(iov_iter_extract_bvecs),
    )
};

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string__copy_from_iter_1: [u8; 1] = *b"\0";

static __slate_asm_string__copy_from_iter_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string__copy_from_iter_flushcache_1: [u8; 1] = *b"\0";

static __slate_asm_string__copy_from_iter_flushcache_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string__copy_from_iter_nocache_1: [u8; 1] = *b"\0";

static __slate_asm_string__copy_from_iter_nocache_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string__copy_mc_to_iter_1: [u8; 1] = *b"\0";

static __slate_asm_string__copy_mc_to_iter_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string__copy_to_iter_1: [u8; 1] = *b"\0";

static __slate_asm_string__copy_to_iter_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_copy_folio_from_iter_atomic_1: [u8; 1] = *b"\0";

static __slate_asm_string_copy_folio_from_iter_atomic_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_copy_page_to_iter_1: [u8; 1] = *b"\0";

static __slate_asm_string_copy_page_to_iter_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_copy_page_to_iter_nofault_1: [u8; 1] = *b"\0";

static __slate_asm_string_copy_page_to_iter_nofault_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_first_iovec_segment_1: [u8; 1] = *b"\0";

static __slate_asm_string_first_iovec_segment_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_get_page_1: [u8; 1] = *b"\0";

static __slate_asm_string_get_page_2: [u8; 48] = *b"/home/takashi/c-corpus/linux/include/linux/mm.h\0";

static __slate_asm_string_get_page_4: [u8; 1] = *b"\0";

static __slate_asm_string_get_page_5: [u8; 48] = *b"/home/takashi/c-corpus/linux/include/linux/mm.h\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_iov_iter_bvec_0: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_bvec_1: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iov_iter_discard_0: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_discard_1: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iov_iter_extract_folioq_pages_1: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_extract_folioq_pages_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iov_iter_folio_queue_0: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_folio_queue_1: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iov_iter_gap_alignment_1: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_gap_alignment_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iov_iter_get_pages2_0: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_get_pages2_1: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iov_iter_init_0: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_init_1: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iov_iter_kvec_0: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_kvec_1: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iov_iter_restore_1: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_restore_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iov_iter_revert_1: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_revert_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iov_iter_revert_3: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_revert_4: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iov_iter_ubuf_0: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_ubuf_1: [u8; 49] = *b"/home/takashi/c-corpus/linux/include/linux/uio.h\0";

static __slate_asm_string_iov_iter_xarray_0: [u8; 1] = *b"\0";

static __slate_asm_string_iov_iter_xarray_1: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iter_folioq_get_pages_1: [u8; 1] = *b"\0";

static __slate_asm_string_iter_folioq_get_pages_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_iterate_xarray_2: [u8; 1] = *b"\0";

static __slate_asm_string_iterate_xarray_3: [u8; 54] = *b"/home/takashi/c-corpus/linux/include/linux/iov_iter.h\0";

static __slate_asm_string_iterate_xarray_5: [u8; 1] = *b"\0";

static __slate_asm_string_iterate_xarray_6: [u8; 54] = *b"/home/takashi/c-corpus/linux/include/linux/iov_iter.h\0";

static __slate_asm_string_page_copy_sane_1: [u8; 1] = *b"\0";

static __slate_asm_string_page_copy_sane_2: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";

static __slate_asm_string_want_pages_array_0: [u8; 1] = *b"\0";

static __slate_asm_string_want_pages_array_1: [u8; 44] = *b"/home/takashi/c-corpus/linux/lib/iov_iter.c\0";
