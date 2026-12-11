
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
//!
//! xsave/xrstor support.
//!
//! Author: Suresh Siddha <suresh.b.siddha@intel.com>
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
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
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
//! Begin/end of an instrumentation safe region
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! warning conditions
//! LLVM integrated assembler cam merge adjacent string literals (like
//! C and GNU-as) passed to '.ascii', but not to '.asciz' and chokes on:
//!
//!   .asciz "MODULE_" "kvm" ;
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! issue num suppressed message on exit
//! strlen("ratelimit") + 1
//! array_index_mask_nospec() - generate a mask that is ~0UL when the
//! 	bounds check succeeds and 0 otherwise
//! @idx: array element index
//! @sz: number of elements in array
//!
//! Returns:
//!     0 - (@idx < @sz)
//! const_*() definitions provide good compile-time optimizations when
//! the passed arguments can be resolved at compile time.
//! This counts to 15. Any more, it will return 16th argument.
//! We do the locked ops that don't return the old value as
//! a mask operation on a byte.
//! Defines x86 CPU feature bits
//! Compile time versions of __arch_hweightN()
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
//! AUX clock support. AUXiliary clocks are dynamically configured by
//! enabling a clock ID. These clock can be steered independently of the
//! core timekeeper. The kernel can support up to 8 auxiliary clocks, but
//! the actual limit depends on eventual architecture constraints vs. VDSO.
//! Sign Flag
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
//! Bit size and mask of CPU number stored in the per CPU data (and TSC_AUX)
//! PAGE_SHIFT determines the page size.
//!
//! Note: This definition is required because PAGE_SHIFT is used
//! in several places throughout the codebase.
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
//! Ensure that leaf 0x2 cache and TLB type values do not intersect,
//! since they share the same type field at struct cpuid_0x2_table.
//! virt_to_page(kaddr) returns a valid pointer if and only if
//! virt_addr_valid(kaddr) returns true.
//! ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
//! @n: parameter
//!
//! constant-capable log of base 2 calculation
//! - this can be used to initialise global variables from constant data, hence
//! the massive ternary operator construction
//!
//! selects the appropriately-sized optimised version depending on sizeof(n)
//! writeable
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
//! 64bit FS base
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
//! Physical address zone modifiers (see linux/mmzone.h - low four bits)
//!
//! Do not put any conditional on these. If necessary modify the definitions
//! without the underscores and use them consistently. The definitions here may
//! be used in bit comparisons.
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
//! Wrap the arch provided IRQ routines to provide appropriate checks.
//! Defines VMX CPU feature bits
//! This is the default CPU features testing macro to use in code.
//!
//! It is for detection of features which need kernel infrastructure to be
//! used.  It may *not* directly test the CPU itself.  Use the cpu_has() family
//! if you want true runtime testing of CPU features, like in hypervisor code
//! where you are supporting a possible guest feature where host support for it
//! is not relevant.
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
//! If !LOCKDEP, the value is meaningless
//! Shortcut for the queued_spin_lock_slowpath() function that allows
//! virt to hijack it.
//!
//! Returns:
//!   true - lock has been negotiated, all done;
//!   false - queued_spin_lock_slowpath() will do its thing.
//! Remapping spinlock architecture specific functions to the corresponding
//! queued spinlock functions.
//! A writer holds the lock
//! Define the various spin_lock methods.  Note we define these
//! regardless of whether CONFIG_SMP or CONFIG_PREEMPTION are set. The
//! various methods are defined as nops in the case they are not
//! required.
//! Convenience macros for the sake of set_current_state:
//! mutex_init - initialize the mutex
//! @mutex: the mutex to be initialized
//!
//! Initialize the mutex to unlocked state.
//!
//! It is not allowed to initialize an already locked mutex.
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
//! Values for SRCU Tree srcu_data ->srcu_reader_flavor, but also used by rcutorture.
//! Suits me
//! __MAX_NR_ZONES
//! percpu_counter batch for local add or sub
//! Desired design of maximum size and alignment (see RFC2553)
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
//! GFP_ZONE_BAD is a bitmap for all combinations of __GFP_DMA, __GFP_DMA32
//! __GFP_HIGHMEM and __GFP_MOVABLE that are not permitted. One flag per
//! entry starting with bit 0. Bit is set if the combination is not
//! allowed.
//! return the ->next pointer of a list_head in an rcu safe
//! way, we must not access it directly
//! array_index_nospec - sanitize an array index after a bounds check
//!
//! For a code sequence like:
//!
//!     if (index < size) {
//!         index = array_index_nospec(index, size);
//!         val = array[index];
//!     }
//!
//! ...if the CPU speculates past the bounds check then
//! array_index_nospec() will clamp the index within the range of [0,
//! size).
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
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
//! number of env pointers
//! Generate SD flag indexes
//! Resource type
//! The structure layout of user_xstateregs, used for exporting the
//! extended register state through ptrace and core-dump (NT_X86_XSTATE note)
//! interfaces will be same as the memory layout of xsave used by the processor
//! (except for the bytes 464..511, which can be used by the software) and hence
//! the size of this structure varies depending on the features supported by the
//! processor and OS. The size of the structure that users need to use can be
//! obtained by doing:
//!     cpuid_count(0xd, 0, &eax, &ptrace_xstateregs_struct_size, &ecx, &edx);
//! i.e., cpuid.(eax=0xd,ecx=0).ebx will be the size that user (debuggers, etc.)
//! need to use.
//!
//! For now, only the first 8 bytes of the software usable bytes[464..471] will
//! be used and will be set to OS enabled xstate mask (which is same as the
//! 64bit mask returned by the xgetbv's xCR0).  Users (analyzing core dump
//! remotely, etc.) can use this mask as well as the mask saved in the
//! xstate_hdr bytes and interpret what states the processor/OS supports
//! and what states are in modified/initialized conditions for the
//! particular process/thread.
//!
//! Also when the user modifies certain state FP/SSE/etc through the
//! ptrace interface, they must ensure that the header.xfeatures
//! bytes[512..519] of the memory layout are updated correspondingly.
//! i.e., for example when FP state is modified to a non-init state,
//! header.xfeatures's bit 0 must be set to '1', when SSE is modified to
//! non-init state, header.xfeatures's bit 1 must to be set to '1', etc.
//! Must be a compile-time constant, so implement it as a macro
//! Despite the naming, these are FLAGS not bits.
//! page can be read
//! stack-like segment
//! Optimisation macro.  It is equivalent to:
//!      (x & bit1) ? bit2 : 0
//! but this version is faster.
//! ("bit1" and "bit2" must be single bits)
//! Don't export symbols for KVM without vendor modules, as kvm.ko is built iff
//! at least one vendor module is enabled.
//! ***DANGEROUS*** don't add guard page
//! Currently, the max observed size in the kernel code is
//! JUMP_LABEL_NOP_SIZE/RELATIVEJUMP_SIZE, which are 5.
//! Raise it if needed.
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
// Make the optimizer believe the variable can be manipulated arbitrarily.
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
// DECLARE_FLEX_ARRAY() - Declare a flexible array usable in a union
//
// @TYPE: The type of each flexible array element
// @NAME: The name of the flexible array member
//
// In order to have a flexible array member in a union or alone in a
// struct, it needs to be wrapped in an anonymous struct with at least 1
// named member, but that member can be empty.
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
// Format: <modname>__<counter>_<line>_<fn>
// Format: __<prefix>__<iid><id>
// __swahw32 - return a word-swapped 32-bit value
// @x: value to wordswap
//
// __swahw32(0x12340000) is 0x00001234
// __swahb32 - return a high and low byte-swapped 32-bit value
// @x: value to byteswap
//
// __swahb32(0x12345678) is 0x34127856
// pr_err - Print an error-level message
// @fmt: format string
// @...: arguments for the format string
//
// This macro expands to a printk with KERN_ERR loglevel. It uses pr_fmt() to
// generate the format string.
// pr_warn - Print a warning-level message
// @fmt: format string
// @...: arguments for the format string
//
// This macro expands to a printk with KERN_WARNING loglevel. It uses pr_fmt()
// to generate the format string.
// pr_info - Print an info-level message
// @fmt: format string
// @...: arguments for the format string
//
// This macro expands to a printk with KERN_INFO loglevel. It uses pr_fmt() to
// generate the format string.
// label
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
// Prevent speculative execution past this barrier.
// Atomic operations are already serializing on x86
// The following macros are non-atomic versions of their non-underscored
// counterparts.
// Concatenate two parameters, but allow them to be expanded beforehand.
// N 32-bit words worth of info
// N 32-bit bug flags
// Intel-defined CPU features, CPUID level 0x00000001 (EDX), word 0
// "fpu" Onboard FPU
// "pse" Page Size Extensions
// "tsc" Time Stamp Counter
// "fxsr" FXSAVE/FXRSTOR, CR4.OSFXSR
// "sse"
// "pdpe1gb" GB pages
// "rdtscp" RDTSCP
// "rep_good" REP microcode works well
// "popcnt" POPCNT instruction
// XSAVE instruction enabled in the OS
// "avx" Advanced Vector Extensions
// "3dnowprefetch" 3DNow prefetch instructions
// Use compacted XSTATE (XSAVES or XSAVEC)
// "pti" Kernel Page Table Isolation enabled
// "ibpb" Indirect Branch Prediction Barrier without a guaranteed RSB flush
// Intel-defined CPU features, CPUID level 0x00000007:0 (EBX), word 9
// "fsgsbase" RDFSBASE, WRFSBASE, RDGSBASE, WRGSBASE instructions
// "erms" Enhanced REP MOVSB/STOSB instructions
// "mpx" Memory Protection Extension
// "avx512f" AVX-512 Foundation
// "smap" Supervisor Mode Access Prevention
// "clflushopt" CLFLUSHOPT instruction
// "clwb" CLWB instruction
// "intel_pt" Intel Processor Trace
// "xsavec" XSAVEC instruction
// "xsaves" XSAVES/XRSTORS instructions
// eXtended Feature Disabling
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
// "enqcmd" ENQCMD and ENQCMDS instructions
// "fsrm" Fast Short Rep Mov
// "serialize" SERIALIZE instruction
// "arch_lbr" Intel ARCH LBR
// "amx_tile" AMX tile Support
// LFENCE always serializing / synchronizes RDTSC
// Advanced Performance Extensions
// BUG word(s)
// "l1tf" CPU is affected by L1 Terminal Fault
// "div0" AMD DIV0 speculation bug
// Check that the bitops prototypes are sane
// assign_bit - Assign value to a bit in memory
// @nr: the bit to set
// @addr: the address to start counting from
// @value: the value to assign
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
// Overflow Flag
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
// No such file or directory
// No such device or address
// Argument list too long
// Try again
// Text file busy
// Memory page has hardware error
// Operation is not supported
// IS_ERR_VALUE - Detect an error pointer.
// @x: The pointer to check.
//
// Like IS_ERR(), but does not generate a compiler warning if result is unused.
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
// DOC: Page mobility and placement hints
//
// Page mobility and placement hints
//
// These flags provide hints about how mobile the page is. Pages with similar
// mobility are placed within the same pageblocks to minimise problems due
// to external fragmentation.
//
// %__GFP_MOVABLE (also a zone modifier) indicates that the page can be
// moved by page migration during memory compaction or can be reclaimed.
//
// %__GFP_RECLAIMABLE is used for slab allocations that specify
// SLAB_RECLAIM_ACCOUNT and whose pages can be freed via shrinkers.
//
// %__GFP_WRITE indicates the caller intends to dirty the page. Where possible,
// these pages will be spread between local zones to avoid all the dirty
// pages being in one zone (fair zone allocation policy).
//
// %__GFP_HARDWALL enforces the cpuset memory allocation policy.
//
// %__GFP_THISNODE forces the allocation to be satisfied from the requested
// node with no fallbacks or placement policy enforcements.
//
// %__GFP_ACCOUNT causes the allocation to be accounted to the active
// cgroup context.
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
// idle is polling for TIF_NEED_RESCHED
// re-arm the timer
// This function is needed by all SMP systems. It must _always_ be valid
// from the initial startup.
// disable sas during sighandling
// For trivial one-depth nesting of a lock-class, the following
// global define can be used. (Subsystems with multiple levels
// of nesting should define their own lock-nesting subclasses.)
// Writer mask
// Remapping rwlock architecture specific functions to the corresponding
// queued rwlock functions.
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
// Implementation specific max size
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
// list_for_each_entry_rcu	-	iterate over rcu list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
// @cond:	optional lockdep expression if called from non-RCU protection.
//
// This list-traversal primitive may safely run concurrently with
// the _rcu list-mutation primitives such as list_add_rcu()
// as long as the traversal is guarded by rcu_read_lock().
// return the first or the next element in an RCU protected hlist
// Currently stuck as a macro due to indirect forward reference to
// linux/mmzone.h's __section_mem_map_addr() definition:
// All top-level MITIGATION_PAGE_TABLE_ISOLATION page tables are order-1 pages
// (8k-aligned and 8k in size).  The kernel one is at the beginning 4k and
// the user one is in the last 4k.  To switch between them, you
// just need to flip the 12th bit in their addresses.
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
// __get_user - Get a simple variable from user space, with less checking.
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
// Caller must check the pointer with access_ok() before calling this
// function.
//
// Return: zero on success, or -EFAULT on error.
// On error, the variable @x is set to zero.
// ptr must be evaluated and assigned to the temporary __ptr_pu before
// the assignment of x to __val_pu, to avoid any function calls
// involved in the ptr expression (possibly implicitly generated due
// to KASAN) from clobbering %ax.
// eval x once
// eval ptr once
// put_user - Write a simple value into user space.
// @x:   Value to copy to user space.
// @ptr: Destination address, in user space.
//
// Context: User context only. This function may sleep if pagefaults are
//          enabled.
//
// This macro copies a single simple value from kernel space to user
// space.  It supports simple types like char and int, but not larger
// data types like structures or arrays.
//
// @ptr must have pointer-to-simple-variable type, and @x must be assignable
// to the result of dereferencing @ptr.
//
// Return: zero on success, or -EFAULT on error.
// __put_user - Write a simple value into user space, with less checking.
// @x:   Value to copy to user space.
// @ptr: Destination address, in user space.
//
// Context: User context only. This function may sleep if pagefaults are
//          enabled.
//
// This macro copies a single simple value from kernel space to user
// space.  It supports simple types like char and int, but not larger
// data types like structures or arrays.
//
// @ptr must have pointer-to-simple-variable type, and @x must be assignable
// to the result of dereferencing @ptr.
//
// Caller must check the pointer with access_ok() before calling this
// function.
//
// Return: zero on success, or -EFAULT on error.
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
// kmem_cache_alloc and friends return pointers aligned to ARCH_SLAB_MINALIGN.
// kmalloc and friends return pointers aligned to both ARCH_KMALLOC_MINALIGN
// and ARCH_SLAB_MINALIGN, but here we only assume the former alignment.
// SLUB directly allocates requests fitting in to an order-1 page
// (PAGE_SIZE*2).  Larger requests are passed to the page allocator.
// Maximum size for which we actually use a slab cache
// Define gfp bits that should not be set for KMALLOC_NORMAL.
// per-IO, return -EAGAIN if operation would block
// per-IO O_APPEND
// per-IO negation of O_APPEND
// Atomic Write
// buffered IO that drops the cache after reading or writing data
// mask of flags supported by the kernel
// Set the IDR flag and the IDR_FREE tag
// Generate SD flag bits
// Resource extended types
// No address assigned yet
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// page can be written
// page can be executed
// page may be used for atomic ops
// perform synchronous page faults for the mapping
// pages are locked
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
/// @a is a power of 2 value
macro_rules! ALIGN__2 {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL__2!($x, $a)
    };
}

/// @a is a power of 2 value
macro_rules! ALIGN {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL!($x, $a)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__8 {
    () => {
        ((core::mem::size_of::<[*const u8; 21]>() as u64)
                / (core::mem::size_of::<*const u8>() as u64))
            .wrapping_add(__must_be_array__6!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__17 {
    () => {
        ((core::mem::size_of::<[u16; 20]>() as u64)
                / (core::mem::size_of::<u16>() as u64))
            .wrapping_add(__must_be_array__23!() as u64)
    };
}

const BITS_PER_LONG: i32 = 64i32;

macro_rules! BITS_PER_TYPE {
    ($type:ty) => {
        (core::mem::size_of::<$type>() as u64).wrapping_mul(8)
    };
}

macro_rules! BIT_MASK {
    ($nr:expr) => {
        UL!() << ($nr) % 64
    };
}

macro_rules! BIT_ULL {
    ($nr:expr) => {
        ULL!() << $nr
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

const CPUID_LEAF_TILE: i32 = 0x1di32;

const CPUID_LEAF_XSTATE: i32 = 0x0di32;

const EBUSY: i32 = 16i32;

const EFAULT: i32 = 14i32;

const EINVAL: i32 = 22i32;

const ENOMEM: i32 = 12i32;

const ENOSPC: i32 = 28i32;

const EOPNOTSUPP: i32 = 95i32;

const EPERM: i32 = 1i32;

macro_rules! FPU_GUEST_PERM_LOCKED {
    () => {
        BIT_ULL!(63i32)
    };
}

const FXSAVE_SIZE: i32 = 512i32;

macro_rules! GENMASK_INPUT_CHECK {
    () => {
        BUILD_BUG_ON_ZERO!()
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

macro_rules! GENMASK {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE!(u64, $h, $l)
    };
}

const HZ: i32 = 1000i32;

const INT_MAX: i32 = (!0u32 >> 1i32) as i32;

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

/// IS_MODULE(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'm', 0
/// otherwise.  CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1" in
/// autoconf.h.
macro_rules! IS_MODULE {
    () => {
        __is_defined!()
    };
}

const LONG_MAX: i64 = (!0u64 >> 1i32) as i64;

const MSEC_PER_SEC: i64 = 1000i64;

const MSR_IA32_XFD: i32 = 0x000001c4i32;

const MSR_IA32_XSS: i32 = 0x00000da0i32;

const NT_X86_XSAVE_LAYOUT: i32 = 0x205i32;

const PF_KTHREAD: i32 = 0x00200000i32;

const PF_USER_WORKER: i32 = 0x00004000i32;

const PKEY_DISABLE_ACCESS: i32 = 0x1i32;

const PKEY_DISABLE_WRITE: i32 = 0x2i32;

const PKRU_AD_BIT: u32 = 0x1u32;

const PKRU_BITS_PER_PKEY: i32 = 2i32;

const PKRU_WD_BIT: u32 = 0x2u32;

macro_rules! RELOC_HIDE {
    ($ptr:expr, $off:expr) => {
        (($ptr) as u64).wrapping_add(($off) as u64) as *mut ()
    };
}

macro_rules! REQUIRED_MASK_BIT_SET__2 {
    ($x:expr) => {
        (if (($x) as i32) >> 5i32 == 0 {
            0x0700a169
        } else if (($x) as i32) >> 5i32 == 1 {
            0x20000000
        } else if (($x) as i32) >> 5i32 == 3 {
            0x02308000
        } else {
            0
        }) & 1u32 << ((($x) as i32) & 31)
    };
}

macro_rules! SOFTIRQ_DISABLE_OFFSET {
    () => {
        2u64.wrapping_mul(1u64 << 0i32.wrapping_add(8i32))
    };
}

const SRCU_READ_FLAVOR_FAST: i32 = 0x4i32;

const TIF_NEED_FPU_LOAD: i32 = 19i32;

macro_rules! TP_ARGS {
    ($fpu:expr) => {
        $fpu
    };
}

macro_rules! ULL {
    () => {
        _ULL!()
    };
}

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! X86_CR4_OSXSAVE {
    () => {
        _BITUL!(18i32)
    };
}

macro_rules! X86_EFLAGS_IF {
    () => {
        _BITUL!(9i32)
    };
}

/// "xsave" XSAVE/XRSTOR/XSETBV/XGETBV instructions
macro_rules! X86_FEATURE_XSAVE {
    () => {
        4i32.wrapping_mul(32i32).wrapping_add(26)
    };
}

const XCOMP_BV_COMPACTED_FORMAT: u64 = (1i32 as u64) << 63i32;

const XCR_XFEATURE_ENABLED_MASK: i32 = 0x00000000i32;

macro_rules! XFEATURE_MASK_APX {
    () => {
        1i32 << (XFEATURE_APX as i32)
    };
}

macro_rules! XFEATURE_MASK_BNDCSR {
    () => {
        1i32 << (XFEATURE_BNDCSR as i32)
    };
}

macro_rules! XFEATURE_MASK_BNDREGS {
    () => {
        1i32 << (XFEATURE_BNDREGS as i32)
    };
}

macro_rules! XFEATURE_MASK_FPSSE {
    () => {
        1i32 << (XFEATURE_FP as i32) | 1i32 << (XFEATURE_SSE as i32)
    };
}

/// The feature mask required to restore FPU state:
/// - All user states which are not eagerly switched in switch_to()/exec()
/// - The suporvisor states
macro_rules! XFEATURE_MASK_FPSTATE {
    () => {
        (1i32 << (XFEATURE_FP as i32) | 1i32 << (XFEATURE_SSE as i32)
            | 1i32 << (XFEATURE_YMM as i32) | 1i32 << (XFEATURE_OPMASK as i32)
            | 1i32 << (XFEATURE_ZMM_Hi256 as i32) | 1i32 << (XFEATURE_Hi16_ZMM as i32)
            | 1i32 << (XFEATURE_PKRU as i32) | 1i32 << (XFEATURE_BNDREGS as i32)
            | 1i32 << (XFEATURE_BNDCSR as i32)
            | (1i32 << (XFEATURE_XTILE_DATA as i32)
                | 1i32 << (XFEATURE_XTILE_CFG as i32)) | 1i32 << (XFEATURE_APX as i32))
            & !(1i32 << (XFEATURE_PKRU as i32))
            | (1i32 << (XFEATURE_PASID as i32) | 1i32 << (XFEATURE_CET_USER as i32)
                | 1i32 << (XFEATURE_CET_KERNEL as i32))
    };
}

macro_rules! XFEATURE_MASK_FP {
    () => {
        1i32 << (XFEATURE_FP as i32)
    };
}

/// Supervisor features which are enabled only in guest FPUs
macro_rules! XFEATURE_MASK_GUEST_SUPERVISOR {
    () => {
        1i32 << (XFEATURE_CET_KERNEL as i32)
    };
}

/// A supervisor state component may not always contain valuable information,
/// and its size may be huge. Saving/restoring such supervisor state components
/// at each context switch can cause high CPU and space overhead, which should
/// be avoided. Such supervisor state components should only be saved/restored
/// on demand. The on-demand supervisor features are set in this mask.
///
/// Unlike the existing supported supervisor features, an independent supervisor
/// feature does not allocate a buffer in task->fpu, and the corresponding
/// supervisor state component cannot be saved/restored at each context switch.
///
/// To support an independent supervisor feature, a developer should follow the
/// dos and don'ts as below:
/// - Do dynamically allocate a buffer for the supervisor state component.
/// - Do manually invoke the XSAVES/XRSTORS instruction to save/restore the
///   state component to/from the buffer.
/// - Don't set the bit corresponding to the independent supervisor feature in
///   IA32_XSS at run time, since it has been set at boot time.
macro_rules! XFEATURE_MASK_INDEPENDENT {
    () => {
        1i32 << (XFEATURE_LBR as i32)
    };
}

macro_rules! XFEATURE_MASK_LBR {
    () => {
        1i32 << (XFEATURE_LBR as i32)
    };
}

macro_rules! XFEATURE_MASK_PKRU {
    () => {
        1i32 << (XFEATURE_PKRU as i32)
    };
}

macro_rules! XFEATURE_MASK_SSE {
    () => {
        1i32 << (XFEATURE_SSE as i32)
    };
}

/// All supervisor states including supported and unsupported states.
macro_rules! XFEATURE_MASK_SUPERVISOR_ALL {
    () => {
        1i32 << (XFEATURE_PASID as i32) | 1i32 << (XFEATURE_CET_USER as i32)
            | 1i32 << (XFEATURE_CET_KERNEL as i32) | 1i32 << (XFEATURE_LBR as i32)
            | 1i32 << (XFEATURE_PT_UNIMPLEMENTED_SO_FAR as i32)
    };
}

/// All currently supported supervisor features
macro_rules! XFEATURE_MASK_SUPERVISOR_SUPPORTED {
    () => {
        1i32 << (XFEATURE_PASID as i32) | 1i32 << (XFEATURE_CET_USER as i32)
            | 1i32 << (XFEATURE_CET_KERNEL as i32)
    };
}

/// Features which are dynamically enabled for a process on request
macro_rules! XFEATURE_MASK_USER_DYNAMIC {
    () => {
        1i32 << (XFEATURE_XTILE_DATA as i32)
    };
}

/// All currently supported user features
macro_rules! XFEATURE_MASK_USER_SUPPORTED {
    () => {
        1i32 << (XFEATURE_FP as i32) | 1i32 << (XFEATURE_SSE as i32)
            | 1i32 << (XFEATURE_YMM as i32) | 1i32 << (XFEATURE_OPMASK as i32)
            | 1i32 << (XFEATURE_ZMM_Hi256 as i32) | 1i32 << (XFEATURE_Hi16_ZMM as i32)
            | 1i32 << (XFEATURE_PKRU as i32) | 1i32 << (XFEATURE_BNDREGS as i32)
            | 1i32 << (XFEATURE_BNDCSR as i32)
            | (1i32 << (XFEATURE_XTILE_DATA as i32)
                | 1i32 << (XFEATURE_XTILE_CFG as i32)) | 1i32 << (XFEATURE_APX as i32)
    };
}

macro_rules! XFEATURE_MASK_YMM {
    () => {
        1i32 << (XFEATURE_YMM as i32)
    };
}

const XSAVE_HDR_SIZE: i32 = 64i32;

macro_rules! XSTATE_FLAG_ALIGNED64 {
    () => {
        BIT!(1i32)
    };
}

macro_rules! XSTATE_FLAG_SUPERVISOR {
    () => {
        BIT!(0i32)
    };
}

macro_rules! _AC {
    () => {
        __AC!()
    };
}

const _BITOPS_LONG_SHIFT: i32 = 6i32;

macro_rules! _BITUL {
    ($x:expr) => {
        _UL!() << $x
    };
}

macro_rules! _ULL {
    () => {
        _AC!()
    };
}

macro_rules! _UL {
    () => {
        _AC!()
    };
}

macro_rules! __AC {
    () => {
        1u64
    };
}

macro_rules! __ALIGN_KERNEL_MASK {
    ($x:expr, $mask:expr) => {
        $x.wrapping_add($mask) & !$mask
    };
}

macro_rules! __ALIGN_KERNEL__2 {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL_MASK!($x, (($a) as u32).wrapping_sub(1))
    };
}

macro_rules! __ALIGN_KERNEL {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL_MASK!($x, (($a) as u64).wrapping_sub(1))
    };
}

macro_rules! __WRITE_ONCE__11 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut u64, $val)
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

macro_rules! __assume_ctx_lock {
    ($var:expr) => {
        $var;
    };
}

macro_rules! __chk_user_ptr {
    () => {
        0i32;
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

macro_rules! __must_be_array__6 {
    () => {
        core::mem::size_of::<__SlateRecord_xstate_c_150>() as i32
    };
}

macro_rules! __must_be_array__23 {
    () => {
        core::mem::size_of::<__SlateRecord_xstate_c_864>() as i32
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__2 {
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
        ((const { core::mem::size_of::<*mut srcu_ctr>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut srcu_ctr>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut srcu_ctr>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut srcu_ctr>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__3 {
    () => {
        ((const { core::mem::size_of::<*mut tracepoint_func>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut tracepoint_func>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut tracepoint_func>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut tracepoint_func>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word {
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

macro_rules! __printk_index_emit {
    () => {};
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
        if is_signed_type__4!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32.wrapping_mul(((core::mem::size_of::<i64>() as u64) < 4) as i32),
                )
        }
    };
}

macro_rules! __stringify_1 {
    () => {
        c"XFEATURE_XTILE_DATA".as_ptr() as *mut u8
    };
}

macro_rules! __stringify {
    () => {
        __stringify_1!()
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

macro_rules! __types_ok__3 {
    ($ux:expr, $uy:expr) => {
        __sign_use__3!($ux) & __sign_use__3!($uy)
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
macro_rules! __verify_pcpu_ptr__4 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<u64>() as *const ();
        __vpp_verify;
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
macro_rules! __verify_pcpu_ptr__14 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<*mut fpu>() as *const ();
        __vpp_verify;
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
macro_rules! __verify_pcpu_ptr__2 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<i32>() as *const ();
        __vpp_verify;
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
macro_rules! __verify_pcpu_ptr__3 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<*mut task_struct>()
            as *const ();
        __vpp_verify;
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
macro_rules! __verify_pcpu_ptr__8 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<__SlateRecord_types_h_195>()
            as *const ();
        __vpp_verify;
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
macro_rules! __verify_pcpu_ptr__9 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<i64>() as *const ();
        __vpp_verify;
    };
}

macro_rules! absolute_pointer {
    ($val:expr) => {
        RELOC_HIDE!(($val) as *mut (), 0i32)
    };
}

macro_rules! alloc_tag_restore {
    () => {};
}

/// If more than 16 keys are ever supported, a thorough audit
/// will be necessary to ensure that the types that store key
/// numbers and masks have sufficient capacity.
macro_rules! arch_max_pkey__2 {
    () => {
        if (__static_cpu_has__const2(16i32.wrapping_mul(32i32).wrapping_add(4) as u16)
            as i32) != 0 {
            16i32
        } else {
            1i32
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
macro_rules! bitop {
    ($nr:expr, $addr:expr) => {
        {
            let __v: i32 = if (unsafe {
                __slate_intrinsic_a39e427d3b6c2df4($nr)
                    && __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0)
            }) && (($addr) as u64) != 0
                && unsafe {
                    __slate_intrinsic_f217c4720f04f6db(*(($addr) as *const u64))
                } {
                const_test_bit(($nr) as u64, ($addr) as *const u64) as i32
            } else {
                _test_bit(($nr) as u64, ($addr) as *const u64) as i32
            };
            __v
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
macro_rules! bitop__2 {
    ($nr:expr, $addr:expr) => {
        {
            let __v: i32 = if 0i32 != 0i32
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

macro_rules! boot_cpu_has__2 {
    ($bit:expr) => {
        cpu_has__2!(core::ptr::addr_of_mut!(boot_cpu_data), $bit)
    };
}

macro_rules! clear_thread_flag {
    ($flag:expr) => {
        clear_ti_thread_flag(current_thread_info!(), $flag);
    };
}

macro_rules! cpu_has__2 {
    ($c:expr, $bit:expr) => {
        {
            let __v: i32 = if (unsafe { __slate_intrinsic_b52e897e44daaa8($bit) })
                && REQUIRED_MASK_BIT_SET__2!($bit) != 0 {
                1i32
            } else {
                test_cpu_cap!($c, $bit) as i32
            };
            __v
        }
    };
}

macro_rules! current_thread_info {
    () => {
        get_current() as *mut thread_info
    };
}

/// instrument_put_user() - add instrumentation to put_user()-like macros
/// @from: source address
/// @ptr: userspace pointer to copy to
/// @size: number of bytes to copy
///
/// put_user() and friends are fragile, so it may depend on the implementation
/// whether the instrumentation happens before or after the data is copied from
/// the userspace.
macro_rules! instrument_put_user {
    ($from:expr, $ptr:expr) => {
        kmsan_copy_to_user(
            ($ptr) as *mut (),
            core::ptr::addr_of_mut!($from) as *const (),
            core::mem::size_of::<u64>() as u64,
            0u64,
        );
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
macro_rules! is_signed_type__4 {
    () => {
        (1i32.wrapping_neg() as i64) < (1i32 as i64)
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

/// Subtract two ktime_t variables. rem = lhs -rhs:
macro_rules! ktime_sub {
    ($lhs:expr, $rhs:expr) => {
        $lhs.wrapping_sub($rhs)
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

macro_rules! lockdep_assert_held {
    ($l:expr) => {
        __assume_ctx_lock!($l);
    };
}

macro_rules! native_wrmsrq {
    ($msr:expr, $val:expr) => {
        __wrmsrq($msr, $val);
    };
}

macro_rules! offsetof__22 {
    () => {
        576u64
    };
}

macro_rules! offsetof__31 {
    () => {
        512u64
    };
}

macro_rules! offsetof__36 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, xmm_space) as u64
    };
}

macro_rules! offsetof__16 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, mxcsr) as u64
    };
}

macro_rules! offsetof__20 {
    () => {
        core::mem::offset_of!(task_struct, thread_node) as u64
    };
}

macro_rules! preempt_count_add__2 {
    ($val:expr) => {
        __preempt_count_add(($val) as i32);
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

/// printk - print a kernel message
/// @fmt: format string
///
/// This is printk(). It can be called from any context. We want it to work.
///
/// If printk indexing is enabled, _printk() is called from printk_index_wrap.
/// Otherwise, printk is simply #defined to _printk.
///
/// We try to grab the console_lock. If we succeed, it's easy - we log the
/// output and call the console drivers.  If we fail to get the semaphore, we
/// place the output into the log buffer and return. The current holder of
/// the console_sem will notice the new output in console_unlock(); and will
/// send it to the consoles before releasing the lock.
///
/// One effect of this deferred printing is that code which calls printk() and
/// then changes console_loglevel may break. This is because console_loglevel
/// is inspected when the actual printing occurs.
///
/// See also:
/// printf(3)
///
/// See the vsnprintf() documentation for format string extensions over C99.
macro_rules! printk__9 {
    ($fmt:expr) => {
        printk_index_wrap__3!($fmt);
    };
}

/// printk - print a kernel message
/// @fmt: format string
///
/// This is printk(). It can be called from any context. We want it to work.
///
/// If printk indexing is enabled, _printk() is called from printk_index_wrap.
/// Otherwise, printk is simply #defined to _printk.
///
/// We try to grab the console_lock. If we succeed, it's easy - we log the
/// output and call the console drivers.  If we fail to get the semaphore, we
/// place the output into the log buffer and return. The current holder of
/// the console_sem will notice the new output in console_unlock(); and will
/// send it to the consoles before releasing the lock.
///
/// One effect of this deferred printing is that code which calls printk() and
/// then changes console_loglevel may break. This is because console_loglevel
/// is inspected when the actual printing occurs.
///
/// See also:
/// printf(3)
///
/// See the vsnprintf() documentation for format string extensions over C99.
macro_rules! printk__2 {
    ($fmt:expr, $__VA_ARGS____0:expr) => {
        printk_index_wrap!($fmt, $__VA_ARGS____0);
    };
}

/// printk - print a kernel message
/// @fmt: format string
///
/// This is printk(). It can be called from any context. We want it to work.
///
/// If printk indexing is enabled, _printk() is called from printk_index_wrap.
/// Otherwise, printk is simply #defined to _printk.
///
/// We try to grab the console_lock. If we succeed, it's easy - we log the
/// output and call the console drivers.  If we fail to get the semaphore, we
/// place the output into the log buffer and return. The current holder of
/// the console_sem will notice the new output in console_unlock(); and will
/// send it to the consoles before releasing the lock.
///
/// One effect of this deferred printing is that code which calls printk() and
/// then changes console_loglevel may break. This is because console_loglevel
/// is inspected when the actual printing occurs.
///
/// See also:
/// printf(3)
///
/// See the vsnprintf() documentation for format string extensions over C99.
macro_rules! printk__4 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr) => {
        printk_index_wrap!($fmt, $__VA_ARGS____0, $__VA_ARGS____1, $__VA_ARGS____2);
    };
}

/// printk - print a kernel message
/// @fmt: format string
///
/// This is printk(). It can be called from any context. We want it to work.
///
/// If printk indexing is enabled, _printk() is called from printk_index_wrap.
/// Otherwise, printk is simply #defined to _printk.
///
/// We try to grab the console_lock. If we succeed, it's easy - we log the
/// output and call the console drivers.  If we fail to get the semaphore, we
/// place the output into the log buffer and return. The current holder of
/// the console_sem will notice the new output in console_unlock(); and will
/// send it to the consoles before releasing the lock.
///
/// One effect of this deferred printing is that code which calls printk() and
/// then changes console_loglevel may break. This is because console_loglevel
/// is inspected when the actual printing occurs.
///
/// See also:
/// printf(3)
///
/// See the vsnprintf() documentation for format string extensions over C99.
macro_rules! printk {
    ($fmt:expr) => {
        printk_index_wrap__2!($fmt);
    };
}

/// printk - print a kernel message
/// @fmt: format string
///
/// This is printk(). It can be called from any context. We want it to work.
///
/// If printk indexing is enabled, _printk() is called from printk_index_wrap.
/// Otherwise, printk is simply #defined to _printk.
///
/// We try to grab the console_lock. If we succeed, it's easy - we log the
/// output and call the console drivers.  If we fail to get the semaphore, we
/// place the output into the log buffer and return. The current holder of
/// the console_sem will notice the new output in console_unlock(); and will
/// send it to the consoles before releasing the lock.
///
/// One effect of this deferred printing is that code which calls printk() and
/// then changes console_loglevel may break. This is because console_loglevel
/// is inspected when the actual printing occurs.
///
/// See also:
/// printf(3)
///
/// See the vsnprintf() documentation for format string extensions over C99.
macro_rules! printk__5 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr) => {
        printk_index_wrap!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3
        );
    };
}

/// printk - print a kernel message
/// @fmt: format string
///
/// This is printk(). It can be called from any context. We want it to work.
///
/// If printk indexing is enabled, _printk() is called from printk_index_wrap.
/// Otherwise, printk is simply #defined to _printk.
///
/// We try to grab the console_lock. If we succeed, it's easy - we log the
/// output and call the console drivers.  If we fail to get the semaphore, we
/// place the output into the log buffer and return. The current holder of
/// the console_sem will notice the new output in console_unlock(); and will
/// send it to the consoles before releasing the lock.
///
/// One effect of this deferred printing is that code which calls printk() and
/// then changes console_loglevel may break. This is because console_loglevel
/// is inspected when the actual printing occurs.
///
/// See also:
/// printf(3)
///
/// See the vsnprintf() documentation for format string extensions over C99.
macro_rules! printk__3 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        printk_index_wrap!($fmt, $__VA_ARGS____0, $__VA_ARGS____1);
    };
}

/// printk - print a kernel message
/// @fmt: format string
///
/// This is printk(). It can be called from any context. We want it to work.
///
/// If printk indexing is enabled, _printk() is called from printk_index_wrap.
/// Otherwise, printk is simply #defined to _printk.
///
/// We try to grab the console_lock. If we succeed, it's easy - we log the
/// output and call the console drivers.  If we fail to get the semaphore, we
/// place the output into the log buffer and return. The current holder of
/// the console_sem will notice the new output in console_unlock(); and will
/// send it to the consoles before releasing the lock.
///
/// One effect of this deferred printing is that code which calls printk() and
/// then changes console_loglevel may break. This is because console_loglevel
/// is inspected when the actual printing occurs.
///
/// See also:
/// printf(3)
///
/// See the vsnprintf() documentation for format string extensions over C99.
macro_rules! printk__7 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr) => {
        printk_index_wrap!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3,
            $__VA_ARGS____4,
            $__VA_ARGS____5
        );
    };
}

macro_rules! printk_index_wrap__3 {
    ($_fmt:expr) => {
        let mut __v: i32;
        __printk_index_emit!();
        __v = unsafe { _printk(($_fmt) as *const u8, c"FXSAVE".as_ptr() as *mut u8) };
    };
}

macro_rules! printk_index_wrap__2 {
    ($_fmt:expr) => {
        let mut __v: i32;
        __printk_index_emit!();
        __v = unsafe { _printk(($_fmt) as *const u8) };
    };
}

macro_rules! printk_index_wrap {
    ($_fmt:expr $(, $__VA_ARGS__:expr)*) => {
        let mut __v: i32;
        __printk_index_emit!();
        __v = unsafe { _printk(($_fmt) as *const u8, $($__VA_ARGS__,)*) };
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

macro_rules! raw_spin_lock_irq {
    ($lock:expr) => {
        unsafe { _raw_spin_lock_irq($lock) };
    };
}

macro_rules! raw_spin_unlock_irq {
    ($lock:expr) => {
        unsafe { _raw_spin_unlock_irq($lock) };
    };
}

/// roundup - round up to the next specified multiple
/// @x: the value to up
/// @y: multiple to round up to
///
/// Rounds @x up to next multiple of @y. If @y will always be a power
/// of 2, consider using the faster round_up().
macro_rules! roundup__2 {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u64;
            let __y: i32 = $y;
            __v = ($x.wrapping_add(__y.wrapping_sub(1) as u64) / (__y as u64))
                .wrapping_mul(__y as u64);
            __v
        }
    };
}

macro_rules! set_cpu_cap {
    ($c:expr, $bit:expr) => {
        set_bit(
            ($bit) as i64,
            unsafe { (*$c).__slate_anon_9.x86_capability.as_mut_ptr() as *mut u64 },
        );
    };
}

/// sizeof_field() - Report the size of a struct field in bytes
///
/// @TYPE: The structure containing the field of interest
/// @MEMBER: The field to return the size of
macro_rules! sizeof_field__2 {
    () => {
        core::mem::size_of::<[u32; 64]>() as u64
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

const small_cpumask_bits: u32 = 64i32 as u32;

macro_rules! static_branch_enable {
    ($x:expr) => {
        unsafe { static_key_enable(core::ptr::addr_of_mut!((*$x).key)) };
    };
}

macro_rules! static_branch_unlikely__6 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const6(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                0i32 != 0i32,
            );
            __v = !(!branch) as i64;
            __v
        }
    };
}

macro_rules! static_branch_unlikely {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const1(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                0i32 != 0i32,
            );
            __v = !(!branch) as i64;
            __v
        }
    };
}

macro_rules! static_branch_unlikely__7 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const7(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                0i32 != 0i32,
            );
            __v = !(!branch) as i64;
            __v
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

macro_rules! test_bit__3 {
    ($nr:expr, $addr:expr) => {
        bitop__2!($nr, $addr)
    };
}

macro_rules! test_bit {
    ($nr:expr, $addr:expr) => {
        bitop!($nr, $addr)
    };
}

macro_rules! test_cpu_cap {
    ($c:expr, $bit:expr) => {
        arch_test_bit(
            ($bit) as u64,
            unsafe {
                ((*$c).__slate_anon_9.x86_capability.as_mut_ptr() as *mut u64)
                    as *const u64
            },
        )
    };
}

macro_rules! test_thread_flag {
    ($flag:expr) => {
        test_ti_thread_flag(current_thread_info!(), $flag)
    };
}

macro_rules! tracepoint_enabled__4 {
    () => {
        unsafe {
            static_branch_unlikely!(core::ptr::addr_of_mut!(__tracepoint_write_msr.key))
        }
    };
}

macro_rules! type_max {
    () => {
        __type_max!()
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

macro_rules! unlikely {
    ($x:expr) => {
        !(!(($x) != 0)) as i64
    };
}

macro_rules! unlikely__2 {
    ($x:expr) => {
        !(!$x) as i64
    };
}

macro_rules! unlikely__3 {
    ($x:expr) => {
        !$x.is_null() as i64
    };
}

unsafe extern "C" {
    static mut __SCK__WARN_trap: static_call_key;
    static kmsg_fops: file_operations;
    static mut alternatives_patched: i32;
    static mut this_cpu_off: u64;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut __cpu_online_mask: cpumask;
    static mut fpu_kernel_cfg: fpu_state_config;
    static mut fpu_user_cfg: fpu_state_config;
    static mut guest_default_cfg: vcpu_fpu_config;
    static mut boot_cpu_data: cpuinfo_x86;
    static mut cpu_caps_set: [u32; 24];
    static cpuinfo_op: seq_operations;
    static mut __preempt_count: u64;
    static mut __SCK__preempt_schedule: static_call_key;
    static mut cpu_number: i32;
    static mut __tracepoint_write_msr: tracepoint;
    static mut jiffies: u64;
    static mut fpu_fpregs_owner_ctx: *mut fpu;
    static mut xstate_fx_sw_bytes: [u64; 6];
    static mut __fpu_state_size_dynamic: static_key_false;
    static mut tracepoint_srcu: srcu_struct;
    static mut __SCK__tp_func_x86_fpu_regs_activated: static_call_key;
    static mut __tracepoint_x86_fpu_regs_activated: tracepoint;
    static mut init_fpstate: fpstate;
    static mut mxcsr_feature_mask: u32;
    static mut xfd_state: u64;
    fn __WARN_trap(arg0: *mut bug_entry, ...);
    fn __SCT__WARN_trap(arg0: *mut bug_entry, ...);
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_4();
    fn static_key_enable(arg0: *mut static_key);
    fn ____wrong_branch_error() -> bool;
    fn _find_next_bit(arg0: *const u64, arg1: u64, arg2: u64) -> u64;
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memchr_inv(arg0: *const (), arg1: i32, arg2: u64) -> *mut ();
    fn x86_task_fpu(arg0: *mut task_struct) -> *mut fpu;
    fn setup_clear_cpu_cap(arg0: u32);
    fn __local_bh_enable_ip(arg0: u64, arg1: u32);
    fn _raw_spin_lock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irq(arg0: *mut raw_spinlock);
    fn do_trace_write_msr(arg0: u32, arg1: u64, arg2: i32);
    fn rcu_is_watching() -> bool;
    fn __compiletime_assert_160();
    fn __srcu_check_read_flavor(arg0: *mut srcu_struct, arg1: i32);
    fn __bad_copy_from();
    fn __bad_copy_to();
    fn __copy_overflow(arg0: i32, arg1: u64);
    fn cr4_update_irqsoff(arg0: u64, arg1: u64);
    fn _copy_from_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_361();
    fn __compiletime_assert_386();
    fn ksize(arg0: *const ()) -> u64;
    fn get_sigframe_size() -> u64;
    fn seq_putc(arg0: *mut seq_file, arg1: u8);
    fn seq_put_decimal_ll(arg0: *mut seq_file, arg1: *const u8, arg2: i64);
    fn vzalloc_noprof(arg0: u64) -> *mut ();
    fn vfree(arg0: *const ());
    fn dump_emit(arg0: *mut coredump_params, arg1: *const (), arg2: i32) -> i32;
    fn dump_align(arg0: *mut coredump_params, arg1: i32) -> i32;
    fn sort(
        arg0: *mut (),
        arg1: u64,
        arg2: u64,
        arg3: Option<unsafe extern "C" fn(*const (), *const ()) -> i32>,
        arg4: Option<unsafe extern "C" fn(*mut (), *mut (), i32)>,
    );
    fn restore_fpregs_from_fpstate(arg0: *mut fpstate, arg1: u64);
    fn update_regset_xstate_info(arg0: u32, arg1: u64);
    fn __traceiter_x86_fpu_regs_activated(arg0: *mut (), arg1: *mut fpu) -> i32;
    fn __SCT__tp_func_x86_fpu_regs_activated(arg0: *mut (), arg1: *mut fpu) -> i32;
    fn __compiletime_assert_534();
    fn fpstate_reset(arg0: *mut fpu);
    fn __compiletime_assert_567();
    fn __compiletime_assert_574();
    fn __compiletime_assert_578();
    fn __compiletime_assert_583();
    fn __compiletime_assert_625();
    fn __compiletime_assert_626();
    fn __compiletime_assert_627();
    fn __compiletime_assert_628();
    fn __compiletime_assert_629();
    fn __compiletime_assert_630();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
    #[link_name = "llvm.objectsize.i64.p0"]
    fn __slate_intrinsic_2913c0303de876b3(
        arg0: *const (),
        arg1: bool,
        arg2: bool,
        arg3: bool,
    ) -> u64;
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_a39e427d3b6c2df4(arg0: i32) -> bool;
    #[link_name = "llvm.is.constant.i16"]
    fn __slate_intrinsic_b52e897e44daaa8(arg0: u16) -> bool;
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_e1c548fa55baa574(arg0: i64) -> bool;
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_f217c4720f04f6db(arg0: u64) -> bool;
}

// generic data direction definitions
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
struct static_call_site {
    addr: i32,
    key: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_static_call_types_h_65 {
    r#type: u64,
    mods: *mut static_call_mod,
    sites: *mut static_call_site,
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

#[inline(always)]
unsafe extern "C" fn __WARN_validate_printf(fmt: *const u8, mut __va_args: ...) {}

// inhibit tail-call optimization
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
struct lock_class_key {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct lockdep_map {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct bug_entry {
    bug_addr_disp: i32,
    format_disp: i32,
    file_disp: i32,
    line: u16,
    flags: u16,
}

#[inline(always)]
fn const_test_bit(nr: u64, addr: *const u64) -> bool {
    let p: *const u64 = (addr as *const u64).wrapping_offset(BIT_WORD!(nr) as isize);
    let mask: u64 = BIT_MASK!(nr);
    let val: u64 = unsafe { *p };
    val & mask != 0
}

#[inline(always)]
fn arch_set_bit(nr: i64, addr: *mut u64) {
    if unsafe { __slate_intrinsic_e1c548fa55baa574(nr) } {
        unsafe {
            core::arch::asm!(
                "lock orb {1:l},({0:r})",
                in(reg) (((addr as *mut ()) as *const u8)
                    .wrapping_offset((nr >> 3i32) as isize) as *mut ()) as *mut u8,
                in(reg) 1i32 << (nr & 7i64),
                options(nostack, att_syntax),
            );
        }
    } else {
        unsafe {
            core::arch::asm!(
                "lock  btsq  {1:r},({0:r})",
                in(reg) addr as *mut i64,
                in(reg) nr,
                options(nostack, att_syntax),
            );
        }
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

#[inline(always)]
fn arch_test_bit(nr: u64, addr: *const u64) -> bool {
    (if unsafe { __slate_intrinsic_f217c4720f04f6db(nr) } {
        constant_test_bit(nr as i64, addr) as i32
    } else {
        variable_test_bit(nr as i64, addr) as i32
    }) != 0
}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_ptrace_h_144 {
    cs: u16,
    csx: u64,
    fred_cs: fred_cs,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_ptrace_h_156 {
    ss: u16,
    ssx: u64,
    fred_ss: fred_ss,
}

// ffz - find first zero bit in word
// @word: The word to search
//
// Undefined if no zero exists, so code should check against ~0UL first.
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

fn kmsan_copy_to_user(to: *mut (), from: *const (), to_copy: u64, left: u64) {}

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
        if unlikely!(__ret_warn_on) != 0 {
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
fn set_bit(nr: i64, addr: *mut u64) {
    instrument_atomic_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_set_bit(nr, addr);
}

#[inline(always)]
fn clear_bit(nr: i64, addr: *mut u64) {
    instrument_atomic_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_clear_bit(nr, addr);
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
struct fred_cs {
    __slate_bits_0: __slate_bits::__SlateBits98U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fred_ss {
    __slate_bits_0: __slate_bits::__SlateBits99U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pt_regs {
    r15: u64,
    r14: u64,
    r13: u64,
    r12: u64,
    bp: u64,
    bx: u64,
    r11: u64,
    r10: u64,
    r9: u64,
    r8: u64,
    ax: u64,
    cx: u64,
    dx: u64,
    si: u64,
    di: u64,
    orig_ax: u64,
    ip: u64,
    __slate_anon_17: __SlateRecord_ptrace_h_144,
    flags: u64,
    sp: u64,
    __slate_anon_20: __SlateRecord_ptrace_h_156,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct math_emu_info {
    ___orig_eip: i64,
    regs: *mut pt_regs,
}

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
#[inline(always)]
fn __this_cpu_preempt_check(op: *const u8) {}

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
#[inline(always)]
fn get_current() -> *mut task_struct {
    if IS_ENABLED!() != 0 {
        let mut __v0: *mut task_struct;
        if true {
            unsafe { __compiletime_assert_4() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = core::ptr::null_mut::<task_struct>();
        return __v0;
    }
    let mut __v1: *mut task_struct;
    let mut pscr_ret__: *mut task_struct = core::ptr::null_mut();
    __verify_pcpu_ptr__3!();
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

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct leaf_0x0_0 {
    __slate_bits_0: __slate_bits::__SlateBits104U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_jump_label_h_95 {
    r#type: u64,
    entries: *mut jump_entry,
    next: *mut static_key_mod,
}

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct leaf_0x1_0 {
    __slate_bits_0: __slate_bits::__SlateBits105U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_mod {}

#[repr(C)]
#[derive(Clone, Copy)]
struct leaf_parse_info {
    nr_entries: u32,
}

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
#[repr(C)]
#[derive(Clone, Copy)]
struct cpuid_leaves {
    leaf_0x0_0: [leaf_0x0_0; 1],
    leaf_0x0_0_info: leaf_parse_info,
    leaf_0x1_0: [leaf_0x1_0; 1],
    leaf_0x1_0_info: leaf_parse_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cpuid_table {
    leaves: cpuid_leaves,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct range {
    start: u64,
    end: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_find_h_67 {}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_types_h_41 {
    __slate_anon_0: __SlateRecord_types_h_42,
    __slate_anon_1: __SlateRecord_types_h_46,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_types_h_42 {
    rip: u64,
    rdp: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_types_h_46 {
    fip: u32,
    fcs: u32,
    foo: u32,
    fos: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_types_h_64 {
    padding1: [u32; 12],
    sw_reserved: [u32; 12],
}

// No need to mask any bits for !PAE
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pgtable_types_h_368 {
    pud: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits129U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key {
    enabled: __SlateRecord_types_h_188,
    __slate_anon_1: __SlateRecord_jump_label_h_95,
}

#[inline(always)]
fn arch_static_branch__const1(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_write_msr,
            const 0u8,
            label {
                __slate_asm_target = true;
            },
            options(nostack, att_syntax),
        );
    }
    if __slate_asm_target {
        return true;
    } else {
        return false;
    }
}

#[inline(always)]
fn arch_static_branch__const6(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0} + {1} + 2 - . \n\t.popsection \n\t",
            sym __fpu_state_size_dynamic,
            const 0u8,
            label {
                __slate_asm_target = true;
            },
            options(nostack, att_syntax),
        );
    }
    if __slate_asm_target {
        return true;
    } else {
        return false;
    }
}

#[inline(always)]
fn arch_static_branch__const7(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_x86_fpu_regs_activated,
            const 0u8,
            label {
                __slate_asm_target = true;
            },
            options(nostack, att_syntax),
        );
    }
    if __slate_asm_target {
        return true;
    } else {
        return false;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct jump_entry {
    code: i32,
    target: i32,
    key: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_false {
    key: static_key,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct orc_entry {
    sp_offset: i16,
    bp_offset: i16,
    __slate_bits_0: __slate_bits::__SlateBits136U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_types_h_219 {
    bndcsr: mpx_bndcsr,
    pad_to_64_bytes: [u8; 64],
}

#[inline(always)]
fn native_irq_disable() {
    unsafe {
        core::arch::asm!("cli", options(nostack, att_syntax));
    }
}

#[inline(always)]
fn native_irq_enable() {
    unsafe {
        core::arch::asm!("sti", options(nostack, att_syntax));
    }
}

#[inline(always)]
fn arch_atomic64_inc(v: *mut __SlateRecord_types_h_195) {
    unsafe {
        core::arch::asm!(
            "lock incq ({0:r})\n# {1}",
            in(reg) core::ptr::addr_of_mut!((*v).counter),
            in(reg) core::ptr::addr_of!((*v).counter),
            options(nostack, att_syntax),
        );
    }
}

#[inline(always)]
fn raw_atomic64_inc(v: *mut __SlateRecord_types_h_195) {
    arch_atomic64_inc(v);
}

#[inline(always)]
fn raw_atomic_long_inc(v: *mut __SlateRecord_types_h_195) {
    raw_atomic64_inc(v);
}

#[inline(always)]
fn atomic_long_inc(v: *mut __SlateRecord_types_h_195) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_inc(v);
}

#[inline(always)]
fn find_next_bit(addr: *const u64, size: u64, offset: u64) -> u64 {
    if small_const_nbits!(size) {
        let mut val: u64 = 0;
        if unlikely__2!(offset >= size) != 0 {
            return size;
        }
        val = (unsafe { *addr }) & GENMASK!(size.wrapping_sub(1), offset);
        return if val != 0 { __ffs!(val) } else { size };
    }
    unsafe { _find_next_bit(addr, size, offset) }
}

// same as for_each_set_bit() but use bit as value to start with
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

#[inline(always)]
fn cpu_max_bits_warn(cpu: u32, bits: u32) {}

#[inline(always)]
fn cpumask_check(cpu: u32) -> u32 {
    cpu_max_bits_warn(cpu, small_cpumask_bits);
    cpu
}

// for_each_cpu - iterate over every cpu in a mask
// @cpu: the (optionally unsigned) integer iterator
// @mask: the cpumask pointer
//
// After the loop, cpu is >= nr_cpu_ids.
#[inline(always)]
fn cpumask_test_cpu(cpu: i32, cpumask: *const cpumask) -> bool {
    (unsafe { test_bit__3!(cpumask_check(cpu as u32), (*cpumask).bits.as_ptr()) }) != 0
}

// to_cpumask - convert a NR_CPUS bitmap to a struct cpumask *
// @bitmap: the bitmap
//
// There are a few places where cpumask_var_t isn't appropriate and
// static cpumasks must be used (eg. very early boot), yet we don't
// expose the definition of 'struct cpumask'.
//
// This does the conversion, and can be used as a constant initializer.
#[inline(always)]
fn cpu_online(cpu: u32) -> bool {
    cpumask_test_cpu(
        cpu as i32,
        core::ptr::addr_of_mut!(__cpu_online_mask) as *const cpumask,
    )
}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_processor_h_111 {
    hw_cpu_type: u32,
    __slate_anon_1: __SlateRecord_processor_h_113,
    __slate_anon_2: __SlateRecord_processor_h_119,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_processor_h_113 {
    __slate_bits_0: __slate_bits::__SlateBits186U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_processor_h_119 {
    __slate_bits_0: __slate_bits::__SlateBits187U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_processor_h_136 {
    __slate_anon_0: __SlateRecord_processor_h_142,
    x86_vfm: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_processor_h_142 {
    x86_model: u8,
    x86: u8,
    x86_vendor: u8,
    x86_reserved: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_processor_h_154 {
    intel_platform_id: u8,
    amd_unused: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_processor_h_177 {
    x86_capability: [u32; 24],
    x86_capability_alignment: u64,
}

fn rdpkru() -> u32 {
    let ecx: u32 = 0;
    let mut edx: u32 = 0;
    let mut pkru: u32 = 0;
    // "rdpkru" instruction.  Places PKRU contents in to EAX,
    // clears EDX and requires that ecx=0.
    unsafe {
        core::arch::asm!(
            "rdpkru",
            lateout("ax") pkru,
            lateout("dx") edx,
            in("cx") ecx,
            options(nostack, att_syntax),
        );
    }
    pkru
}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

fn wrpkru(pkru: u32) {
    let ecx: u32 = 0;
    let edx: u32 = 0;
    // "wrpkru" instruction.  Loads contents in EAX to PKRU,
    // requires that ecx = edx = 0.
    unsafe {
        core::arch::asm!(
            "wrpkru",
            in("ax") pkru,
            in("cx") ecx,
            in("dx") edx,
            options(nostack, att_syntax),
        );
    }
}

// Instruction encoding provided for binutils backwards compatibility.
#[repr(C)]
#[derive(Clone, Copy)]
struct fregs_state {
    cwd: u32,
    swd: u32,
    twd: u32,
    fip: u32,
    fcs: u32,
    foo: u32,
    fos: u32,
    st_space: [u32; 20],
    status: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct fxregs_state {
    cwd: u16,
    swd: u16,
    twd: u16,
    fop: u16,
    __slate_anon_4: __SlateRecord_types_h_41,
    mxcsr: u32,
    mxcsr_mask: u32,
    st_space: [u32; 32],
    xmm_space: [u32; 64],
    padding: [u32; 12],
    __slate_anon_10: __SlateRecord_types_h_64,
}

// Copy both mxcsr & mxcsr_flags with a single u64 memcpy:
#[repr(C)]
#[derive(Clone, Copy)]
struct swregs_state {
    cwd: u32,
    swd: u32,
    twd: u32,
    fip: u32,
    fcs: u32,
    foo: u32,
    fos: u32,
    st_space: [u32; 20],
    ftop: u8,
    changed: u8,
    lookahead: u8,
    no_update: u8,
    rm: u8,
    alimit: u8,
    info: *mut math_emu_info,
    entry_eip: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct reg_128_bit {
    regbytes: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

#[repr(C)]
#[derive(Clone, Copy)]
struct reg_256_bit {
    regbytes: [u8; 32],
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

#[repr(C)]
#[derive(Clone, Copy)]
struct reg_512_bit {
    regbytes: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct reg_1024_byte {
    regbytes: [u8; 1024],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ymmh_struct {
    hi_ymm: [reg_128_bit; 16],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct mpx_bndreg {
    lower_bound: u64,
    upper_bound: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mpx_bndreg_state {
    bndreg: [mpx_bndreg; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct mpx_bndcsr {
    bndcfgu: u64,
    bndstatus: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mpx_bndcsr_state {
    __slate_anon_0: __SlateRecord_types_h_219,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mutex_waiter {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct avx_512_opmask_state {
    opmask_reg: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

#[repr(C)]
#[derive(Clone, Copy)]
struct avx_512_zmm_uppers_state {
    zmm_upper: [reg_256_bit; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct avx_512_hi16_state {
    hi16_zmm: [reg_512_bit; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct pkru_state {
    pkru: u32,
    pad: u32,
}

impl pkru_state {
    const ZERO: Self = Self {
        pkru: 0u32,
        pad: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cet_user_state {
    user_cet: u64,
    user_ssp: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct cet_supervisor_state {
    pl0_ssp: u64,
    pl1_ssp: u64,
    pl2_ssp: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct xtile_cfg {
    tcfg: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xtile_data {
    tmm: reg_1024_byte,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct apx_state {
    egpr: [u64; 16],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct ia32_pasid_state {
    pasid: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct xstate_header {
    xfeatures: u64,
    xcomp_bv: u64,
    reserved: [u64; 6],
}

impl xstate_header {
    const ZERO: Self = Self {
        xfeatures: 0u64,
        xcomp_bv: 0u64,
        reserved: [0u64; 6],
    };
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct xregs_state {
    i387: fxregs_state,
    header: xstate_header,
    extended_state_area: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
union fpregs_state {
    fsave: fregs_state,
    fxsave: fxregs_state,
    soft: swregs_state,
    xsave: xregs_state,
    __padding: [u8; 4096],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fpstate {
    size: u32,
    user_size: u32,
    xfeatures: u64,
    user_xfeatures: u64,
    xfd: u64,
    __slate_bits_0: __slate_bits::__SlateBits177U0,
    regs: fpregs_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fpu_state_perm {
    __state_perm: u64,
    __state_size: u32,
    __user_state_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fpu {
    last_cpu: u32,
    avx512_timestamp: u64,
    fpstate: *mut fpstate,
    __task_fpstate: *mut fpstate,
    perm: fpu_state_perm,
    guest_perm: fpu_state_perm,
    __fpstate: fpstate,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fpu_guest {
    xfeatures: u64,
    xfd_err: u64,
    uabi_size: u32,
    fpstate: *mut fpstate,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct vcpu_fpu_config {
    size: u32,
    features: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fpu_state_config {
    max_size: u32,
    default_size: u32,
    max_features: u64,
    default_features: u64,
    legacy_features: u64,
    independent_features: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cpuinfo_topology {
    apicid: u32,
    initial_apicid: u32,
    pkg_id: u32,
    die_id: u32,
    cu_id: u32,
    core_id: u32,
    logical_pkg_id: u32,
    logical_die_id: u32,
    logical_core_id: u32,
    amd_node_id: u32,
    llc_id: u32,
    l2c_id: u32,
    __slate_anon_12: __SlateRecord_processor_h_111,
    cpu_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cpuinfo_x86 {
    __slate_anon_0: __SlateRecord_processor_h_136,
    x86_stepping: u8,
    __slate_anon_2: __SlateRecord_processor_h_154,
    x86_tlbsize: i32,
    vmx_capability: [u32; 5],
    x86_virt_bits: u8,
    x86_phys_bits: u8,
    extended_cpuid_level: u32,
    cpuid_level: i32,
    __slate_anon_9: __SlateRecord_processor_h_177,
    x86_vendor_id: [u8; 16],
    x86_model_id: [u8; 64],
    topo: cpuinfo_topology,
    cpuid: cpuid_table,
    x86_cache_size: u32,
    x86_cache_alignment: i32,
    x86_cache_max_rmid: i32,
    x86_cache_occ_scale: i32,
    x86_cache_mbm_width_offset: i32,
    x86_power: i32,
    loops_per_jiffy: u64,
    ppin: u64,
    x86_clflush_size: u16,
    booted_cores: u16,
    cpu_index: u16,
    smt_active: bool,
    microcode: u32,
    x86_cache_bits: u8,
    __slate_bits_0: __slate_bits::__SlateBits102U0,
}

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
    __slate_bits_0: __slate_bits::__SlateBits137U0,
    pkru: u32,
}

#[inline(always)]
fn __static_cpu_has__const2(bit: u16) -> bool {
    let mut __slate_asm_target: usize = 0usize;
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t# ALT: oldinstr\n771:\n\tjmp 6f\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 3*32+21)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tjmp {4}\n775:\n.popsection\n\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte {0}\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\t\n775:\n.popsection\n.pushsection .altinstr_aux,\"ax\"\n6:\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n testb ${1}, {2}+112(%rip)\n jnz {3}\n jmp {4}\n.popsection\n",
            const 516u16,
            const 16i32,
            sym boot_cpu_data,
            label {
                __slate_asm_target = 1usize;
            },
            label {
                __slate_asm_target = 2usize;
            },
            options(nostack, att_syntax),
        );
    }
    if __slate_asm_target != 1usize {
        if __slate_asm_target == 2usize {
            return false;
        }
    }
    true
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
fn __static_cpu_has__const3(bit: u16) -> bool {
    let mut __slate_asm_target: usize = 0usize;
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t# ALT: oldinstr\n771:\n\tjmp 6f\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 3*32+21)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tjmp {4}\n775:\n.popsection\n\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte {0}\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\t\n775:\n.popsection\n.pushsection .altinstr_aux,\"ax\"\n6:\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n testb ${1}, {2}+67(%rip)\n jnz {3}\n jmp {4}\n.popsection\n",
            const 154u16,
            const 4i32,
            sym boot_cpu_data,
            label {
                __slate_asm_target = 1usize;
            },
            label {
                __slate_asm_target = 2usize;
            },
            options(nostack, att_syntax),
        );
    }
    if __slate_asm_target != 1usize {
        if __slate_asm_target == 2usize {
            return false;
        }
    }
    true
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

#[inline(always)]
fn __static_cpu_has__const4(bit: u16) -> bool {
    let mut __slate_asm_target: usize = 0usize;
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t# ALT: oldinstr\n771:\n\tjmp 6f\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 3*32+21)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tjmp {4}\n775:\n.popsection\n\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte {0}\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\t\n775:\n.popsection\n.pushsection .altinstr_aux,\"ax\"\n6:\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n testb ${1}, {2}+88(%rip)\n jnz {3}\n jmp {4}\n.popsection\n",
            const 323u16,
            const 8i32,
            sym boot_cpu_data,
            label {
                __slate_asm_target = 1usize;
            },
            label {
                __slate_asm_target = 2usize;
            },
            options(nostack, att_syntax),
        );
    }
    if __slate_asm_target != 1usize {
        if __slate_asm_target == 2usize {
            return false;
        }
    }
    true
}

#[inline(always)]
fn __static_cpu_has__const5(bit: u16) -> bool {
    let mut __slate_asm_target: usize = 0usize;
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t# ALT: oldinstr\n771:\n\tjmp 6f\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 3*32+21)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tjmp {4}\n775:\n.popsection\n\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte {0}\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\t\n775:\n.popsection\n.pushsection .altinstr_aux,\"ax\"\n6:\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n testb ${1}, {2}+86(%rip)\n jnz {3}\n jmp {4}\n.popsection\n",
            const 304u16,
            const 1i32,
            sym boot_cpu_data,
            label {
                __slate_asm_target = 1usize;
            },
            label {
                __slate_asm_target = 2usize;
            },
            options(nostack, att_syntax),
        );
    }
    if __slate_asm_target != 1usize {
        if __slate_asm_target == 2usize {
            return false;
        }
    }
    true
}

#[inline(always)]
fn __static_cpu_has__const8(bit: u16) -> bool {
    let mut __slate_asm_target: usize = 0usize;
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t# ALT: oldinstr\n771:\n\tjmp 6f\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 3*32+21)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tjmp {4}\n775:\n.popsection\n\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte {0}\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\t\n775:\n.popsection\n.pushsection .altinstr_aux,\"ax\"\n6:\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n testb ${1}, {2}+77(%rip)\n jnz {3}\n jmp {4}\n.popsection\n",
            const 234u16,
            const 4i32,
            sym boot_cpu_data,
            label {
                __slate_asm_target = 1usize;
            },
            label {
                __slate_asm_target = 2usize;
            },
            options(nostack, att_syntax),
        );
    }
    if __slate_asm_target != 1usize {
        if __slate_asm_target == 2usize {
            return false;
        }
    }
    true
}

#[inline(always)]
fn __static_cpu_has__const9(bit: u16) -> bool {
    let mut __slate_asm_target: usize = 0usize;
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t# ALT: oldinstr\n771:\n\tjmp 6f\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 3*32+21)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tjmp {4}\n775:\n.popsection\n\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte {0}\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\t\n775:\n.popsection\n.pushsection .altinstr_aux,\"ax\"\n6:\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n testb ${1}, {2}+88(%rip)\n jnz {3}\n jmp {4}\n.popsection\n",
            const 324u16,
            const 16i32,
            sym boot_cpu_data,
            label {
                __slate_asm_target = 1usize;
            },
            label {
                __slate_asm_target = 2usize;
            },
            options(nostack, att_syntax),
        );
    }
    if __slate_asm_target != 1usize {
        if __slate_asm_target == 2usize {
            return false;
        }
    }
    true
}

#[inline(always)]
fn __static_cpu_has__const10(bit: u16) -> bool {
    let mut __slate_asm_target: usize = 0usize;
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t# ALT: oldinstr\n771:\n\tjmp 6f\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 3*32+21)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tjmp {4}\n775:\n.popsection\n\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte {0}\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\t\n775:\n.popsection\n.pushsection .altinstr_aux,\"ax\"\n6:\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n testb ${1}, {2}+88(%rip)\n jnz {3}\n jmp {4}\n.popsection\n",
            const 321u16,
            const 2i32,
            sym boot_cpu_data,
            label {
                __slate_asm_target = 1usize;
            },
            label {
                __slate_asm_target = 2usize;
            },
            options(nostack, att_syntax),
        );
    }
    if __slate_asm_target != 1usize {
        if __slate_asm_target == 2usize {
            return false;
        }
    }
    true
}

#[inline(always)]
fn __static_cpu_has__const11(bit: u16) -> bool {
    let mut __slate_asm_target: usize = 0usize;
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t# ALT: oldinstr\n771:\n\tjmp 6f\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 3*32+21)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tjmp {4}\n775:\n.popsection\n\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte {0}\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\t\n775:\n.popsection\n.pushsection .altinstr_aux,\"ax\"\n6:\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n testb ${1}, {2}+122(%rip)\n jnz {3}\n jmp {4}\n.popsection\n",
            const 595u16,
            const 8i32,
            sym boot_cpu_data,
            label {
                __slate_asm_target = 1usize;
            },
            label {
                __slate_asm_target = 2usize;
            },
            options(nostack, att_syntax),
        );
    }
    if __slate_asm_target != 1usize {
        if __slate_asm_target == 2usize {
            return false;
        }
    }
    true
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

// We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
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
struct llist_head {
    first: *mut llist_node,
}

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

// 32-bit address space on 64 bits
fn clear_ti_thread_flag(ti: *mut thread_info, flag: i32) {
    clear_bit(flag as i64, unsafe { core::ptr::addr_of_mut!((*ti).flags) });
}

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

fn test_ti_thread_flag(ti: *mut thread_info, flag: i32) -> i32 {
    unsafe { test_bit!(flag, core::ptr::addr_of_mut!((*ti).flags)) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct alloc_tag_counters {
    bytes: u64,
    calls: u64,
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
struct alloc_tag {
    ct: codetag,
    counters: *mut alloc_tag_counters,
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
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
}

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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sysv_shm {
    shm_clist: list_head,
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
struct plist_node {
    prio: i32,
    prio_list: list_head,
    node_list: list_head,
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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
struct rq_flags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_signal_h_23 {
    sig: [u64; 1],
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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sigpending {
    list: list_head,
    signal: __SlateRecord_signal_h_23,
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
struct k_sigaction {
    sa: sigaction,
}

#[inline(always)]
fn __local_bh_disable_ip(ip: u64, cnt: u32) {
    preempt_count_add__2!(cnt);
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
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

fn local_bh_disable() {
    let mut __v0: u64;
    let mut __here: u64 = 0;
    unsafe {
        core::arch::asm!(
            "lea 0(%rip), {0:r}",
            lateout(reg) __here,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v0 = __here;
    __local_bh_disable_ip(__v0, SOFTIRQ_DISABLE_OFFSET!() as u32);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

fn local_bh_enable() {
    let mut __v0: u64;
    let mut __here: u64 = 0;
    unsafe {
        core::arch::asm!(
            "lea 0(%rip), {0:r}",
            lateout(reg) __here,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v0 = __here;
    unsafe { __local_bh_enable_ip(__v0, SOFTIRQ_DISABLE_OFFSET!() as u32) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tracepoint_func {
    func: *mut (),
    data: *mut (),
    prio: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tracepoint_ext {
    regfunc: Option<unsafe extern "C" fn() -> i32>,
    unregfunc: Option<unsafe extern "C" fn()>,
    __slate_bits_0: __slate_bits::__SlateBits280U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct tracepoint {
    name: *const u8,
    key: static_key_false,
    static_call_key: *mut static_call_key,
    static_call_tramp: *mut (),
    iterator: *mut (),
    probestub: *mut (),
    funcs: *mut tracepoint_func,
    ext: *mut tracepoint_ext,
}

// If a tracepoint needs to be called from a header file, it is not
// recommended to call it directly, as tracepoints in header files
// may cause side-effects and bloat the kernel. Instead, use
// tracepoint_enabled() to test if the tracepoint is enabled, then if
// it is, call a wrapper function defined in a C file that will then
// call the tracepoint.
//
// For "trace_foo_bar()", you would need to create a wrapper function
// in a C file to call trace_foo_bar():
//   void do_trace_foo_bar(args) { trace_foo_bar(args); }
// Then in the header file, declare the tracepoint:
//   DECLARE_TRACEPOINT(foo_bar);
// And call your wrapper:
//   static inline void some_inlined_function() {
//            [..]
//            if (tracepoint_enabled(foo_bar))
//                    do_trace_foo_bar(args);
//            [..]
//   }
//
// Note: tracepoint_enabled(foo_bar) is equivalent to trace_foo_bar_enabled()
//   but is safe to have in headers, where trace_foo_bar_enabled() is not.
// Always evaluate the 'subclass' argument to avoid that the compiler
// warns about set-but-not-used variables when building with
// CONFIG_DEBUG_LOCK_ALLOC=n and with W=1.
#[inline(always)]
fn spin_lock_irq(lock: *mut spinlock) {
    unsafe {
        raw_spin_lock_irq!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[inline(always)]
fn spin_unlock_irq(lock: *mut spinlock) {
    unsafe {
        raw_spin_unlock_irq!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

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
struct uprobe {}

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
struct rseq_ids {
    __slate_anon_0: __SlateRecord_rseq_types_h_74,
    node_id: u32,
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
struct uprobe_xol_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_mm_cid {
    active: u32,
    cid: u32,
    node: hlist_node,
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

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct mm_cid_pcpu {
    cid: u32,
}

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
struct seqcount_spinlock {
    seqcount: seqcount,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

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
struct ldt_struct {}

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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct unwind_task_info {
    unwind_mask: __SlateRecord_types_h_195,
    cache: *mut unwind_cache,
    work: callback_head,
    id: unwind_task_id,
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
struct load_weight {
    weight: u64,
    inv_weight: u32,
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
    __slate_bits_0: __slate_bits::__SlateBits343U0,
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

// Number of contexts where an event can trigger:
//      task, softirq, hardirq, nmi.
#[repr(C)]
#[derive(Clone, Copy)]
struct wake_q_node {
    next: *mut wake_q_node,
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
struct kmap_ctrl {}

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
    __slate_bits_0: __slate_bits::__SlateBits67U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits67U1,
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
    __slate_bits_2: __slate_bits::__SlateBits67U2,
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
struct folio_queue {}

// I am an IDLE thread
// Allocating memory to free memory. See memalloc_noreclaim_save()
// All allocations inherit GFP_NOFS. See memalloc_nfs_save()
// All allocations inherit GFP_NOIO. See memalloc_noio_save()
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
struct bio_vec {}

#[inline(always)]
fn __wrmsrq(msr: u32, val: u64) {
    unsafe {
        core::arch::asm!(
            "1: wrmsr\n2:\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long (2b) - .\n .long 8 \n .popsection\n",
            in("cx") msr,
            in("ax") val as u32,
            in("dx") (val >> 32i32) as u32,
            options(nostack, att_syntax),
        );
    }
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
struct sock {}

fn native_write_msr(msr: u32, val: u64) {
    native_wrmsrq!(msr, val);
    if tracepoint_enabled__4!() != 0 {
        unsafe { do_trace_write_msr(msr, val, 0i32) };
    }
}

fn wrmsrq(msr: u32, val: u64) {
    native_write_msr(msr, val);
}

// Instruction opcode for WRMSRNS supported in binutils >= 2.40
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
struct rhash_head {
    next: *mut rhash_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kref {
    refcount: refcount_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcu_gp_seq {
    norm: u64,
    exp: u64,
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
struct mnt_idmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct completion {
    done: u32,
    wait: swait_queue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

// Change timeval to jiffies, trying to avoid the
// most obvious overflows..
//
// And some not so obvious.
//
// Note that we don't want to return LONG_MAX, because
// for various timeout reasons we often end up having
// to wait "jiffies+1" in order to guarantee that we wait
// at _least_ "jiffies" - so "jiffies+1" had better still
// be positive.
fn jiffies_to_msecs(j: u64) -> u32 {
    ((MSEC_PER_SEC / (HZ as i64)) as u64).wrapping_mul(j) as u32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
struct delayed_work {
    work: work_struct,
    timer: timer_list,
    wq: *mut workqueue_struct,
    cpu: i32,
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
struct rcu_segcblist {
    head: *mut callback_head,
    tails: [*mut *mut callback_head; 4],
    gp_seq: [rcu_gp_seq; 4],
    len: i64,
    seglen: [i64; 4],
    flags: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct srcu_ctr {
    srcu_locks: __SlateRecord_types_h_195,
    srcu_unlocks: __SlateRecord_types_h_195,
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
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
    rcu: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pidfs_attr {}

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
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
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
struct srcu_struct {
    srcu_ctrp: *mut srcu_ctr,
    sda: *mut srcu_data,
    srcu_reader_flavor: u8,
    dep_map: lockdep_map,
    srcu_sup: *mut srcu_usage,
}

fn __srcu_read_lock_fast(ssp: *mut srcu_struct) -> *mut srcu_ctr {
    let mut __v0: *mut srcu_ctr;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut srcu_ctr>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_160() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*ssp).srcu_ctrp) as *const *mut srcu_ctr,
        )
    };
    let scp: *mut srcu_ctr = __v0;
    if IS_ENABLED!() == 0 {
        __verify_pcpu_ptr__9!();
        match (const { core::mem::size_of::<i64>() }) as u64 {
            1 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:({0:r})",
                            in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                as u64) as *mut i64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                    as u64) as *mut i64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = ((1i32 as u64) & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                    as u64) as *mut i64,
                                in(reg) (pto_val__ as u8) as u32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            2 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:({0:r})",
                            in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                as u64) as *mut i64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                    as u64) as *mut i64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = ((1i32 as u64) & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                    as u64) as *mut i64,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            4 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:({0:r})",
                            in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                as u64) as *mut i64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                    as u64) as *mut i64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = ((1i32 as u64) & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                    as u64) as *mut i64,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            8 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:({0:r})",
                            in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                as u64) as *mut i64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                    as u64) as *mut i64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = 1i32 as u64;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_locks.counter)
                                    as u64) as *mut i64,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            _ => {
                unsafe { __bad_size_call_parameter() };
            }
        }
    } else {
        let mut __v2: *mut __SlateRecord_types_h_195;
        __verify_pcpu_ptr__8!();
        let mut __v3: *mut __SlateRecord_types_h_195;
        let mut __v4: u64;
        let mut pfo_val__: u64 = 0;
        unsafe {
            core::arch::asm!(
                "movq %gs:{1}(%rip), {0:r}",
                lateout(reg) pfo_val__,
                sym this_cpu_off,
                options(pure, readonly, nostack, att_syntax),
            );
        }
        __v4 = (pfo_val__ as u64) as u64;
        let mut tcp_ptr__: u64 = __v4;
        tcp_ptr__ = tcp_ptr__
            .wrapping_add(unsafe { core::ptr::addr_of_mut!((*scp).srcu_locks) as u64 });
        __v3 = tcp_ptr__ as *mut __SlateRecord_types_h_195;
        __v2 = __v3;
        atomic_long_inc(__v2);
    } // Y, and implicit RCU reader.
    // Y, and implicit RCU reader.
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    } // Avoid leaking the critical section.
    __acquire_shared!();
    scp
}

fn __srcu_read_unlock_fast(ssp: *mut srcu_struct, scp: *mut srcu_ctr) {
    __release_shared!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    } // Avoid leaking the critical section.
    if IS_ENABLED!() == 0 {
        __verify_pcpu_ptr__9!();
        match (const { core::mem::size_of::<i64>() }) as u64 {
            1 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:({0:r})",
                            in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                as u64) as *mut i64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                    as u64) as *mut i64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = ((1i32 as u64) & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                    as u64) as *mut i64,
                                in(reg) (pto_val__ as u8) as u32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            2 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:({0:r})",
                            in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                as u64) as *mut i64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                    as u64) as *mut i64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = ((1i32 as u64) & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                    as u64) as *mut i64,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            4 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:({0:r})",
                            in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                as u64) as *mut i64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                    as u64) as *mut i64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = ((1i32 as u64) & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                    as u64) as *mut i64,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            8 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:({0:r})",
                            in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                as u64) as *mut i64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                    as u64) as *mut i64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = 1i32 as u64;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:({0:r})",
                                in(reg) (core::ptr::addr_of_mut!((*scp).srcu_unlocks.counter)
                                    as u64) as *mut i64,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            _ => {
                unsafe { __bad_size_call_parameter() };
            }
        }
    } else {
        let mut __v1: *mut __SlateRecord_types_h_195;
        __verify_pcpu_ptr__8!();
        let mut __v2: *mut __SlateRecord_types_h_195;
        let mut __v3: u64;
        let mut pfo_val__: u64 = 0;
        unsafe {
            core::arch::asm!(
                "movq %gs:{1}(%rip), {0:r}",
                lateout(reg) pfo_val__,
                sym this_cpu_off,
                options(pure, readonly, nostack, att_syntax),
            );
        }
        __v3 = (pfo_val__ as u64) as u64;
        let mut tcp_ptr__: u64 = __v3;
        tcp_ptr__ = tcp_ptr__
            .wrapping_add(
                unsafe { core::ptr::addr_of_mut!((*scp).srcu_unlocks) as u64 },
            );
        __v2 = tcp_ptr__ as *mut __SlateRecord_types_h_195;
        __v1 = __v2;
        atomic_long_inc(__v1);
    } // Z, and implicit RCU reader.
    // Z, and implicit RCU reader.
}

fn srcu_check_read_flavor(ssp: *mut srcu_struct, read_flavor: i32) {
    if IS_ENABLED!() != 0 {
        unsafe { __srcu_check_read_flavor(ssp, read_flavor) };
    }
}

// srcu_read_lock().
// srcu_read_lock_nmisafe().
// srcu_read_lock_fast_updown().
fn srcu_read_lock_fast_notrace(ssp: *mut srcu_struct) -> *mut srcu_ctr {
    let mut retval: *mut srcu_ctr = core::ptr::null_mut();
    srcu_check_read_flavor(ssp, SRCU_READ_FLAVOR_FAST);
    retval = __srcu_read_lock_fast(ssp);
    retval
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

fn srcu_read_unlock_fast_notrace(ssp: *mut srcu_struct, scp: *mut srcu_ctr) {
    srcu_check_read_flavor(ssp, SRCU_READ_FLAVOR_FAST);
    __srcu_read_unlock_fast(ssp, scp);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_srcu_h_645 {
    lock: *mut srcu_struct,
    scp: *mut srcu_ctr,
}

impl __SlateRecord_srcu_h_645 {
    const ZERO: Self = Self {
        lock: core::ptr::null_mut(),
        scp: core::ptr::null_mut(),
    };
}

#[inline(always)]
fn class_srcu_fast_notrace_destructor(_T: *mut __SlateRecord_srcu_h_645) {
    unsafe { srcu_read_unlock_fast_notrace((*_T).lock, (*_T).scp) };
}

#[inline(always)]
fn class_srcu_fast_notrace_constructor(l: *mut srcu_struct) -> __SlateRecord_srcu_h_645 {
    let mut _t: __SlateRecord_srcu_h_645 = __SlateRecord_srcu_h_645 {
        lock: l,
        ..__SlateRecord_srcu_h_645::ZERO
    };
    let _T: *mut __SlateRecord_srcu_h_645 = core::ptr::addr_of_mut!(_t);
    unsafe {
        (*_T).scp = srcu_read_lock_fast_notrace((*_T).lock);
    }
    return _t;
}

#[inline(always)]
fn __class_srcu_fast_notrace_cleanup_ctx(_T: *mut *mut __SlateRecord_srcu_h_645) {}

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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_701 {
    v: u64,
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
    __slate_bits_0: __slate_bits::__SlateBits467U0,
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

// Opaque type representing current mm_struct flag state. Must be accessed via
// mm_flags_xxx() helper functions.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_1169 {
    __mm_flags: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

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
fn check_object_size(ptr: *const (), n: u64, to_user: bool) {}

fn copy_overflow(size: i32, count: u64) {
    if IS_ENABLED__2!() != 0 {
        unsafe { __copy_overflow(size, count) };
    }
}

#[inline(always)]
fn check_copy_size(addr: *const (), bytes: u64, is_source: bool) -> bool {
    let sz: i32 = unsafe {
        __slate_intrinsic_2913c0303de876b3(
            addr,
            const { false },
            const { false },
            const { false },
        ) as i32
    };
    if unlikely__2!(sz >= 0 && (sz as u64) < bytes) != 0 {
        if !unsafe { __slate_intrinsic_f217c4720f04f6db(bytes) } {
            copy_overflow(sz, bytes);
        } else {
            if is_source {
                unsafe { __bad_copy_from() };
            } else {
                unsafe { __bad_copy_to() };
            }
        }
        return false;
    }
    let mut __v0: i64;
    let __ret_warn_on: i32 = (bytes > (INT_MAX as u64)) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "180: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 180b - ., 3; .popsection\n# {0}",
                const 180i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_check_copy_size_1,
                sym __slate_asm_string_check_copy_size_2,
                const 57i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "181: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 181b - ., 4; .popsection\n# {0}",
                const 181i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return false;
    }
    check_object_size(addr, bytes, is_source);
    true
}

#[repr(C)]
#[derive(Clone, Copy)]
struct iovec {
    iov_base: *mut (),
    iov_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kvec {
    iov_base: *mut (),
    iov_len: u64,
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
struct posix_acl {}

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
struct hlist_bl_node {
    next: *mut hlist_bl_node,
    pprev: *mut *mut hlist_bl_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_cmd {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uuid_h_19 {
    b: [u8; 16],
}

// The length of a UUID string ("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
// not including trailing NUL.
#[repr(C)]
#[derive(Clone, Copy)]
struct exception_table_entry {
    insn: i32,
    fixup: i32,
    data: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ns_common {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

fn read_pkru() -> u32 {
    if __static_cpu_has__const2(16i32.wrapping_mul(32i32).wrapping_add(4) as u16) {
        return rdpkru();
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

fn write_pkru(pkru: u32) {
    if !__static_cpu_has__const2(16i32.wrapping_mul(32i32).wrapping_add(4) as u16) {
        return;
    }
    // WRPKRU is relatively expensive compared to RDPKRU.
    // Avoid WRPKRU when it would not change the value.
    if pkru != rdpkru() {
        wrpkru(pkru);
    }
}

fn fpregs_lock() {
    if IS_ENABLED!() == 0 {
        local_bh_disable();
    } else {
        preempt_count_inc!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
    }
}

fn fpregs_unlock() {
    if IS_ENABLED!() == 0 {
        local_bh_enable();
    } else {
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if unlikely__2!(preempt_count_dec_and_test!()) != 0 {
            unsafe {
                core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
            }
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_287: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.xstate.cpu_has_xfeatures")]
extern "C" fn cpu_has_xfeatures(
    xfeatures_needed: u64,
    feature_name: *mut *const u8,
) -> i32 {
    let xfeatures_missing: u64 = xfeatures_needed
        & !unsafe { fpu_kernel_cfg.max_features };
    if unlikely__3!(feature_name) != 0 {
        let mut xfeature_idx: i64 = 0;
        let mut max_idx: i64 = 0;
        let mut xfeatures_print: u64 = 0;
        // So we use FLS here to be able to print the most advanced
        // feature that was requested but is missing. So if a driver
        // asks about "XFEATURE_MASK_SSE | XFEATURE_MASK_YMM" we'll print the
        // missing AVX feature - this is the most informative message
        // to users:
        if xfeatures_missing != 0 {
            xfeatures_print = xfeatures_missing;
        } else {
            xfeatures_print = xfeatures_needed;
        }
        xfeature_idx = fls64(xfeatures_print).wrapping_sub(1) as i64;
        max_idx = ARRAY_SIZE__8!().wrapping_sub(1) as i64;
        let mut __v0: i64;
        let __UNIQUE_ID_x__572: i64 = xfeature_idx;
        let __UNIQUE_ID_y__573: i64 = max_idx;
        if __types_ok__3!(__UNIQUE_ID_x__572, __UNIQUE_ID_y__573) == 0 {
            unsafe { __compiletime_assert_574() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__572 < __UNIQUE_ID_y__573 {
            __UNIQUE_ID_x__572
        } else {
            __UNIQUE_ID_y__573
        };
        xfeature_idx = __v0;
        unsafe {
            *feature_name = xfeature_names.0[xfeature_idx as usize];
        }
    }
    if xfeatures_missing != 0 {
        return 0;
    }
    1
}

fn cr4_set_bits_irqsoff(mask: u64) {
    unsafe { cr4_update_irqsoff(mask, 0u64) };
}

fn cr4_clear_bits_irqsoff(mask: u64) {
    unsafe { cr4_update_irqsoff(0u64, mask) };
}

fn cr4_set_bits(mask: u64) {
    let mut flags: u64 = 0;
    local_irq_save!(flags);
    cr4_set_bits_irqsoff(mask);
    local_irq_restore!(flags);
}

fn cr4_clear_bits(mask: u64) {
    let mut flags: u64 = 0;
    local_irq_save!(flags);
    cr4_clear_bits_irqsoff(mask);
    local_irq_restore!(flags);
}

// 6 because 6 should be plenty and struct tlb_state will fit in two cache
// lines.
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
#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_sysfs_h_107 {
    is_visible: Option<unsafe extern "C" fn(*mut kobject, *mut attribute, i32) -> u16>,
    is_visible_const: Option<unsafe extern "C" fn(*mut kobject, *const attribute, i32) -> u16>,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_sysfs_h_118 {
    attrs: *mut *mut attribute,
    attrs_const: *const *const attribute,
}

#[inline(always)]
fn copy_from_user(to: *mut (), from: *const (), n: u64) -> u64 {
    if !check_copy_size(to as *const (), n, false) {
        return n;
    }
    unsafe { _copy_from_user(to, from, n) }
}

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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct module_param_attrs {}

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
struct kernel_symbol {}

#[repr(C)]
#[derive(Clone, Copy)]
struct module_sect_attrs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct module_notes_attrs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct trace_event_call {}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_vmalloc_h_53 {
    next: *mut vm_struct,
    llnode: llist_node,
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
    __slate_bits_0: __slate_bits::__SlateBits346U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_xstate_c_150 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_xstate_c_864 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_xstate_c_1735_2 {}

const XFEATURE_FP: u32 = 0;

const XFEATURE_SSE: u32 = 1;

const XFEATURE_YMM: u32 = 2;

const XFEATURE_BNDREGS: u32 = 3;

const XFEATURE_BNDCSR: u32 = 4;

const XFEATURE_OPMASK: u32 = 5;

const XFEATURE_ZMM_Hi256: u32 = 6;

const XFEATURE_Hi16_ZMM: u32 = 7;

const XFEATURE_PT_UNIMPLEMENTED_SO_FAR: u32 = 8;

const XFEATURE_PKRU: u32 = 9;

const XFEATURE_PASID: u32 = 10;

const XFEATURE_CET_USER: u32 = 11;

const XFEATURE_CET_KERNEL: u32 = 12;

const XFEATURE_LBR: u32 = 15;

const XFEATURE_XTILE_CFG: u32 = 17;

const XFEATURE_XTILE_DATA: u32 = 18;

const XFEATURE_APX: u32 = 19;

const XFEATURE_MAX: u32 = 20;

const HRTIMER_MODE_ABS: u32 = 0;

const XSTATE_COPY_FP: u32 = 0;

const XSTATE_COPY_FX: u32 = 1;

const XSTATE_COPY_XSAVE: u32 = 2;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits343U0 {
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
    pub struct __SlateBits67U0 {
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
    pub struct __SlateBits67U1 {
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
    pub struct __SlateBits346U0 {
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
    pub struct __SlateBits67U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits129U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits137U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits467U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits620U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits677U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits627U0 {
        #[bits(1)]
        pub state_initialized: u32,
        #[bits(1)]
        pub state_in_sysfs: u32,
        #[bits(1)]
        pub state_add_uevent_sent: u32,
        #[bits(1)]
        pub state_remove_uevent_sent: u32,
        #[bits(1)]
        pub uevent_suppress: u32,
        #[bits(3, access = na)]
        pub __slate_pad_5: u8,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits136U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u32, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits186U0 {
        #[bits(24)]
        pub intel_native_model_id: u32,
        #[bits(8)]
        pub intel_type: u32,
    }
    #[bitfields::bitfield(u32, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits187U0 {
        #[bits(16)]
        pub amd_num_processors: u32,
        #[bits(8)]
        pub amd_power_eff_ranking: u32,
        #[bits(4)]
        pub amd_native_model_id: u32,
        #[bits(4)]
        pub amd_type: u32,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits104U0 {
        pub bytes: [u8; 16],
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits105U0 {
        pub bytes: [u8; 16],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits102U0 {
        #[bits(1)]
        pub initialized: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits280U0 {
        #[bits(1)]
        pub faultable: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits177U0 {
        #[bits(1)]
        pub is_valloc: u32,
        #[bits(1)]
        pub is_guest: u32,
        #[bits(1)]
        pub is_confidential: u32,
        #[bits(1)]
        pub in_use: u32,
        #[bits(4, access = na)]
        pub __slate_pad_4: u8,
    }
    #[bitfields::bitfield(u64, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits98U0 {
        #[bits(16)]
        pub cs: u64,
        #[bits(2)]
        pub sl: u64,
        #[bits(1)]
        pub wfe: u64,
        #[bits(45, access = na)]
        pub __slate_pad_3: u64,
    }
    #[bitfields::bitfield(u64, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits99U0 {
        #[bits(16)]
        pub ss: u64,
        #[bits(1)]
        pub sti: u64,
        #[bits(1)]
        pub swevent: u64,
        #[bits(1)]
        pub nmi: u64,
        #[bits(13, access = na)]
        pub __slate_pad_4: u16,
        #[bits(8)]
        pub vector: u64,
        #[bits(8, access = na)]
        pub __slate_pad_6: u8,
        #[bits(4)]
        pub r#type: u64,
        #[bits(4, access = na)]
        pub __slate_pad_8: u8,
        #[bits(1)]
        pub enclave: u64,
        #[bits(1)]
        pub l: u64,
        #[bits(1)]
        pub nested: u64,
        #[bits(1, access = na)]
        pub __slate_pad_12: u8,
        #[bits(4)]
        pub insnlen: u64,
    }
}

impl __slate_bits::__SlateBits129U0 {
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

impl __slate_bits::__SlateBits136U0 {
    const fn __get_sp_reg(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 4) as u32
    }
    const fn __set_sp_reg(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 4, value as u128)
    }
    const fn __get_bp_reg(&self) -> u32 {
        bitint::load_bits(&self.bytes, 4, 4) as u32
    }
    const fn __set_bp_reg(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 4, 4, value as u128)
    }
    const fn __get_type(&self) -> u32 {
        bitint::load_bits(&self.bytes, 8, 3) as u32
    }
    const fn __set_type(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 8, 3, value as u128)
    }
    const fn __get_signal(&self) -> u32 {
        bitint::load_bits(&self.bytes, 11, 1) as u32
    }
    const fn __set_signal(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 11, 1, value as u128)
    }
}

impl __slate_bits::__SlateBits104U0 {
    const fn __get_max_std_leaf(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 32) as u32
    }
    const fn __set_max_std_leaf(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 32, value as u128)
    }
    const fn __get_cpu_vendorid_0(&self) -> u32 {
        bitint::load_bits(&self.bytes, 32, 32) as u32
    }
    const fn __set_cpu_vendorid_0(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 32, 32, value as u128)
    }
    const fn __get_cpu_vendorid_2(&self) -> u32 {
        bitint::load_bits(&self.bytes, 64, 32) as u32
    }
    const fn __set_cpu_vendorid_2(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 64, 32, value as u128)
    }
    const fn __get_cpu_vendorid_1(&self) -> u32 {
        bitint::load_bits(&self.bytes, 96, 32) as u32
    }
    const fn __set_cpu_vendorid_1(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 96, 32, value as u128)
    }
}

impl __slate_bits::__SlateBits105U0 {
    const fn __get_stepping(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 4) as u32
    }
    const fn __set_stepping(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 4, value as u128)
    }
    const fn __get_base_model(&self) -> u32 {
        bitint::load_bits(&self.bytes, 4, 4) as u32
    }
    const fn __set_base_model(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 4, 4, value as u128)
    }
    const fn __get_base_family_id(&self) -> u32 {
        bitint::load_bits(&self.bytes, 8, 4) as u32
    }
    const fn __set_base_family_id(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 8, 4, value as u128)
    }
    const fn __get_cpu_type(&self) -> u32 {
        bitint::load_bits(&self.bytes, 12, 2) as u32
    }
    const fn __set_cpu_type(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 12, 2, value as u128)
    }
    const fn __get_ext_model(&self) -> u32 {
        bitint::load_bits(&self.bytes, 16, 4) as u32
    }
    const fn __set_ext_model(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 16, 4, value as u128)
    }
    const fn __get_ext_family(&self) -> u32 {
        bitint::load_bits(&self.bytes, 20, 8) as u32
    }
    const fn __set_ext_family(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 20, 8, value as u128)
    }
    const fn __get_brand_id(&self) -> u32 {
        bitint::load_bits(&self.bytes, 32, 8) as u32
    }
    const fn __set_brand_id(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 32, 8, value as u128)
    }
    const fn __get_clflush_size(&self) -> u32 {
        bitint::load_bits(&self.bytes, 40, 8) as u32
    }
    const fn __set_clflush_size(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 40, 8, value as u128)
    }
    const fn __get_n_logical_cpu(&self) -> u32 {
        bitint::load_bits(&self.bytes, 48, 8) as u32
    }
    const fn __set_n_logical_cpu(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 48, 8, value as u128)
    }
    const fn __get_local_apic_id(&self) -> u32 {
        bitint::load_bits(&self.bytes, 56, 8) as u32
    }
    const fn __set_local_apic_id(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 56, 8, value as u128)
    }
    const fn __get_sse3(&self) -> u32 {
        bitint::load_bits(&self.bytes, 64, 1) as u32
    }
    const fn __set_sse3(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 64, 1, value as u128)
    }
    const fn __get_pclmulqdq(&self) -> u32 {
        bitint::load_bits(&self.bytes, 65, 1) as u32
    }
    const fn __set_pclmulqdq(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 65, 1, value as u128)
    }
    const fn __get_dtes64(&self) -> u32 {
        bitint::load_bits(&self.bytes, 66, 1) as u32
    }
    const fn __set_dtes64(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 66, 1, value as u128)
    }
    const fn __get_monitor(&self) -> u32 {
        bitint::load_bits(&self.bytes, 67, 1) as u32
    }
    const fn __set_monitor(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 67, 1, value as u128)
    }
    const fn __get_dscpl(&self) -> u32 {
        bitint::load_bits(&self.bytes, 68, 1) as u32
    }
    const fn __set_dscpl(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 68, 1, value as u128)
    }
    const fn __get_vmx(&self) -> u32 {
        bitint::load_bits(&self.bytes, 69, 1) as u32
    }
    const fn __set_vmx(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 69, 1, value as u128)
    }
    const fn __get_smx(&self) -> u32 {
        bitint::load_bits(&self.bytes, 70, 1) as u32
    }
    const fn __set_smx(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 70, 1, value as u128)
    }
    const fn __get_est(&self) -> u32 {
        bitint::load_bits(&self.bytes, 71, 1) as u32
    }
    const fn __set_est(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 71, 1, value as u128)
    }
    const fn __get_tm2(&self) -> u32 {
        bitint::load_bits(&self.bytes, 72, 1) as u32
    }
    const fn __set_tm2(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 72, 1, value as u128)
    }
    const fn __get_ssse3(&self) -> u32 {
        bitint::load_bits(&self.bytes, 73, 1) as u32
    }
    const fn __set_ssse3(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 73, 1, value as u128)
    }
    const fn __get_cntxt_id(&self) -> u32 {
        bitint::load_bits(&self.bytes, 74, 1) as u32
    }
    const fn __set_cntxt_id(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 74, 1, value as u128)
    }
    const fn __get_sdbg(&self) -> u32 {
        bitint::load_bits(&self.bytes, 75, 1) as u32
    }
    const fn __set_sdbg(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 75, 1, value as u128)
    }
    const fn __get_fma(&self) -> u32 {
        bitint::load_bits(&self.bytes, 76, 1) as u32
    }
    const fn __set_fma(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 76, 1, value as u128)
    }
    const fn __get_cx16(&self) -> u32 {
        bitint::load_bits(&self.bytes, 77, 1) as u32
    }
    const fn __set_cx16(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 77, 1, value as u128)
    }
    const fn __get_xtpr_update(&self) -> u32 {
        bitint::load_bits(&self.bytes, 78, 1) as u32
    }
    const fn __set_xtpr_update(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 78, 1, value as u128)
    }
    const fn __get_pdcm(&self) -> u32 {
        bitint::load_bits(&self.bytes, 79, 1) as u32
    }
    const fn __set_pdcm(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 79, 1, value as u128)
    }
    const fn __get_pcid(&self) -> u32 {
        bitint::load_bits(&self.bytes, 81, 1) as u32
    }
    const fn __set_pcid(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 81, 1, value as u128)
    }
    const fn __get_dca(&self) -> u32 {
        bitint::load_bits(&self.bytes, 82, 1) as u32
    }
    const fn __set_dca(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 82, 1, value as u128)
    }
    const fn __get_sse4_1(&self) -> u32 {
        bitint::load_bits(&self.bytes, 83, 1) as u32
    }
    const fn __set_sse4_1(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 83, 1, value as u128)
    }
    const fn __get_sse4_2(&self) -> u32 {
        bitint::load_bits(&self.bytes, 84, 1) as u32
    }
    const fn __set_sse4_2(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 84, 1, value as u128)
    }
    const fn __get_x2apic(&self) -> u32 {
        bitint::load_bits(&self.bytes, 85, 1) as u32
    }
    const fn __set_x2apic(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 85, 1, value as u128)
    }
    const fn __get_movbe(&self) -> u32 {
        bitint::load_bits(&self.bytes, 86, 1) as u32
    }
    const fn __set_movbe(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 86, 1, value as u128)
    }
    const fn __get_popcnt(&self) -> u32 {
        bitint::load_bits(&self.bytes, 87, 1) as u32
    }
    const fn __set_popcnt(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 87, 1, value as u128)
    }
    const fn __get_tsc_deadline_timer(&self) -> u32 {
        bitint::load_bits(&self.bytes, 88, 1) as u32
    }
    const fn __set_tsc_deadline_timer(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 88, 1, value as u128)
    }
    const fn __get_aes(&self) -> u32 {
        bitint::load_bits(&self.bytes, 89, 1) as u32
    }
    const fn __set_aes(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 89, 1, value as u128)
    }
    const fn __get_xsave(&self) -> u32 {
        bitint::load_bits(&self.bytes, 90, 1) as u32
    }
    const fn __set_xsave(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 90, 1, value as u128)
    }
    const fn __get_osxsave(&self) -> u32 {
        bitint::load_bits(&self.bytes, 91, 1) as u32
    }
    const fn __set_osxsave(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 91, 1, value as u128)
    }
    const fn __get_avx(&self) -> u32 {
        bitint::load_bits(&self.bytes, 92, 1) as u32
    }
    const fn __set_avx(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 92, 1, value as u128)
    }
    const fn __get_f16c(&self) -> u32 {
        bitint::load_bits(&self.bytes, 93, 1) as u32
    }
    const fn __set_f16c(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 93, 1, value as u128)
    }
    const fn __get_rdrand(&self) -> u32 {
        bitint::load_bits(&self.bytes, 94, 1) as u32
    }
    const fn __set_rdrand(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 94, 1, value as u128)
    }
    const fn __get_guest_status(&self) -> u32 {
        bitint::load_bits(&self.bytes, 95, 1) as u32
    }
    const fn __set_guest_status(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 95, 1, value as u128)
    }
    const fn __get_fpu(&self) -> u32 {
        bitint::load_bits(&self.bytes, 96, 1) as u32
    }
    const fn __set_fpu(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 96, 1, value as u128)
    }
    const fn __get_vme(&self) -> u32 {
        bitint::load_bits(&self.bytes, 97, 1) as u32
    }
    const fn __set_vme(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 97, 1, value as u128)
    }
    const fn __get_de(&self) -> u32 {
        bitint::load_bits(&self.bytes, 98, 1) as u32
    }
    const fn __set_de(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 98, 1, value as u128)
    }
    const fn __get_pse(&self) -> u32 {
        bitint::load_bits(&self.bytes, 99, 1) as u32
    }
    const fn __set_pse(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 99, 1, value as u128)
    }
    const fn __get_tsc(&self) -> u32 {
        bitint::load_bits(&self.bytes, 100, 1) as u32
    }
    const fn __set_tsc(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 100, 1, value as u128)
    }
    const fn __get_msr(&self) -> u32 {
        bitint::load_bits(&self.bytes, 101, 1) as u32
    }
    const fn __set_msr(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 101, 1, value as u128)
    }
    const fn __get_pae(&self) -> u32 {
        bitint::load_bits(&self.bytes, 102, 1) as u32
    }
    const fn __set_pae(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 102, 1, value as u128)
    }
    const fn __get_mce(&self) -> u32 {
        bitint::load_bits(&self.bytes, 103, 1) as u32
    }
    const fn __set_mce(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 103, 1, value as u128)
    }
    const fn __get_cx8(&self) -> u32 {
        bitint::load_bits(&self.bytes, 104, 1) as u32
    }
    const fn __set_cx8(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 104, 1, value as u128)
    }
    const fn __get_apic(&self) -> u32 {
        bitint::load_bits(&self.bytes, 105, 1) as u32
    }
    const fn __set_apic(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 105, 1, value as u128)
    }
    const fn __get_sep(&self) -> u32 {
        bitint::load_bits(&self.bytes, 107, 1) as u32
    }
    const fn __set_sep(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 107, 1, value as u128)
    }
    const fn __get_mtrr(&self) -> u32 {
        bitint::load_bits(&self.bytes, 108, 1) as u32
    }
    const fn __set_mtrr(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 108, 1, value as u128)
    }
    const fn __get_pge(&self) -> u32 {
        bitint::load_bits(&self.bytes, 109, 1) as u32
    }
    const fn __set_pge(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 109, 1, value as u128)
    }
    const fn __get_mca(&self) -> u32 {
        bitint::load_bits(&self.bytes, 110, 1) as u32
    }
    const fn __set_mca(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 110, 1, value as u128)
    }
    const fn __get_cmov(&self) -> u32 {
        bitint::load_bits(&self.bytes, 111, 1) as u32
    }
    const fn __set_cmov(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 111, 1, value as u128)
    }
    const fn __get_pat(&self) -> u32 {
        bitint::load_bits(&self.bytes, 112, 1) as u32
    }
    const fn __set_pat(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 112, 1, value as u128)
    }
    const fn __get_pse36(&self) -> u32 {
        bitint::load_bits(&self.bytes, 113, 1) as u32
    }
    const fn __set_pse36(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 113, 1, value as u128)
    }
    const fn __get_psn(&self) -> u32 {
        bitint::load_bits(&self.bytes, 114, 1) as u32
    }
    const fn __set_psn(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 114, 1, value as u128)
    }
    const fn __get_clflush(&self) -> u32 {
        bitint::load_bits(&self.bytes, 115, 1) as u32
    }
    const fn __set_clflush(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 115, 1, value as u128)
    }
    const fn __get_ds(&self) -> u32 {
        bitint::load_bits(&self.bytes, 117, 1) as u32
    }
    const fn __set_ds(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 117, 1, value as u128)
    }
    const fn __get_acpi(&self) -> u32 {
        bitint::load_bits(&self.bytes, 118, 1) as u32
    }
    const fn __set_acpi(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 118, 1, value as u128)
    }
    const fn __get_mmx(&self) -> u32 {
        bitint::load_bits(&self.bytes, 119, 1) as u32
    }
    const fn __set_mmx(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 119, 1, value as u128)
    }
    const fn __get_fxsr(&self) -> u32 {
        bitint::load_bits(&self.bytes, 120, 1) as u32
    }
    const fn __set_fxsr(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 120, 1, value as u128)
    }
    const fn __get_sse(&self) -> u32 {
        bitint::load_bits(&self.bytes, 121, 1) as u32
    }
    const fn __set_sse(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 121, 1, value as u128)
    }
    const fn __get_sse2(&self) -> u32 {
        bitint::load_bits(&self.bytes, 122, 1) as u32
    }
    const fn __set_sse2(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 122, 1, value as u128)
    }
    const fn __get_selfsnoop(&self) -> u32 {
        bitint::load_bits(&self.bytes, 123, 1) as u32
    }
    const fn __set_selfsnoop(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 123, 1, value as u128)
    }
    const fn __get_htt(&self) -> u32 {
        bitint::load_bits(&self.bytes, 124, 1) as u32
    }
    const fn __set_htt(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 124, 1, value as u128)
    }
    const fn __get_tm(&self) -> u32 {
        bitint::load_bits(&self.bytes, 125, 1) as u32
    }
    const fn __set_tm(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 125, 1, value as u128)
    }
    const fn __get_ia64(&self) -> u32 {
        bitint::load_bits(&self.bytes, 126, 1) as u32
    }
    const fn __set_ia64(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 126, 1, value as u128)
    }
    const fn __get_pbe(&self) -> u32 {
        bitint::load_bits(&self.bytes, 127, 1) as u32
    }
    const fn __set_pbe(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 127, 1, value as u128)
    }
}

// group exit in progress
fn task_rlimit(task: *const task_struct, limit: u32) -> u64 {
    let mut __v0: u64;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_361() };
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
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut mnt_idmap>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_386() };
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

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_cpu_has_xfeatures: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section\t\".initcall3.init\", \"a\"\t\t\n__initcall__kmod_xstate__623_1557_xfd_update_static_branch3:\t\t\t\n.long\t{1} - .\t\n.previous\t\t\t\t\t\n",
    sym cpu_has_xfeatures,
    sym xfd_update_static_branch,
    options(att_syntax),
);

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
    __slate_bits_0: __slate_bits::__SlateBits620U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_elem_dir {
    subdirs: u64,
    children: rb_root,
    root: *mut kernfs_root,
    rev: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_elem_symlink {
    target_kn: *mut kernfs_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_elem_attr {
    ops: *const kernfs_ops,
    open: *mut kernfs_open_node,
    size: i64,
    notify_next: *mut kernfs_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_node {
    count: __SlateRecord_types_h_188,
    active: __SlateRecord_types_h_188,
    __parent: *mut kernfs_node,
    name: *const u8,
    rb: rb_node,
    ns: *const ns_common,
    hash: u32,
    flags: u16,
    mode: u16,
    __slate_anon_9: __SlateRecord_kernfs_h_221,
    id: u64,
    r#priv: *mut (),
    iattr: *mut kernfs_iattrs,
    rcu: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_file {
    kn: *mut kernfs_node,
    file: *mut file,
    seq_file: *mut seq_file,
    r#priv: *mut (),
    mutex: mutex,
    prealloc_mutex: mutex,
    event: i32,
    list: list_head,
    prealloc_buf: *mut u8,
    atomic_write_len: u64,
    __slate_bits_0: __slate_bits::__SlateBits677U0,
    vm_ops: *const vm_operations_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_ops {
    open: Option<unsafe extern "C" fn(*mut kernfs_open_file) -> i32>,
    release: Option<unsafe extern "C" fn(*mut kernfs_open_file)>,
    seq_show: Option<unsafe extern "C" fn(*mut seq_file, *mut ()) -> i32>,
    seq_start: Option<unsafe extern "C" fn(*mut seq_file, *mut i64) -> *mut ()>,
    seq_next: Option<unsafe extern "C" fn(*mut seq_file, *mut (), *mut i64) -> *mut ()>,
    seq_stop: Option<unsafe extern "C" fn(*mut seq_file, *mut ())>,
    read: Option<unsafe extern "C" fn(*mut kernfs_open_file, *mut u8, u64, i64) -> i64>,
    atomic_write_len: u64,
    prealloc: bool,
    write: Option<unsafe extern "C" fn(*mut kernfs_open_file, *mut u8, u64, i64) -> i64>,
    poll: Option<unsafe extern "C" fn(*mut kernfs_open_file, *mut poll_table_struct) -> u32>,
    mmap: Option<unsafe extern "C" fn(*mut kernfs_open_file, *mut vm_area_struct) -> i32>,
    llseek: Option<unsafe extern "C" fn(*mut kernfs_open_file, i64, i32) -> i64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kobj_ns_type_operations {
    r#type: u32,
    current_may_mount: Option<unsafe extern "C" fn() -> bool>,
    grab_current_ns: Option<unsafe extern "C" fn() -> *mut ns_common>,
    netlink_ns: Option<unsafe extern "C" fn(*mut sock) -> *const ns_common>,
    initial_ns: Option<unsafe extern "C" fn() -> *const ns_common>,
    drop_ns: Option<unsafe extern "C" fn(*mut ns_common)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct attribute {
    name: *const u8,
    mode: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct attribute_group {
    name: *const u8,
    __slate_anon_1: __SlateRecord_sysfs_h_107,
    is_bin_visible: Option<unsafe extern "C" fn(*mut kobject, *const bin_attribute, i32) -> u16>,
    bin_size: Option<unsafe extern "C" fn(*mut kobject, *const bin_attribute, i32) -> u64>,
    __slate_anon_4: __SlateRecord_sysfs_h_118,
    bin_attrs: *const *const bin_attribute,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct bin_attribute {
    attr: attribute,
    size: u64,
    private: *mut (),
    f_mapping: Option<unsafe extern "C" fn() -> *mut address_space>,
    read: Option<unsafe extern "C" fn(*mut file, *mut kobject, *const bin_attribute, *mut u8, i64, u64) -> i64>,
    write: Option<unsafe extern "C" fn(*mut file, *mut kobject, *const bin_attribute, *mut u8, i64, u64) -> i64>,
    llseek: Option<unsafe extern "C" fn(*mut file, *mut kobject, *const bin_attribute, i64, i32) -> i64>,
    mmap: Option<unsafe extern "C" fn(*mut file, *mut kobject, *const bin_attribute, *mut vm_area_struct) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sysfs_ops {
    show: Option<unsafe extern "C" fn(*mut kobject, *mut attribute, *mut u8) -> i64>,
    store: Option<unsafe extern "C" fn(*mut kobject, *mut attribute, *const u8, u64) -> i64>,
}

// buffer for the variables
#[repr(C)]
#[derive(Clone, Copy)]
struct kobject {
    name: *const u8,
    entry: list_head,
    parent: *mut kobject,
    kset: *mut kset,
    ktype: *const kobj_type,
    sd: *mut kernfs_node,
    kref: kref,
    __slate_bits_0: __slate_bits::__SlateBits627U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kobj_type {
    release: Option<unsafe extern "C" fn(*mut kobject)>,
    sysfs_ops: *const sysfs_ops,
    default_groups: *mut *const attribute_group,
    child_ns_type: Option<unsafe extern "C" fn(*const kobject) -> *const kobj_ns_type_operations>,
    namespace: Option<unsafe extern "C" fn(*const kobject) -> *const ns_common>,
    get_ownership: Option<unsafe extern "C" fn(*const kobject, *mut __SlateRecord_uidgid_types_h_7, *mut __SlateRecord_uidgid_types_h_11)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kobj_uevent_env {
    argv: [*mut u8; 3],
    envp: [*mut u8; 64],
    envp_idx: i32,
    buf: [u8; 2048],
    buflen: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kset_uevent_ops {
    filter: Option<unsafe extern "C" fn(*const kobject) -> i32>,
    name: Option<unsafe extern "C" fn(*const kobject) -> *const u8>,
    uevent: Option<unsafe extern "C" fn(*const kobject, *mut kobj_uevent_env) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kset {
    list: list_head,
    list_lock: spinlock,
    kobj: kobject,
    uevent_ops: *const kset_uevent_ops,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vdso_image {
    data: *mut (),
    size: u64,
    alt: u64,
    alt_len: u64,
    extable_base: u64,
    extable_len: u64,
    extable: *const (),
    sym___kernel_sigreturn: i64,
    sym___kernel_rt_sigreturn: i64,
    sym___kernel_vsyscall: i64,
    sym_int80_landing_pad: i64,
    sym_vdso32_sigreturn_landing_pad: i64,
    sym_vdso32_rt_sigreturn_landing_pad: i64,
    sym___futex_list64_try_unlock_cs_start: i64,
    sym___futex_list64_try_unlock_cs_end: i64,
    sym___futex_list32_try_unlock_cs_start: i64,
    sym___futex_list32_try_unlock_cs_end: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct elf64_sym {
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct elf64_note {
    n_namesz: u32,
    n_descsz: u32,
    n_type: u32,
}

impl elf64_note {
    const ZERO: Self = Self {
        n_namesz: 0u32,
        n_descsz: 0u32,
        n_type: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernel_param_ops {
    flags: u32,
    set: Option<unsafe extern "C" fn(*const u8, *const kernel_param) -> i32>,
    get: Option<unsafe extern "C" fn(*mut u8, *const kernel_param) -> i32>,
    free: Option<unsafe extern "C" fn(*mut ())>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernel_param {
    name: *const u8,
    r#mod: *mut module,
    ops: *const kernel_param_ops,
    perm: u16,
    level: i8,
    flags: u8,
    __slate_anon_6: __SlateRecord_moduleparam_h_89,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kparam_string {
    maxlen: u32,
    string: *mut u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kparam_array {
    max: u32,
    elemsize: u32,
    num: *mut u32,
    ops: *const kernel_param_ops,
    elem: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct latch_tree_node {
    node: [rb_node; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct its_array {
    pages: *mut *mut (),
    num: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mod_arch_specific {
    num_orcs: u32,
    orc_unwind_ip: *mut i32,
    orc_unwind: *mut orc_entry,
    its_pages: its_array,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct module_kobject {
    kobj: kobject,
    r#mod: *mut module,
    drivers_dir: *mut kobject,
    mp: *mut module_param_attrs,
    kobj_completion: *mut completion,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct module_attribute {
    attr: attribute,
    show: Option<unsafe extern "C" fn(*const module_attribute, *mut module_kobject, *mut u8) -> i64>,
    store: Option<unsafe extern "C" fn(*const module_attribute, *mut module_kobject, *const u8, u64) -> i64>,
    setup: Option<unsafe extern "C" fn(*mut module, *const u8)>,
    test: Option<unsafe extern "C" fn(*mut module) -> i32>,
    free: Option<unsafe extern "C" fn(*mut module)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mod_tree_node {
    r#mod: *mut module,
    node: latch_tree_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct module_memory {
    base: *mut (),
    is_rox: bool,
    size: u32,
    mtn: mod_tree_node,
}

// Only touch one cacheline for common rbtree-for-core-layout case.
#[repr(C)]
#[derive(Clone, Copy)]
struct mod_kallsyms {
    symtab: *mut elf64_sym,
    num_symtab: u32,
    strtab: *mut u8,
    typetab: *mut u8,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct module {
    state: u32,
    list: list_head,
    name: [u8; 56],
    mkobj: module_kobject,
    modinfo_attrs: *mut module_attribute,
    version: *const u8,
    srcversion: *const u8,
    imported_namespaces: *const u8,
    holders_dir: *mut kobject,
    syms: *const kernel_symbol,
    crcs: *const u32,
    flagstab: *const u8,
    num_syms: u32,
    param_lock: mutex,
    kp: *mut kernel_param,
    num_kp: u32,
    using_gplonly_symbols: bool,
    async_probe_requested: bool,
    num_exentries: u32,
    extable: *mut exception_table_entry,
    init: Option<unsafe extern "C" fn() -> i32>,
    __slate_pad_21: [u8; 8],
    mem: [module_memory; 7],
    arch: mod_arch_specific,
    taints: u64,
    num_bugs: u32,
    bug_list: list_head,
    bug_table: *mut bug_entry,
    kallsyms: *mut mod_kallsyms,
    core_kallsyms: mod_kallsyms,
    sect_attrs: *mut module_sect_attrs,
    notes_attrs: *mut module_notes_attrs,
    percpu: *mut (),
    percpu_size: u32,
    noinstr_text_start: *mut (),
    noinstr_text_size: u32,
    num_tracepoints: u32,
    tracepoints_ptrs: *const i32,
    num_srcu_structs: u32,
    srcu_struct_ptrs: *mut *mut srcu_struct,
    jump_entries: *mut jump_entry,
    num_jump_entries: u32,
    num_trace_bprintk_fmt: u32,
    trace_bprintk_fmt_start: *mut *const u8,
    trace_events: *mut *mut trace_event_call,
    num_trace_events: u32,
    trace_evals: *mut *mut trace_eval_map,
    num_trace_evals: u32,
    kprobes_text_start: *mut (),
    kprobes_text_size: u32,
    kprobe_blacklist: *mut u64,
    num_kprobe_blacklist: u32,
    num_static_call_sites: i32,
    static_call_sites: *mut static_call_site,
    source_list: list_head,
    target_list: list_head,
    exit: Option<unsafe extern "C" fn()>,
    refcnt: __SlateRecord_types_h_188,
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
struct seq_file {
    buf: *mut u8,
    size: u64,
    from: u64,
    count: u64,
    pad_until: u64,
    index: i64,
    read_pos: i64,
    lock: mutex,
    op: *const seq_operations,
    poll_event: i32,
    file: *const file,
    private: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seq_operations {
    start: Option<unsafe extern "C" fn(*mut seq_file, *mut i64) -> *mut ()>,
    stop: Option<unsafe extern "C" fn(*mut seq_file, *mut ())>,
    next: Option<unsafe extern "C" fn(*mut seq_file, *mut (), *mut i64) -> *mut ()>,
    show: Option<unsafe extern "C" fn(*mut seq_file, *mut ()) -> i32>,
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
struct core_vma_metadata {
    start: u64,
    end: u64,
    flags: u64,
    dump_size: u64,
    pgoff: u64,
    file: *mut file,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct coredump_params {
    siginfo: *const kernel_siginfo,
    file: *mut file,
    limit: u64,
    mm_flags: u64,
    dumpable: u32,
    cpu: i32,
    written: i64,
    pos: i64,
    to_skip: i64,
    vma_count: i32,
    vma_data_size: u64,
    vma_meta: *mut core_vma_metadata,
    pid: *mut pid,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct membuf {
    p: *mut (),
    left: u64,
}

fn membuf_zero(s: &mut membuf, mut size: u64) -> i32 {
    if (*s).left != 0 {
        if size > (*s).left {
            size = (*s).left;
        }
        unsafe { memset((*s).p, 0i32, size) };
        (*s).p = unsafe {
            ((*s).p as *const u8).wrapping_offset(size as isize) as *mut ()
        };
        (*s).left = (*s).left.wrapping_sub(size);
    }
    (*s).left as i32
}

fn membuf_write(s: &mut membuf, v: *const (), mut size: u64) -> i32 {
    if (*s).left != 0 {
        if size > (*s).left {
            size = (*s).left;
        }
        unsafe { memcpy((*s).p, v, size) };
        (*s).p = unsafe {
            ((*s).p as *const u8).wrapping_offset(size as isize) as *mut ()
        };
        (*s).left = (*s).left.wrapping_sub(size);
    }
    (*s).left as i32
}

fn xsetbv(index: u32, value: u64) {
    let eax: u32 = value as u32;
    let edx: u32 = (value >> 32i32) as u32;
    unsafe {
        core::arch::asm!(
            "xsetbv",
            in("ax") eax,
            in("dx") edx,
            in("cx") index,
            options(nostack, att_syntax),
        );
    }
}

fn native_cpuid(eax: &mut u32, ebx: &mut u32, ecx: *mut u32, edx: *mut u32) {
    // ecx is often an input as well as an output.
    let __t0: u32;
    let __t1: u32;
    let __t2: u32;
    let __t3: u32;
    unsafe {
        core::arch::asm!(
            "xchg %rbx, {0:r}\ncpuid\nxchg %rbx, {0:r}",
            out(reg) __t1,
            inlateout("ax") *eax as u32 => __t0,
            inlateout("cx") *ecx as u32 => __t2,
            lateout("dx") __t3,
            options(nostack, att_syntax),
        );
    }
    *eax = __t0;
    *ebx = __t1;
    unsafe {
        *ecx = __t2;
        *edx = __t3;
    }
}

fn cpuid_count(
    op: u32,
    count: i32,
    eax: &mut u32,
    ebx: &mut u32,
    ecx: *mut u32,
    edx: *mut u32,
) {
    *eax = op;
    unsafe {
        *ecx = count as u32;
    }
    native_cpuid(eax, ebx, ecx, edx);
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct x86_xfeat_component {
    r#type: u32,
    size: u32,
    offset: u32,
    flags: u32,
}

// Features in this mask have space allocated in the signal frame, but may not
// have that space initialized when the feature is in its init state.
#[inline(always)]
fn fpu_state_size_dynamic() -> bool {
    static_branch_unlikely__6!(core::ptr::addr_of_mut!(__fpu_state_size_dynamic)) != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_call_mod {
    next: *mut static_call_mod,
    r#mod: *mut module,
    sites: *mut static_call_site,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct trace_eval_map {
    system: *const u8,
    eval_string: *const u8,
    eval_value: u64,
}

// When a tracepoint is used, it's name is added to the __tracepoint_check
// section. This section is only used at build time to make sure all
// defined tracepoints are used. It is discarded after the build.
// Make sure the alignment of the structure in the __tracepoints section will
// not add unwanted padding between the beginning of the section and the
// structure. Force alignment to the same alignment as the section start.
//
// When lockdep is enabled, we make sure to always test if RCU is
// "watching" regardless if the tracepoint is enabled or not. Tracepoints
// require RCU to be active, and it should always warn at the tracepoint
// site if it is not watching, as it will need to be active when the
// tracepoint is enabled.
fn __do_trace_x86_fpu_regs_activated(mut fpu: *mut fpu) {
    let mut __v0: i32;
    let mut pscr_ret__: i32 = 0;
    let __vpp_verify: *const () = core::ptr::null_mut::<i32>() as *const ();
    __vpp_verify;
    match (const { core::mem::size_of::<i32>() }) as u64 {
        1 => {
            let mut __v1: i32;
            let mut pfo_val__: u8 = 0;
            {
                let __t0: u32;
                unsafe {
                    core::arch::asm!(
                        "movb %gs:{1}(%rip), {0:l}",
                        lateout(reg) __t0,
                        sym cpu_number,
                        options(nostack, att_syntax),
                    );
                }
                pfo_val__ = __t0 as u8;
            }
            __v1 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v1;
        }
        2 => {
            let mut __v3: i32;
            let mut pfo_val__: u16 = 0;
            unsafe {
                core::arch::asm!(
                    "movw %gs:{1}(%rip), {0:x}",
                    lateout(reg) pfo_val__,
                    sym cpu_number,
                    options(nostack, att_syntax),
                );
            }
            __v3 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v3;
        }
        4 => {
            let mut __v4: i32;
            let mut pfo_val__: u32 = 0;
            unsafe {
                core::arch::asm!(
                    "movl %gs:{1}(%rip), {0:e}",
                    lateout(reg) pfo_val__,
                    sym cpu_number,
                    options(nostack, att_syntax),
                );
            }
            __v4 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v4;
        }
        8 => {
            let mut __v5: i32;
            let mut pfo_val__: u64 = 0;
            unsafe {
                core::arch::asm!(
                    "movq %gs:{1}(%rip), {0:r}",
                    lateout(reg) pfo_val__,
                    sym cpu_number,
                    options(nostack, att_syntax),
                );
            }
            __v5 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v5;
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    __v0 = pscr_ret__;
    if cpu_online(__v0 as u32) {
        let mut __UNIQUE_ID_guard_531: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_531)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_532: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_532)
            as *mut _;
        let __slate_cleanup_7 = ::slate_support::Guard(
            &mut || __class_srcu_fast_notrace_cleanup_ctx(
                __slate_cleanup_ptr_7 as *mut _,
            ),
        );
        let mut it_func_ptr: *mut tracepoint_func = core::ptr::null_mut();
        let mut __data: *mut () = core::ptr::null_mut();
        let mut __v8: *mut tracepoint_func;
        let mut __v9: *mut tracepoint_func;
        if !(__native_word__3!()
            || ((const { core::mem::size_of::<*mut tracepoint_func>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_534() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_x86_fpu_regs_activated)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_533: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_533;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut fpu) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut fpu) -> i32>>(
                    __SCT__tp_func_x86_fpu_regs_activated as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, TP_ARGS!(fpu)) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_x86_fpu_regs_activated: __SlateAlign16<[u8; 23]> = __SlateAlign16(
    *b"x86_fpu_regs_activated\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_x86_fpu_regs_activated_535: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_x86_fpu_regs_activated)
    as *mut ();

fn trace_x86_fpu_regs_activated(fpu: *mut fpu) {
    if (unsafe {
        static_branch_unlikely__7!(
            core::ptr::addr_of_mut!(__tracepoint_x86_fpu_regs_activated.key)
        )
    }) != 0 {
        __do_trace_x86_fpu_regs_activated(fpu);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_536: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn fpregs_state_valid(fpu: *mut fpu, cpu: u32) -> i32 {
    let mut __v0: *mut fpu;
    let mut pscr_ret__: *mut fpu = core::ptr::null_mut();
    __verify_pcpu_ptr__14!();
    match (const { core::mem::size_of::<*mut fpu>() }) as u64 {
        1 => {
            let mut __v1: *mut fpu;
            let mut pfo_val__: u8 = 0;
            {
                let __t0: u32;
                unsafe {
                    core::arch::asm!(
                        "movb %gs:{1}(%rip), {0:l}",
                        lateout(reg) __t0,
                        sym fpu_fpregs_owner_ctx,
                        options(nostack, att_syntax),
                    );
                }
                pfo_val__ = __t0 as u8;
            }
            __v1 = (pfo_val__ as u64) as *mut fpu;
            pscr_ret__ = __v1;
        }
        2 => {
            let mut __v3: *mut fpu;
            let mut pfo_val__: u16 = 0;
            unsafe {
                core::arch::asm!(
                    "movw %gs:{1}(%rip), {0:x}",
                    lateout(reg) pfo_val__,
                    sym fpu_fpregs_owner_ctx,
                    options(nostack, att_syntax),
                );
            }
            __v3 = (pfo_val__ as u64) as *mut fpu;
            pscr_ret__ = __v3;
        }
        4 => {
            let mut __v4: *mut fpu;
            let mut pfo_val__: u32 = 0;
            unsafe {
                core::arch::asm!(
                    "movl %gs:{1}(%rip), {0:e}",
                    lateout(reg) pfo_val__,
                    sym fpu_fpregs_owner_ctx,
                    options(nostack, att_syntax),
                );
            }
            __v4 = (pfo_val__ as u64) as *mut fpu;
            pscr_ret__ = __v4;
        }
        8 => {
            let mut __v5: *mut fpu;
            let mut pfo_val__: u64 = 0;
            unsafe {
                core::arch::asm!(
                    "movq %gs:{1}(%rip), {0:r}",
                    lateout(reg) pfo_val__,
                    sym fpu_fpregs_owner_ctx,
                    options(nostack, att_syntax),
                );
            }
            __v5 = (pfo_val__ as u64) as *mut fpu;
            pscr_ret__ = __v5;
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    __v0 = pscr_ret__;
    (fpu == __v0 && cpu == unsafe { (*fpu).last_cpu }) as i32
}

fn fpregs_activate(fpu: *mut fpu) {
    __this_cpu_preempt_check(c"write".as_ptr() as *const u8);
    __verify_pcpu_ptr__14!();
    match (const { core::mem::size_of::<*mut fpu>() }) as u64 {
        1 => {
            let pto_val__: u8 = ((fpu as u64) & 0xff) as u8;
            unsafe {
                core::arch::asm!(
                    "movb {1:l}, %gs:{0}(%rip)",
                    sym fpu_fpregs_owner_ctx,
                    in(reg) (pto_val__ as u8) as u32,
                    options(nostack, att_syntax),
                );
            }
        }
        2 => {
            let pto_val__: u16 = ((fpu as u64) & 0xffff) as u16;
            unsafe {
                core::arch::asm!(
                    "movw {1:x}, %gs:{0}(%rip)",
                    sym fpu_fpregs_owner_ctx,
                    in(reg) pto_val__,
                    options(nostack, att_syntax),
                );
            }
        }
        4 => {
            let pto_val__: u32 = ((fpu as u64) & 0xffffffff) as u32;
            unsafe {
                core::arch::asm!(
                    "movl {1:e}, %gs:{0}(%rip)",
                    sym fpu_fpregs_owner_ctx,
                    in(reg) pto_val__,
                    options(nostack, att_syntax),
                );
            }
        }
        8 => {
            let pto_val__: u64 = fpu as u64;
            unsafe {
                core::arch::asm!(
                    "movq {1:r}, %gs:{0}(%rip)",
                    sym fpu_fpregs_owner_ctx,
                    in(reg) pto_val__,
                    options(nostack, att_syntax),
                );
            }
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    trace_x86_fpu_regs_activated(fpu);
}

fn fpregs_restore_userregs() {
    let fpu: *mut fpu = unsafe { x86_task_fpu(get_current()) };
    let mut __v0: i32;
    __this_cpu_preempt_check(c"read".as_ptr() as *const u8);
    let mut __v1: i32;
    let mut pscr_ret__: i32 = 0;
    __verify_pcpu_ptr__2!();
    match (const { core::mem::size_of::<i32>() }) as u64 {
        1 => {
            let mut __v2: i32;
            let mut pfo_val__: u8 = 0;
            {
                let __t0: u32;
                unsafe {
                    core::arch::asm!(
                        "movb %gs:{1}(%rip), {0:l}",
                        lateout(reg) __t0,
                        sym cpu_number,
                        options(pure, readonly, nostack, att_syntax),
                    );
                }
                pfo_val__ = __t0 as u8;
            }
            __v2 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v2;
        }
        2 => {
            let mut __v4: i32;
            let mut pfo_val__: u16 = 0;
            unsafe {
                core::arch::asm!(
                    "movw %gs:{1}(%rip), {0:x}",
                    lateout(reg) pfo_val__,
                    sym cpu_number,
                    options(pure, readonly, nostack, att_syntax),
                );
            }
            __v4 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v4;
        }
        4 => {
            let mut __v5: i32;
            let mut pfo_val__: u32 = 0;
            unsafe {
                core::arch::asm!(
                    "movl %gs:{1}(%rip), {0:e}",
                    lateout(reg) pfo_val__,
                    sym cpu_number,
                    options(pure, readonly, nostack, att_syntax),
                );
            }
            __v5 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v5;
        }
        8 => {
            let mut __v6: i32;
            let mut pfo_val__: u64 = 0;
            unsafe {
                core::arch::asm!(
                    "movq %gs:{1}(%rip), {0:r}",
                    lateout(reg) pfo_val__,
                    sym cpu_number,
                    options(pure, readonly, nostack, att_syntax),
                );
            }
            __v6 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v6;
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    __v1 = pscr_ret__;
    __v0 = __v1;
    let cpu: i32 = __v0;
    let mut __v7: i64;
    let __ret_warn_on: i32 = ((unsafe { (*get_current()).flags })
        & ((PF_KTHREAD | PF_USER_WORKER) as u32) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "565: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 565b - ., 3; .popsection\n# {0}",
                const 565i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_fpregs_restore_userregs_8,
                sym __slate_asm_string_fpregs_restore_userregs_9,
                const 59i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "566: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 566b - ., 4; .popsection\n# {0}",
                const 566i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v7 = (__ret_warn_on != 0) as i64;
    if __v7 != 0 {
        return;
    }
    if fpregs_state_valid(fpu, cpu as u32) == 0 {
        // This restores _all_ xstate which has not been
        // established yet.
        //
        // If PKRU is enabled, then the PKRU value is already
        // correct because it was either set in switch_to() or in
        // flush_thread(). So it is excluded because it might be
        // not up to date in current->thread.fpu->xsave state.
        //
        // XFD state is handled in restore_fpregs_from_fpstate().
        unsafe {
            restore_fpregs_from_fpstate((*fpu).fpstate, XFEATURE_MASK_FPSTATE!() as u64)
        };
        fpregs_activate(fpu);
        unsafe {
            (*fpu).last_cpu = cpu as u32;
        }
    }
    clear_thread_flag!(TIF_NEED_FPU_LOAD);
}

// Returns 0 on success or the trap number when the operation raises an
// exception.
fn fxsave(fx: *mut fxregs_state) {
    if IS_ENABLED!() != 0 {
        unsafe {
            core::arch::asm!("fxsave ({0:r})", in(reg) fx, options(nostack, att_syntax));
        }
    } else {
        unsafe {
            core::arch::asm!(
                "fxsaveq ({0:r})",
                in(reg) fx,
                options(nostack, att_syntax),
            );
        }
    }
}

fn xstate_init_xcomp_bv(xsave: *mut xregs_state, mask: u64) {
    // XRSTORS requires these bits set in xcomp_bv, or it will
    // trigger #GP:
    if __static_cpu_has__const8(7i32.wrapping_mul(32i32).wrapping_add(10) as u16) {
        unsafe {
            (*xsave).header.xcomp_bv = mask | XCOMP_BV_COMPACTED_FORMAT;
        }
    }
}

fn xstate_get_group_perm(guest: bool) -> u64 {
    let fpu: *mut fpu = unsafe { x86_task_fpu((*get_current()).group_leader) };
    let mut perm: *mut fpu_state_perm = core::ptr::null_mut();
    // Pairs with WRITE_ONCE() in xstate_request_perm()
    perm = unsafe {
        if guest {
            core::ptr::addr_of_mut!((*fpu).guest_perm)
        } else {
            core::ptr::addr_of_mut!((*fpu).perm)
        }
    };
    let mut __v0: u64;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_567() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*perm).__state_perm) as *const u64,
        )
    };
    __v0
}

fn xstate_get_host_group_perm() -> u64 {
    xstate_get_group_perm(false)
}

fn xfeatures_mask_supervisor() -> u64 {
    (unsafe { fpu_kernel_cfg.max_features })
        & (XFEATURE_MASK_SUPERVISOR_SUPPORTED!() as u64)
}

fn xfeatures_mask_independent() -> u64 {
    if !__static_cpu_has__const11(18i32.wrapping_mul(32i32).wrapping_add(19) as u16) {
        return (unsafe { fpu_kernel_cfg.independent_features })
            & (!XFEATURE_MASK_LBR!() as u64);
    }
    unsafe { fpu_kernel_cfg.independent_features }
}

// After this @err contains 0 on success or the trap number when the
// operation raises an exception.
//
// The [xa] input parameter below represents the struct xregs_state pointer
// and the asm symbolic name for the argument used in the XSAVE/XRSTOR insns
// above.
// If XSAVES is enabled, it replaces XSAVEC because it supports supervisor
// states in addition to XSAVEC.
//
// Otherwise if XSAVEC is enabled, it replaces XSAVEOPT because it supports
// compacted storage format in addition to XSAVEOPT.
//
// Otherwise, if XSAVEOPT is enabled, XSAVEOPT replaces XSAVE because XSAVEOPT
// supports modified optimization which is not supported by XSAVE.
//
// Use XSAVE as a fallback.
// Use XRSTORS to restore context if it is enabled. XRSTORS supports compact
// XSAVE area format.
fn xfd_set_state(xfd: u64) {
    wrmsrq(MSR_IA32_XFD as u32, xfd);
    __this_cpu_preempt_check(c"write".as_ptr() as *const u8);
    __verify_pcpu_ptr__4!();
    match (const { core::mem::size_of::<u64>() }) as u64 {
        1 => {
            let pto_val__: u8 = ((xfd as u64) & 0xff) as u8;
            unsafe {
                core::arch::asm!(
                    "movb {1:l}, %gs:{0}(%rip)",
                    sym xfd_state,
                    in(reg) (pto_val__ as u8) as u32,
                    options(nostack, att_syntax),
                );
            }
        }
        2 => {
            let pto_val__: u16 = ((xfd as u64) & 0xffff) as u16;
            unsafe {
                core::arch::asm!(
                    "movw {1:x}, %gs:{0}(%rip)",
                    sym xfd_state,
                    in(reg) pto_val__,
                    options(nostack, att_syntax),
                );
            }
        }
        4 => {
            let pto_val__: u32 = ((xfd as u64) & 0xffffffff) as u32;
            unsafe {
                core::arch::asm!(
                    "movl {1:e}, %gs:{0}(%rip)",
                    sym xfd_state,
                    in(reg) pto_val__,
                    options(nostack, att_syntax),
                );
            }
        }
        8 => {
            let pto_val__: u64 = xfd;
            unsafe {
                core::arch::asm!(
                    "movq {1:r}, %gs:{0}(%rip)",
                    sym xfd_state,
                    in(reg) pto_val__,
                    options(nostack, att_syntax),
                );
            }
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
}

fn xfd_update_state(fpstate: *mut fpstate) {
    if fpu_state_size_dynamic() {
        let xfd: u64 = unsafe { (*fpstate).xfd };
        let mut __v0: u64;
        __this_cpu_preempt_check(c"read".as_ptr() as *const u8);
        let mut __v1: u64;
        let mut pscr_ret__: u64 = 0;
        __verify_pcpu_ptr__4!();
        match (const { core::mem::size_of::<u64>() }) as u64 {
            1 => {
                let mut __v2: u64;
                let mut pfo_val__: u8 = 0;
                {
                    let __t0: u32;
                    unsafe {
                        core::arch::asm!(
                            "movb %gs:{1}(%rip), {0:l}",
                            lateout(reg) __t0,
                            sym xfd_state,
                            options(pure, readonly, nostack, att_syntax),
                        );
                    }
                    pfo_val__ = __t0 as u8;
                }
                __v2 = pfo_val__ as u64;
                pscr_ret__ = __v2;
            }
            2 => {
                let mut __v4: u64;
                let mut pfo_val__: u16 = 0;
                unsafe {
                    core::arch::asm!(
                        "movw %gs:{1}(%rip), {0:x}",
                        lateout(reg) pfo_val__,
                        sym xfd_state,
                        options(pure, readonly, nostack, att_syntax),
                    );
                }
                __v4 = pfo_val__ as u64;
                pscr_ret__ = __v4;
            }
            4 => {
                let mut __v5: u64;
                let mut pfo_val__: u32 = 0;
                unsafe {
                    core::arch::asm!(
                        "movl %gs:{1}(%rip), {0:e}",
                        lateout(reg) pfo_val__,
                        sym xfd_state,
                        options(pure, readonly, nostack, att_syntax),
                    );
                }
                __v5 = pfo_val__ as u64;
                pscr_ret__ = __v5;
            }
            8 => {
                let mut __v6: u64;
                let mut pfo_val__: u64 = 0;
                unsafe {
                    core::arch::asm!(
                        "movq %gs:{1}(%rip), {0:r}",
                        lateout(reg) pfo_val__,
                        sym xfd_state,
                        options(pure, readonly, nostack, att_syntax),
                    );
                }
                __v6 = (pfo_val__ as u64) as u64;
                pscr_ret__ = __v6;
            }
            _ => {
                unsafe { __bad_size_call_parameter() };
            }
        }
        __v1 = pscr_ret__;
        __v0 = __v1;
        if __v0 != xfd {
            xfd_set_state(xfd);
        }
    }
}

// Although we spell it out in here, the Processor Trace
// xfeature is completely unused.  We use other mechanisms
// to save/restore PT state in Linux.
static mut xfeature_names: __SlateAlign16<[*const u8; 21]> = __SlateAlign16(
    [
        c"x87 floating point registers".as_ptr() as *const u8,
        c"SSE registers".as_ptr() as *const u8,
        c"AVX registers".as_ptr() as *const u8,
        c"MPX bounds registers".as_ptr() as *const u8,
        c"MPX CSR".as_ptr() as *const u8,
        c"AVX-512 opmask".as_ptr() as *const u8,
        c"AVX-512 Hi256".as_ptr() as *const u8,
        c"AVX-512 ZMM_Hi256".as_ptr() as *const u8,
        c"Processor Trace (unused)".as_ptr() as *const u8,
        c"Protection Keys User registers".as_ptr() as *const u8,
        c"PASID state".as_ptr() as *const u8,
        c"Control-flow User registers".as_ptr() as *const u8,
        c"Control-flow Kernel registers (KVM only)".as_ptr() as *const u8,
        c"unknown xstate feature".as_ptr() as *const u8,
        c"unknown xstate feature".as_ptr() as *const u8,
        c"unknown xstate feature".as_ptr() as *const u8,
        c"unknown xstate feature".as_ptr() as *const u8,
        c"AMX Tile config".as_ptr() as *const u8,
        c"AMX Tile data".as_ptr() as *const u8,
        c"APX registers".as_ptr() as *const u8,
        c"unknown xstate feature".as_ptr() as *const u8,
    ],
);

#[unsafe(link_section = ".init.data")]
static mut xsave_cpuid_features: __SlateAlign16<[u16; 20]> = __SlateAlign16(
    {
        let mut __t0: [u16; 20] = unsafe { core::mem::zeroed() };
        __t0[0] = 0i32.wrapping_mul(32i32).wrapping_add(0i32) as u16;
        __t0[1] = 0i32.wrapping_mul(32i32).wrapping_add(25i32) as u16;
        __t0[2] = 4i32.wrapping_mul(32i32).wrapping_add(28i32) as u16;
        __t0[3] = 9i32.wrapping_mul(32i32).wrapping_add(14i32) as u16;
        __t0[4] = 9i32.wrapping_mul(32i32).wrapping_add(14i32) as u16;
        __t0[5] = 9i32.wrapping_mul(32i32).wrapping_add(16i32) as u16;
        __t0[6] = 9i32.wrapping_mul(32i32).wrapping_add(16i32) as u16;
        __t0[7] = 9i32.wrapping_mul(32i32).wrapping_add(16i32) as u16;
        __t0[8] = 9i32.wrapping_mul(32i32).wrapping_add(25i32) as u16;
        __t0[9] = 16i32.wrapping_mul(32i32).wrapping_add(4i32) as u16;
        __t0[10] = 16i32.wrapping_mul(32i32).wrapping_add(29i32) as u16;
        __t0[11] = 16i32.wrapping_mul(32i32).wrapping_add(7i32) as u16;
        __t0[12] = 16i32.wrapping_mul(32i32).wrapping_add(7i32) as u16;
        __t0[17] = 18i32.wrapping_mul(32i32).wrapping_add(24i32) as u16;
        __t0[18] = 18i32.wrapping_mul(32i32).wrapping_add(24i32) as u16;
        __t0[19] = 21i32.wrapping_mul(32i32).wrapping_add(9i32) as u16;
        __t0
    },
);

#[unsafe(link_section = ".data..ro_after_init")]
static mut xstate_offsets: __SlateAlign16<[u32; 20]> = __SlateAlign16(
    {
        let mut __t0: [u32; 20] = unsafe { core::mem::zeroed() };
        let __t1 = 4294967295u32;
        let mut __t2: usize = 0;
        while __t2 <= 19 {
            __t0[__t2] = __t1;
            __t2 += 1;
        }
        __t0
    },
);

#[unsafe(link_section = ".data..ro_after_init")]
static mut xstate_sizes: __SlateAlign16<[u32; 20]> = __SlateAlign16(
    {
        let mut __t0: [u32; 20] = unsafe { core::mem::zeroed() };
        let __t1 = 4294967295u32;
        let mut __t2: usize = 0;
        while __t2 <= 19 {
            __t0[__t2] = __t1;
            __t2 += 1;
        }
        __t0
    },
);

#[unsafe(link_section = ".data..ro_after_init")]
static mut xstate_flags: __SlateAlign16<[u32; 20]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

/// Ordering of xstate components in uncompacted format:  The xfeature
/// number does not necessarily indicate its position in the XSAVE buffer.
/// This array defines the traversal order of xstate features.
#[unsafe(link_section = ".data..ro_after_init")]
static mut xfeature_uncompact_order: __SlateAlign16<[u32; 20]> = __SlateAlign16(
    {
        let mut __t0: [u32; 20] = unsafe { core::mem::zeroed() };
        let __t1 = 4294967295u32;
        let mut __t2: usize = 0;
        while __t2 <= 19 {
            __t0[__t2] = __t1;
            __t2 += 1;
        }
        __t0
    },
);

fn next_xfeature_order(mut i: u32, mask: u64) -> u32 {
    while (unsafe { xfeature_uncompact_order.0[i as usize] }) != 4294967295 {
        if mask & unsafe { BIT_ULL!(xfeature_uncompact_order.0[i as usize]) } != 0 {
            break;
        }
        i = i.wrapping_add(1);
    }
    i
}

// Iterate xstate features in uncompacted order:
// Return whether the system supports a given xfeature.
//
// Also return the name of the (most advanced) feature that the caller requested:
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cpu_has_xfeatures_575: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u64, *mut *const u8) -> i32>, *mut ()>(
        Some(cpu_has_xfeatures),
    )
};

fn xfeature_is_aligned64(xfeature_nr: i32) -> bool {
    (unsafe { xstate_flags.0[xfeature_nr as usize] as u64 }) & XSTATE_FLAG_ALIGNED64!()
        != 0
}

fn xfeature_is_supervisor(xfeature_nr: i32) -> bool {
    (unsafe { xstate_flags.0[xfeature_nr as usize] as u64 }) & XSTATE_FLAG_SUPERVISOR!()
        != 0
}

fn xfeature_get_offset(mut xcomp_bv: u64, xfeature: i32) -> u32 {
    let mut offs: u32 = 0;
    let mut i: u32 = 0;
    // Non-compacted format and legacy features use the cached fixed
    // offsets.
    if !__static_cpu_has__const8(7i32.wrapping_mul(32i32).wrapping_add(10) as u16)
        || xfeature <= (XFEATURE_SSE as i32) {
        return unsafe { xstate_offsets.0[xfeature as usize] };
    }
    // Compacted format offsets depend on the actual content of the
    // compacted xsave area which is determined by the xcomp_bv header
    // field.
    offs = FXSAVE_SIZE.wrapping_add(XSAVE_HDR_SIZE) as u32;
    i = XFEATURE_YMM;
    loop {
        i = find_next_bit(
            (core::ptr::addr_of_mut!(xcomp_bv) as *mut u64) as *const u64,
            8u64.wrapping_mul(core::mem::size_of::<u64>() as u64),
            i as u64,
        ) as u32;
        if (i as u64) >= 8u64.wrapping_mul(core::mem::size_of::<u64>() as u64) {
            break;
        }
        if xfeature_is_aligned64(i as i32) {
            offs = ALIGN__2!(offs, 64i32);
        }
        if i == (xfeature as u32) {
            break;
        }
        offs = offs.wrapping_add(unsafe { xstate_sizes.0[i as usize] });
        i = i.wrapping_add(1);
    }
    offs
}

/// Enable the extended processor state save/restore feature.
/// Called once per CPU onlining.
#[unsafe(no_mangle)]
extern "C" fn fpu__init_cpu_xstate() {
    if !test_cpu_cap!(
        core::ptr::addr_of_mut!(boot_cpu_data),
        4i32.wrapping_mul(32i32).wrapping_add(26)
    ) || (unsafe { fpu_kernel_cfg.max_features }) == 0 {
        return;
    }
    cr4_set_bits(X86_CR4_OSXSAVE!());
    // Must happen after CR4 setup and before xsetbv() to allow KVM
    // lazy passthrough.  Write independent of the dynamic state static
    // key as that does not work on the boot CPU. This also ensures
    // that any stale state is wiped out from XFD. Reset the per CPU
    // xfd cache too.
    if __static_cpu_has__const9(10i32.wrapping_mul(32i32).wrapping_add(4) as u16) {
        xfd_set_state(unsafe { init_fpstate.xfd });
    }
    // XCR_XFEATURE_ENABLED_MASK (aka. XCR0) sets user features
    // managed by XSAVE{C, OPT, S} and XRSTOR{S}.  Only XSAVE user
    // states can be set here.
    xsetbv(XCR_XFEATURE_ENABLED_MASK as u32, unsafe { fpu_user_cfg.max_features });
    // MSR_IA32_XSS sets supervisor states managed by XSAVES.
    if test_cpu_cap!(
        core::ptr::addr_of_mut!(boot_cpu_data),
        10i32.wrapping_mul(32i32).wrapping_add(3)
    ) {
        wrmsrq(
            MSR_IA32_XSS as u32,
            xfeatures_mask_supervisor() | xfeatures_mask_independent(),
        );
    }
}

fn xfeature_enabled(xfeature: u32) -> bool {
    (unsafe { fpu_kernel_cfg.max_features }) & BIT_ULL!(xfeature) != 0
}

#[unsafe(link_section = ".text.slate_distinct.xstate.compare_xstate_offsets")]
extern "C" fn compare_xstate_offsets(xfeature1: *const (), xfeature2: *const ()) -> i32 {
    unsafe {
        xstate_offsets.0[*(xfeature1 as *mut u32) as usize]
            .wrapping_sub(xstate_offsets.0[*(xfeature2 as *mut u32) as usize]) as i32
    }
}

/// Record the offsets and sizes of various xstates contained
/// in the XSAVE state memory layout. Also, create an ordered
/// list of xfeatures for handling out-of-order offsets.
#[unsafe(link_section = ".init.text")]
fn setup_xstate_cache() {
    let mut eax: u32 = 0;
    let mut ebx: u32 = 0;
    let mut ecx: u32 = 0;
    let mut edx: u32 = 0;
    let mut xfeature: u32 = 0;
    let mut i: u32 = 0;
    // The FP xstates and SSE xstates are legacy states. They are always
    // in the fixed offsets in the xsave area in either compacted form
    // or standard form.
    unsafe {
        xstate_offsets.0[0] = 0;
        xstate_sizes.0[0] = offsetof__36!(fxregs_state) as u32;
        xstate_offsets.0[1] = xstate_sizes.0[0];
        xstate_sizes.0[1] = sizeof_field__2!() as u32;
    }
    xfeature = XFEATURE_YMM;
    loop {
        xfeature = find_next_bit(
            unsafe {
                (core::ptr::addr_of_mut!(fpu_kernel_cfg.max_features) as *mut u64)
                    as *const u64
            },
            8u64.wrapping_mul(core::mem::size_of::<u64>() as u64),
            xfeature as u64,
        ) as u32;
        if (xfeature as u64) >= 8u64.wrapping_mul(core::mem::size_of::<u64>() as u64) {
            break;
        }
        {
            let __t0 = CPUID_LEAF_XSTATE as u32;
            let __t1 = core::ptr::addr_of_mut!(ecx);
            let __t2 = core::ptr::addr_of_mut!(edx);
            cpuid_count(__t0, xfeature as i32, &mut eax, &mut ebx, __t1, __t2)
        };
        unsafe {
            xstate_sizes.0[xfeature as usize] = eax;
            xstate_flags.0[xfeature as usize] = ecx;
        }
        // If an xfeature is supervisor state, the offset in EBX is
        // invalid, leave it to -1.
        if !xfeature_is_supervisor(xfeature as i32) {
            unsafe {
                xstate_offsets.0[xfeature as usize] = ebx;
            }
            // Populate the list of xfeatures before sorting
            let __v1: u32 = i;
            i = __v1.wrapping_add(1);
            unsafe {
                xfeature_uncompact_order.0[__v1 as usize] = xfeature;
            }
        }
        xfeature = xfeature.wrapping_add(1);
    }
    // Sort xfeatures by their offsets to support out-of-order
    // offsets in the uncompacted format.
    unsafe {
        sort(
            core::ptr::addr_of_mut!(xfeature_uncompact_order.0) as *mut (),
            i as u64,
            core::mem::size_of::<u32>() as u64,
            Some(compare_xstate_offsets),
            None,
        )
    };
}

/// Print out all the supported xstate features:
#[unsafe(link_section = ".init.text")]
fn print_xstate_features() {
    for i in 0..XFEATURE_MAX as i32 {
        let mask: u64 = BIT_ULL!(i);
        let mut name: *const u8 = core::ptr::null();
        if cpu_has_xfeatures(mask, core::ptr::addr_of_mut!(name)) != 0 {
            printk__3!(
                c"\x016x86/fpu: Supporting XSAVE feature 0x%03Lx: '%s'\n".as_ptr()
                    as *mut u8,
                mask,
                name
            );
        }
    }
}

// This check is important because it is easy to get XSTATE_*
// confused with XSTATE_BIT_*.
/// Print out xstate component offsets and sizes
#[unsafe(link_section = ".init.text")]
fn print_xstate_offset_size() {
    let mut i: i32 = 0;
    i = XFEATURE_YMM as i32;
    loop {
        i = find_next_bit(
            unsafe {
                (core::ptr::addr_of_mut!(fpu_kernel_cfg.max_features) as *mut u64)
                    as *const u64
            },
            8u64.wrapping_mul(core::mem::size_of::<u64>() as u64),
            i as u64,
        ) as i32;
        if (i as u64) >= 8u64.wrapping_mul(core::mem::size_of::<u64>() as u64) {
            break;
        }
        unsafe {
            printk__5!(
                c"\x016x86/fpu: xstate_offset[%d]: %4d, xstate_sizes[%d]: %4d\n".as_ptr()
                    as *mut u8,
                i,
                xfeature_get_offset(fpu_kernel_cfg.max_features, i),
                i,
                xstate_sizes.0[i as usize]
            );
        }
        i = i.wrapping_add(1);
    }
}

/// This function is called only during boot time when x86 caps are not set
/// up and alternative can not be used yet.
#[unsafe(link_section = ".init.text")]
fn os_xrstor_booting(xstate: *mut xregs_state) {
    let mask: u64 = (unsafe { fpu_kernel_cfg.max_features })
        & (XFEATURE_MASK_FPSTATE!() as u64);
    let lmask: u32 = mask as u32;
    let hmask: u32 = (mask >> 32i32) as u32;
    let mut err: i32 = 0;
    if __static_cpu_has__const4(10i32.wrapping_mul(32i32).wrapping_add(3) as u16) {
        unsafe {
            core::arch::asm!(
                "1:xrstors64 ({0:r})\n\txor %eax, %eax\n2:\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long (2b) - .\n .long 15 \n .popsection\n",
                in(reg) xstate,
                lateout("ax") err,
                in("ax") lmask,
                in("dx") hmask,
                options(nostack, att_syntax),
            );
        }
    } else {
        unsafe {
            core::arch::asm!(
                "1:xrstor64 ({0:r})\n\txor %eax, %eax\n2:\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long (2b) - .\n .long 15 \n .popsection\n",
                in(reg) xstate,
                lateout("ax") err,
                in("ax") lmask,
                in("dx") hmask,
                options(nostack, att_syntax),
            );
        }
    }
    // We should never fault when copying from a kernel buffer, and the FPU
    // state we set at boot time should be valid.
    let __ret_warn_on: i32 = (err != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "576: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 576b - ., 3; .popsection\n# {0}",
                const 576i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_os_xrstor_booting_0,
                sym __slate_asm_string_os_xrstor_booting_1,
                const 355i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "577: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 577b - ., 4; .popsection\n# {0}",
                const 577i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
}

// All supported features have either init state all zeros or are
// handled in setup_init_fpu() individually. This is an explicit
// feature list and does not use XFEATURE_MASK*SUPPORTED to catch
// newly added supported features at build time and make people
// actually look at the init state for the new feature.
// setup the xstate image representing the init state
#[unsafe(link_section = ".init.text")]
fn setup_init_fpu_buf() {
    if !test_cpu_cap!(
        core::ptr::addr_of_mut!(boot_cpu_data),
        4i32.wrapping_mul(32i32).wrapping_add(26)
    ) {
        return;
    }
    print_xstate_features();
    unsafe {
        xstate_init_xcomp_bv(
            core::ptr::addr_of_mut!(init_fpstate.regs.xsave),
            init_fpstate.xfeatures,
        )
    };
    // Init all the features state with header.xfeatures being 0x0
    os_xrstor_booting(unsafe { core::ptr::addr_of_mut!(init_fpstate.regs.xsave) });
    // All components are now in init state. Read the state back so
    // that init_fpstate contains all non-zero init state. This only
    // works with XSAVE, but not with XSAVEOPT and XSAVEC/S because
    // those use the init optimization which skips writing data for
    // components in init state.
    //
    // XSAVE could be used, but that would require to reshuffle the
    // data when XSAVEC/S is available because XSAVEC/S uses xstate
    // compaction. But doing so is a pointless exercise because most
    // components have an all zeros init state except for the legacy
    // ones (FP and SSE). Those can be saved with FXSAVE into the
    // legacy area. Adding new features requires to ensure that init
    // state is all zeroes or if not to add the necessary handling
    // here.
    fxsave(unsafe { core::ptr::addr_of_mut!(init_fpstate.regs.fxsave) });
}

#[unsafe(no_mangle)]
extern "C" fn xfeature_size(xfeature_nr: i32) -> i32 {
    let mut eax: u32 = 0;
    let mut ebx: u32 = 0;
    let mut ecx: u32 = 0;
    let mut edx: u32 = 0;
    let __ret_warn_on: i32 = (xfeature_nr < (XFEATURE_YMM as i32)) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "579: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 579b - ., 3; .popsection\n# {0}",
                const 579i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_xfeature_size_0,
                sym __slate_asm_string_xfeature_size_1,
                const 425i32,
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
    (__ret_warn_on != 0) as i64;
    let __ret_warn_on: i32 = (xfeature_nr >= (XFEATURE_MAX as i32)) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "581: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 581b - ., 3; .popsection\n# {0}",
                const 581i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_xfeature_size_2,
                sym __slate_asm_string_xfeature_size_3,
                const 425i32,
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
    (__ret_warn_on != 0) as i64;
    {
        let __t0 = CPUID_LEAF_XSTATE as u32;
        let __t1 = core::ptr::addr_of_mut!(ecx);
        let __t2 = core::ptr::addr_of_mut!(edx);
        cpuid_count(__t0, xfeature_nr, &mut eax, &mut ebx, __t1, __t2)
    };
    eax as i32
}

// Validate an xstate header supplied by userspace (ptrace or sigreturn)
fn validate_user_xstate_header(hdr: *const xstate_header, fpstate: *mut fpstate) -> i32 {
    // No unknown or supervisor features may be set
    if (unsafe { (*hdr).xfeatures }) & !unsafe { (*fpstate).user_xfeatures } != 0 {
        return EINVAL.wrapping_neg();
    }
    // Userspace must use the uncompacted format
    if (unsafe { (*hdr).xcomp_bv }) != 0 {
        return EINVAL.wrapping_neg();
    }
    // If 'reserved' is shrunken to add a new field, make sure to validate
    // that new field here!
    if ((const { core::mem::size_of::<[u64; 6]>() }) as u64) != 48 {
        unsafe { __compiletime_assert_583() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    // No reserved bits may be set
    if !::slate_support::opaque_is_null(
        unsafe {
            memchr_inv(
                core::ptr::addr_of!((*hdr).reserved) as *const (),
                0i32,
                core::mem::size_of::<[u64; 6]>() as u64,
            )
        },
    ) {
        return EINVAL.wrapping_neg();
    }
    0
}

#[unsafe(link_section = ".init.text")]
fn __xstate_dump_leaves() {
    let mut eax: u32 = 0;
    let mut ebx: u32 = 0;
    let mut ecx: u32 = 0;
    let mut edx: u32 = 0;
    if (unsafe { should_dump }) == 0 {
        return;
    }
    unsafe {
        should_dump = 0;
    }
    // Dump out a few leaves past the ones that we support
    // just in case there are some goodies up there
    for i in 0..(XFEATURE_MAX as i32).wrapping_add(10) {
        {
            let __t0 = CPUID_LEAF_XSTATE as u32;
            let __t1 = core::ptr::addr_of_mut!(ecx);
            let __t2 = core::ptr::addr_of_mut!(edx);
            cpuid_count(__t0, i, &mut eax, &mut ebx, __t1, __t2)
        };
        printk__7!(
            c"\x014CPUID[%02x, %02x]: eax=%08x ebx=%08x ecx=%08x edx=%08x\n".as_ptr()
                as *mut u8,
            CPUID_LEAF_XSTATE,
            i,
            eax,
            ebx,
            ecx,
            edx
        );
    }
}

static mut should_dump: i32 = 1;

/// check_xtile_data_against_struct - Check tile data state size.
///
/// Calculate the state size by multiplying the single tile size which is
/// recorded in a C struct, and the number of tiles that the CPU informs.
/// Compare the provided size with the calculation.
///
/// @size:	The tile data state size
///
/// Returns:	0 on success, -EINVAL on mismatch.
#[unsafe(link_section = ".init.text")]
fn check_xtile_data_against_struct(size: i32) -> i32 {
    let mut max_palid: u32 = 0;
    let mut palid: u32 = 0;
    let mut state_size: u32 = 0;
    let mut eax: u32 = 0;
    let mut ebx: u32 = 0;
    let mut ecx: u32 = 0;
    let mut edx: u32 = 0;
    let mut max_tile: u16 = 0;
    // Check the maximum palette id:
    //   eax: the highest numbered palette subleaf.
    {
        let __t0 = CPUID_LEAF_TILE as u32;
        let __t1 = core::ptr::addr_of_mut!(ecx);
        let __t2 = core::ptr::addr_of_mut!(edx);
        cpuid_count(__t0, 0i32, &mut max_palid, &mut ebx, __t1, __t2)
    };
    // Cross-check each tile size and find the maximum number of
    // supported tiles.
    palid = 1;
    max_tile = 0;
    while palid <= max_palid {
        let mut tile_size: u16 = 0;
        let mut max: u16 = 0;
        // Check the tile size info:
        //   eax[31:16]:  bytes per title
        //   ebx[31:16]:  the max names (or max number of tiles)
        {
            let __t3 = CPUID_LEAF_TILE as u32;
            let __t4 = core::ptr::addr_of_mut!(edx);
            let __t5 = core::ptr::addr_of_mut!(edx);
            cpuid_count(__t3, palid as i32, &mut eax, &mut ebx, __t4, __t5)
        };
        tile_size = (eax >> 16i32) as u16;
        max = (ebx >> 16i32) as u16;
        if (tile_size as u64) != (core::mem::size_of::<xtile_data>() as u64) {
            printk__4!(
                c"\x013%s: struct is %zu bytes, cpu xtile %d bytes\n".as_ptr()
                    as *mut u8,
                __stringify!(),
                core::mem::size_of::<xtile_data>() as u64,
                tile_size as i32
            );
            __xstate_dump_leaves();
            return EINVAL.wrapping_neg();
        }
        if (max as i32) > (max_tile as i32) {
            max_tile = max;
        }
        palid = palid.wrapping_add(1);
    }
    state_size = (core::mem::size_of::<xtile_data>() as u64)
        .wrapping_mul(max_tile as u64) as u32;
    if (size as u32) != state_size {
        printk__4!(
            c"\x013%s: calculated size is %u bytes, cpu state %d bytes\n".as_ptr()
                as *mut u8,
            __stringify!(),
            state_size,
            size
        );
        __xstate_dump_leaves();
        return EINVAL.wrapping_neg();
    }
    0
}

/// We have a C struct for each 'xstate'.  We need to ensure
/// that our software representation matches what the CPU
/// tells us about the state's size.
#[unsafe(link_section = ".init.text")]
fn check_xstate_against_struct(nr: i32) -> bool {
    // Ask the CPU for the size of the state.
    let sz: i32 = xfeature_size(nr);
    // Match each CPU state with the corresponding software
    // structure.
    match nr {
        2 => {
            let mut __v0: i32;
            let mut __v1: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<ymmh_struct>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<ymmh_struct>() as u64,
                        sz,
                    )
                };
                let mut __v2: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v2 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v3: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_4,
                        sym __slate_asm_string_check_xstate_against_struct_5,
                        const 569i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v3 = bug;
                unsafe {
                    __v2
                        .unwrap()(
                        __v3,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<ymmh_struct>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v1 = __ret_warn_on;
            if __v1 != 0 {
                __xstate_dump_leaves();
            }
            __v0 = 1;
            return __v0 != 0;
        }
        3 => {
            let mut __v6: i32;
            let mut __v7: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<mpx_bndreg_state>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<mpx_bndreg_state>() as u64,
                        sz,
                    )
                };
                let mut __v8: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v8 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v9: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_10,
                        sym __slate_asm_string_check_xstate_against_struct_11,
                        const 570i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v9 = bug;
                unsafe {
                    __v8
                        .unwrap()(
                        __v9,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<mpx_bndreg_state>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v7 = __ret_warn_on;
            if __v7 != 0 {
                __xstate_dump_leaves();
            }
            __v6 = 1;
            return __v6 != 0;
        }
        4 => {
            let mut __v12: i32;
            let mut __v13: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<mpx_bndcsr_state>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<mpx_bndcsr_state>() as u64,
                        sz,
                    )
                };
                let mut __v14: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v14 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v15: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_16,
                        sym __slate_asm_string_check_xstate_against_struct_17,
                        const 571i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v15 = bug;
                unsafe {
                    __v14
                        .unwrap()(
                        __v15,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<mpx_bndcsr_state>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v13 = __ret_warn_on;
            if __v13 != 0 {
                __xstate_dump_leaves();
            }
            __v12 = 1;
            return __v12 != 0;
        }
        5 => {
            let mut __v18: i32;
            let mut __v19: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<avx_512_opmask_state>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<avx_512_opmask_state>() as u64,
                        sz,
                    )
                };
                let mut __v20: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v20 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v21: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_22,
                        sym __slate_asm_string_check_xstate_against_struct_23,
                        const 572i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v21 = bug;
                unsafe {
                    __v20
                        .unwrap()(
                        __v21,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<avx_512_opmask_state>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v19 = __ret_warn_on;
            if __v19 != 0 {
                __xstate_dump_leaves();
            }
            __v18 = 1;
            return __v18 != 0;
        }
        6 => {
            let mut __v24: i32;
            let mut __v25: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<avx_512_zmm_uppers_state>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<avx_512_zmm_uppers_state>() as u64,
                        sz,
                    )
                };
                let mut __v26: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v26 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v27: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_28,
                        sym __slate_asm_string_check_xstate_against_struct_29,
                        const 573i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v27 = bug;
                unsafe {
                    __v26
                        .unwrap()(
                        __v27,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<avx_512_zmm_uppers_state>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v25 = __ret_warn_on;
            if __v25 != 0 {
                __xstate_dump_leaves();
            }
            __v24 = 1;
            return __v24 != 0;
        }
        7 => {
            let mut __v30: i32;
            let mut __v31: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<avx_512_hi16_state>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<avx_512_hi16_state>() as u64,
                        sz,
                    )
                };
                let mut __v32: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v32 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v33: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_34,
                        sym __slate_asm_string_check_xstate_against_struct_35,
                        const 574i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v33 = bug;
                unsafe {
                    __v32
                        .unwrap()(
                        __v33,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<avx_512_hi16_state>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v31 = __ret_warn_on;
            if __v31 != 0 {
                __xstate_dump_leaves();
            }
            __v30 = 1;
            return __v30 != 0;
        }
        9 => {
            let mut __v36: i32;
            let mut __v37: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<pkru_state>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<pkru_state>() as u64,
                        sz,
                    )
                };
                let mut __v38: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v38 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v39: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_40,
                        sym __slate_asm_string_check_xstate_against_struct_41,
                        const 575i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v39 = bug;
                unsafe {
                    __v38
                        .unwrap()(
                        __v39,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<pkru_state>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v37 = __ret_warn_on;
            if __v37 != 0 {
                __xstate_dump_leaves();
            }
            __v36 = 1;
            return __v36 != 0;
        }
        10 => {
            let mut __v42: i32;
            let mut __v43: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<ia32_pasid_state>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<ia32_pasid_state>() as u64,
                        sz,
                    )
                };
                let mut __v44: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v44 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v45: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_46,
                        sym __slate_asm_string_check_xstate_against_struct_47,
                        const 576i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v45 = bug;
                unsafe {
                    __v44
                        .unwrap()(
                        __v45,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<ia32_pasid_state>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v43 = __ret_warn_on;
            if __v43 != 0 {
                __xstate_dump_leaves();
            }
            __v42 = 1;
            return __v42 != 0;
        }
        17 => {
            let mut __v48: i32;
            let mut __v49: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<xtile_cfg>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<xtile_cfg>() as u64,
                        sz,
                    )
                };
                let mut __v50: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v50 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v51: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_52,
                        sym __slate_asm_string_check_xstate_against_struct_53,
                        const 577i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v51 = bug;
                unsafe {
                    __v50
                        .unwrap()(
                        __v51,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<xtile_cfg>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v49 = __ret_warn_on;
            if __v49 != 0 {
                __xstate_dump_leaves();
            }
            __v48 = 1;
            return __v48 != 0;
        }
        11 => {
            let mut __v54: i32;
            let mut __v55: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<cet_user_state>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<cet_user_state>() as u64,
                        sz,
                    )
                };
                let mut __v56: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v56 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v57: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_58,
                        sym __slate_asm_string_check_xstate_against_struct_59,
                        const 578i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v57 = bug;
                unsafe {
                    __v56
                        .unwrap()(
                        __v57,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<cet_user_state>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v55 = __ret_warn_on;
            if __v55 != 0 {
                __xstate_dump_leaves();
            }
            __v54 = 1;
            return __v54 != 0;
        }
        12 => {
            let mut __v60: i32;
            let mut __v61: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<cet_supervisor_state>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<cet_supervisor_state>() as u64,
                        sz,
                    )
                };
                let mut __v62: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v62 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v63: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_64,
                        sym __slate_asm_string_check_xstate_against_struct_65,
                        const 579i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v63 = bug;
                unsafe {
                    __v62
                        .unwrap()(
                        __v63,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<cet_supervisor_state>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v61 = __ret_warn_on;
            if __v61 != 0 {
                __xstate_dump_leaves();
            }
            __v60 = 1;
            return __v60 != 0;
        }
        19 => {
            let mut __v66: i32;
            let mut __v67: i32;
            let __ret_warn_on: i32 = ((sz as u64)
                != (core::mem::size_of::<apx_state>() as u64)) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"[%s]: struct is %zu bytes, cpu state %d bytes\n".as_ptr()
                            as *const u8,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<apx_state>() as u64,
                        sz,
                    )
                };
                let mut __v68: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v68 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v69: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_70,
                        sym __slate_asm_string_check_xstate_against_struct_71,
                        const 580i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v69 = bug;
                unsafe {
                    __v68
                        .unwrap()(
                        __v69,
                        xfeature_names.0[nr as usize],
                        core::mem::size_of::<apx_state>() as u64,
                        sz,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v67 = __ret_warn_on;
            if __v67 != 0 {
                __xstate_dump_leaves();
            }
            __v66 = 1;
            return __v66 != 0;
        }
        18 => {
            check_xtile_data_against_struct(sz);
            return true;
        }
        _ => {
            let mut __v72: i32;
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"XSAVE consistency problem: No structure for xstate: %d\n"
                            .as_ptr() as *const u8,
                        nr,
                    )
                };
                let mut __v73: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v73 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v74: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_check_xstate_against_struct_75,
                        sym __slate_asm_string_check_xstate_against_struct_76,
                        const 583i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v74 = bug;
                unsafe { __v73.unwrap()(__v74, nr) };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v72 = __ret_warn_on;
            if __v72 != 0 {
                __xstate_dump_leaves();
            }
            return false;
        }
    }
    true
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_584: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_585: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_586: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_587: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_588: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_589: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_590: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_591: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_592: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_593: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_594: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_595: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_596: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn xstate_calculate_size(xfeatures: u64, compacted: bool) -> u32 {
    let mut topmost: u32 = fls64(xfeatures).wrapping_sub(1) as u32;
    let mut offset: u32 = 0;
    let mut i: u32 = 0;
    if topmost <= XFEATURE_SSE {
        return 576;
    }
    if compacted {
        offset = xfeature_get_offset(xfeatures, topmost as i32);
    } else {
        // Walk through the xfeature order to pick the last
        i = 0;
        loop {
            i = next_xfeature_order(i, xfeatures);
            if (unsafe { xfeature_uncompact_order.0[i as usize] }) == 4294967295 {
                break;
            }
            topmost = unsafe { xfeature_uncompact_order.0[i as usize] };
            i = i.wrapping_add(1);
        }
        offset = unsafe { xstate_offsets.0[topmost as usize] };
    }
    offset.wrapping_add(unsafe { xstate_sizes.0[topmost as usize] })
}

/// This essentially double-checks what the cpu told us about
/// how large the XSAVE buffer needs to be.  We are recalculating
/// it to be safe.
///
/// Independent XSAVE features allocate their own buffers and are not
/// covered by these checks. Only the size of the buffer for task->fpu
/// is checked here.
#[unsafe(link_section = ".init.text")]
fn paranoid_xstate_size_valid(kernel_size: u32) -> bool {
    let compacted: bool = __static_cpu_has__const8(
        7i32.wrapping_mul(32i32).wrapping_add(10) as u16,
    );
    let xsaves: bool = __static_cpu_has__const4(
        10i32.wrapping_mul(32i32).wrapping_add(3) as u16,
    );
    let mut size: u32 = FXSAVE_SIZE.wrapping_add(XSAVE_HDR_SIZE) as u32;
    let mut i: i32 = 0;
    i = XFEATURE_YMM as i32;
    loop {
        i = find_next_bit(
            unsafe {
                (core::ptr::addr_of_mut!(fpu_kernel_cfg.max_features) as *mut u64)
                    as *const u64
            },
            8u64.wrapping_mul(core::mem::size_of::<u64>() as u64),
            i as u64,
        ) as i32;
        if (i as u64) >= 8u64.wrapping_mul(core::mem::size_of::<u64>() as u64) {
            break;
        }
        if !check_xstate_against_struct(i) {
            return false;
        }
        // Supervisor state components can be managed only by
        // XSAVES.
        if !xsaves && xfeature_is_supervisor(i) {
            let mut __v0: i32;
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                    | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"XSAVE consistency problem: Got supervisor feature %d, but XSAVES not advertised\n"
                            .as_ptr() as *const u8,
                        i,
                    )
                };
                let mut __v1: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v1 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v2: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_paranoid_xstate_size_valid_3,
                        sym __slate_asm_string_paranoid_xstate_size_valid_4,
                        const 634i32,
                        const 2323i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v2 = bug;
                unsafe { __v1.unwrap()(__v2, i) };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            __v0 = __ret_warn_on;
            if __v0 != 0 {
                __xstate_dump_leaves();
            }
            return false;
        }
        i = i.wrapping_add(1);
    }
    size = xstate_calculate_size(unsafe { fpu_kernel_cfg.max_features }, compacted);
    let mut __v6: i32;
    let __ret_warn_on: i32 = (size != kernel_size) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"XSAVE consistency problem: size %u != kernel_size %u\n".as_ptr()
                    as *const u8,
                size,
                kernel_size,
            )
        };
        let mut __v7: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v7 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v8: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_paranoid_xstate_size_valid_9,
                sym __slate_asm_string_paranoid_xstate_size_valid_10,
                const 640i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v8 = bug;
        unsafe { __v7.unwrap()(__v8, size, kernel_size) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __v6 = __ret_warn_on;
    if __v6 != 0 {
        __xstate_dump_leaves();
    }
    size == kernel_size
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_597: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_598: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

/// Get total size of enabled xstates in XCR0 | IA32_XSS.
///
/// Note the SDM's wording here.  "sub-function 0" only enumerates
/// the size of the *user* states.  If we use it to size a buffer
/// that we use 'XSAVES' on, we could potentially overflow the
/// buffer because 'XSAVES' saves system states too.
///
/// This also takes compaction into account. So this works for
/// XSAVEC as well.
#[unsafe(link_section = ".init.text")]
fn get_compacted_size() -> u32 {
    let mut eax: u32 = 0;
    let mut ebx: u32 = 0;
    let mut ecx: u32 = 0;
    let mut edx: u32 = 0;
    // - CPUID function 0DH, sub-function 1:
    //    EBX enumerates the size (in bytes) required by
    //    the XSAVES instruction for an XSAVE area
    //    containing all the state components
    //    corresponding to bits currently set in
    //    XCR0 | IA32_XSS.
    //
    // When XSAVES is not available but XSAVEC is (virt), then there
    // are no supervisor states, but XSAVEC still uses compacted
    // format.
    {
        let __t0 = CPUID_LEAF_XSTATE as u32;
        let __t1 = core::ptr::addr_of_mut!(ecx);
        let __t2 = core::ptr::addr_of_mut!(edx);
        cpuid_count(__t0, 1i32, &mut eax, &mut ebx, __t1, __t2)
    };
    ebx
}

/// Get the total size of the enabled xstates without the independent supervisor
/// features.
#[unsafe(link_section = ".init.text")]
fn get_xsave_compacted_size() -> u32 {
    let mask: u64 = xfeatures_mask_independent();
    let mut size: u32 = 0;
    if mask == 0 {
        return get_compacted_size();
    }
    // Disable independent features.
    wrmsrq(MSR_IA32_XSS as u32, xfeatures_mask_supervisor());
    // Ask the hardware what size is required of the buffer.
    // This is the size required for the task->fpu buffer.
    size = get_compacted_size();
    // Re-enable independent features so XSAVES will work on them again.
    wrmsrq(MSR_IA32_XSS as u32, xfeatures_mask_supervisor() | mask);
    size
}

#[unsafe(link_section = ".init.text")]
fn get_xsave_size_user() -> u32 {
    let mut eax: u32 = 0;
    let mut ebx: u32 = 0;
    let mut ecx: u32 = 0;
    let mut edx: u32 = 0;
    // - CPUID function 0DH, sub-function 0:
    //    EBX enumerates the size (in bytes) required by
    //    the XSAVE instruction for an XSAVE area
    //    containing all the *user* state components
    //    corresponding to bits currently set in XCR0.
    {
        let __t0 = CPUID_LEAF_XSTATE as u32;
        let __t1 = core::ptr::addr_of_mut!(ecx);
        let __t2 = core::ptr::addr_of_mut!(edx);
        cpuid_count(__t0, 0i32, &mut eax, &mut ebx, __t1, __t2)
    };
    ebx
}

#[unsafe(link_section = ".init.text")]
fn init_xstate_size() -> i32 {
    // Recompute the context size for enabled features:
    let mut user_size: u32 = 0;
    let mut kernel_size: u32 = 0;
    let mut kernel_default_size: u32 = 0;
    let compacted: bool = __static_cpu_has__const8(
        7i32.wrapping_mul(32i32).wrapping_add(10) as u16,
    );
    // Uncompacted user space size
    user_size = get_xsave_size_user();
    // XSAVES kernel size includes supervisor states and uses compacted
    // format. XSAVEC uses compacted format, but does not save
    // supervisor states.
    //
    // XSAVE[OPT] do not support supervisor states so kernel and user
    // size is identical.
    if compacted {
        kernel_size = get_xsave_compacted_size();
    } else {
        kernel_size = user_size;
    }
    kernel_default_size = xstate_calculate_size(
        unsafe { fpu_kernel_cfg.default_features },
        compacted,
    );
    if !paranoid_xstate_size_valid(kernel_size) {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        fpu_kernel_cfg.max_size = kernel_size;
        fpu_user_cfg.max_size = user_size;
        fpu_kernel_cfg.default_size = kernel_default_size;
        fpu_user_cfg.default_size = xstate_calculate_size(
            fpu_user_cfg.default_features,
            false,
        );
        guest_default_cfg.size = xstate_calculate_size(
            guest_default_cfg.features,
            compacted,
        );
    }
    0
}

/// We enabled the XSAVE hardware, but something went wrong and
/// we can not use it.  Disable it.
#[unsafe(link_section = ".init.text")]
fn fpu__init_disable_system_xstate(legacy_size: u32) {
    printk!(c"\x016x86/fpu: XSAVE disabled\n".as_ptr() as *mut u8);
    unsafe {
        fpu_kernel_cfg.max_features = 0;
    }
    cr4_clear_bits(X86_CR4_OSXSAVE!());
    unsafe { setup_clear_cpu_cap(X86_FEATURE_XSAVE!() as u32) };
    // Restore the legacy size.
    unsafe {
        fpu_kernel_cfg.max_size = legacy_size;
        fpu_kernel_cfg.default_size = legacy_size;
        fpu_user_cfg.max_size = legacy_size;
        fpu_user_cfg.default_size = legacy_size;
        guest_default_cfg.size = legacy_size;
    }
    // Prevent enabling the static branch which enables writes to the
    // XFD MSR.
    unsafe {
        init_fpstate.xfd = 0;
    }
    unsafe { fpstate_reset(x86_task_fpu(get_current())) };
}

#[unsafe(link_section = ".init.text")]
fn host_default_mask() -> u64 {
    // Exclude dynamic features (require userspace opt-in) and features
    // that are supported only for KVM guests.
    !((XFEATURE_MASK_USER_DYNAMIC!() as u64)
        | (XFEATURE_MASK_GUEST_SUPERVISOR!() as u64))
}

#[unsafe(link_section = ".init.text")]
fn guest_default_mask() -> u64 {
    // Exclude dynamic features, which require userspace opt-in even
    // for KVM guests.
    !(XFEATURE_MASK_USER_DYNAMIC!() as u64)
}

/// Enable and initialize the xsave feature.
/// Called once per system bootup.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".init.text")]
extern "C" fn fpu__init_system_xstate(legacy_size: u32) {
    let mut eax: u32 = 0;
    let mut ebx: u32 = 0;
    let mut ecx: u32 = 0;
    let mut edx: u32 = 0;
    let mut xfeatures: u64 = 0;
    let mut err: i32 = 0;
    let mut i: i32 = 0;
    if !test_cpu_cap!(
        core::ptr::addr_of_mut!(boot_cpu_data),
        4i32.wrapping_mul(32i32).wrapping_add(26)
    ) {
        printk__9!(c"\x016x86/fpu: x87 FPU will use %s\n".as_ptr() as *mut u8);
        return;
    }
    // Find user xstates supported by the processor.
    {
        let __t0 = CPUID_LEAF_XSTATE as u32;
        let __t1 = core::ptr::addr_of_mut!(ecx);
        let __t2 = core::ptr::addr_of_mut!(edx);
        cpuid_count(__t0, 0i32, &mut eax, &mut ebx, __t1, __t2)
    };
    unsafe {
        fpu_kernel_cfg.max_features = (eax as u64).wrapping_add((edx as u64) << 32i32);
    }
    // Find supervisor xstates supported by the processor.
    {
        let __t3 = CPUID_LEAF_XSTATE as u32;
        let __t4 = core::ptr::addr_of_mut!(ecx);
        let __t5 = core::ptr::addr_of_mut!(edx);
        cpuid_count(__t3, 1i32, &mut eax, &mut ebx, __t4, __t5)
    };
    unsafe {
        fpu_kernel_cfg.max_features |= (ecx as u64).wrapping_add((edx as u64) << 32i32);
    }
    if (unsafe { fpu_kernel_cfg.max_features }) & (XFEATURE_MASK_FPSSE!() as u64)
        != (XFEATURE_MASK_FPSSE!() as u64) {
        // This indicates that something really unexpected happened
        // with the enumeration.  Disable XSAVE and try to continue
        // booting without it.  This is too early to BUG().
        unsafe {
            printk__2!(
                c"\x013x86/fpu: FP/SSE not present amongst the CPU's xstate features: 0x%llx.\n"
                    .as_ptr() as *mut u8,
                fpu_kernel_cfg.max_features
            );
        }
    } else {
        if (unsafe { fpu_kernel_cfg.max_features }) & (XFEATURE_MASK_APX!() as u64) != 0
            && (unsafe { fpu_kernel_cfg.max_features })
                & ((XFEATURE_MASK_BNDREGS!() | XFEATURE_MASK_BNDCSR!()) as u64) != 0 {
            // This is a problematic CPU configuration where two
            // conflicting state components are both enumerated.
            unsafe {
                printk__2!(
                    c"\x013x86/fpu: Both APX/MPX present in the CPU's xstate features: 0x%llx.\n"
                        .as_ptr() as *mut u8,
                    fpu_kernel_cfg.max_features
                );
            }
        } else {
            unsafe {
                fpu_kernel_cfg.independent_features = fpu_kernel_cfg.max_features
                    & (XFEATURE_MASK_INDEPENDENT!() as u64);
            }
            // Clear XSAVE features that are disabled in the normal CPUID.
            i = 0;
            while (i as u64) < ARRAY_SIZE__17!() {
                let cid: u16 = unsafe { xsave_cpuid_features.0[i as usize] };
                // Careful: X86_FEATURE_FPU is 0!
                if i != (XFEATURE_FP as i32) && cid == 0 || boot_cpu_has__2!(cid) == 0 {
                    unsafe {
                        fpu_kernel_cfg.max_features &= !BIT_ULL!(i);
                    }
                }
                i = i.wrapping_add(1);
            }
            if !__static_cpu_has__const9(
                10i32.wrapping_mul(32i32).wrapping_add(4) as u16,
            ) {
                unsafe {
                    fpu_kernel_cfg.max_features &= !XFEATURE_MASK_USER_DYNAMIC!() as u64;
                }
            }
            if !__static_cpu_has__const4(
                10i32.wrapping_mul(32i32).wrapping_add(3) as u16,
            ) {
                unsafe {
                    fpu_kernel_cfg.max_features &= XFEATURE_MASK_USER_SUPPORTED!()
                        as u64;
                }
            } else {
                unsafe {
                    fpu_kernel_cfg.max_features &= (XFEATURE_MASK_USER_SUPPORTED!()
                        | XFEATURE_MASK_SUPERVISOR_SUPPORTED!()) as u64;
                }
            }
            unsafe {
                fpu_user_cfg.max_features = fpu_kernel_cfg.max_features;
                fpu_user_cfg.max_features &= XFEATURE_MASK_USER_SUPPORTED!() as u64;
            }
            // Now, given maximum feature set, determine default values by
            // applying default masks.
            unsafe {
                fpu_kernel_cfg.default_features = fpu_kernel_cfg.max_features
                    & host_default_mask();
                fpu_user_cfg.default_features = fpu_user_cfg.max_features
                    & host_default_mask();
                guest_default_cfg.features = fpu_kernel_cfg.max_features
                    & guest_default_mask();
            }
            // Store it for paranoia check at the end
            xfeatures = unsafe { fpu_kernel_cfg.max_features };
            // Initialize the default XFD state in initfp_state and enable the
            // dynamic sizing mechanism if dynamic states are available.  The
            // static key cannot be enabled here because this runs before
            // jump_label_init(). This is delayed to an initcall.
            unsafe {
                init_fpstate.xfd = fpu_user_cfg.max_features
                    & (XFEATURE_MASK_USER_DYNAMIC!() as u64);
            }
            // Set up compaction feature bit
            if __static_cpu_has__const10(
                10i32.wrapping_mul(32i32).wrapping_add(1) as u16,
            )
                || __static_cpu_has__const4(
                    10i32.wrapping_mul(32i32).wrapping_add(3) as u16,
                ) {
                if !test_cpu_cap!(
                    core::ptr::addr_of_mut!(boot_cpu_data),
                    7i32.wrapping_mul(32i32).wrapping_add(10)
                ) {
                    let __ret_warn_on: i32 = ((unsafe { alternatives_patched }) != 0)
                        as i32;
                    if unlikely!(__ret_warn_on) != 0 {
                        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                        unsafe {
                            core::arch::asm!(
                                "599: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 599b - ., 3; .popsection\n# {0}",
                                const 599i32,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                sym __slate_asm_string_fpu__init_system_xstate_5,
                                sym __slate_asm_string_fpu__init_system_xstate_6,
                                const 906i32,
                                const 2305i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "600: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 600b - ., 4; .popsection\n# {0}",
                                const 600i32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                    (__ret_warn_on != 0) as i64;
                }
                set_cpu_cap!(
                    core::ptr::addr_of_mut!(boot_cpu_data),
                    7i32.wrapping_mul(32i32).wrapping_add(10)
                );
                set_bit(
                    7i32.wrapping_mul(32i32).wrapping_add(10) as i64,
                    core::ptr::addr_of_mut!(cpu_caps_set) as *mut u64,
                );
            }
            // Enable xstate instructions to be able to continue with initialization:
            fpu__init_cpu_xstate();
            // Cache size, offset and flags for initialization
            setup_xstate_cache();
            err = init_xstate_size();
            if err == 0 {
                // Update info used for ptrace frames; use standard-format size and no
                // supervisor xstates:
                unsafe {
                    update_regset_xstate_info(
                        fpu_user_cfg.max_size,
                        fpu_user_cfg.max_features,
                    )
                };
                // init_fpstate excludes dynamic states as they are large but init
                // state is zero.
                unsafe {
                    init_fpstate.size = fpu_kernel_cfg.default_size;
                    init_fpstate.xfeatures = fpu_kernel_cfg.default_features;
                }
                if (unsafe { init_fpstate.size as u64 }) > 4096 {
                    unsafe {
                        printk__3!(
                            c"\x014x86/fpu: init_fpstate buffer too small (%zu < %d)\n"
                                .as_ptr() as *mut u8,
                            4096u64,
                            init_fpstate.size
                        );
                    }
                } else {
                    setup_init_fpu_buf();
                    // Paranoia check whether something in the setup modified the
                    // xfeatures mask.
                    if xfeatures != unsafe { fpu_kernel_cfg.max_features } {
                        unsafe {
                            printk__3!(
                                c"\x013x86/fpu: xfeatures modified from 0x%016llx to 0x%016llx during init\n"
                                    .as_ptr() as *mut u8,
                                xfeatures,
                                fpu_kernel_cfg.max_features
                            );
                        }
                    } else {
                        // CPU capabilities initialization runs before FPU init. So
                        // X86_FEATURE_OSXSAVE is not set. Now that XSAVE is completely
                        // functional, set the feature bit so depending code works.
                        if !test_cpu_cap!(
                            core::ptr::addr_of_mut!(boot_cpu_data),
                            4i32.wrapping_mul(32i32).wrapping_add(27)
                        ) {
                            let __ret_warn_on: i32 = ((unsafe { alternatives_patched })
                                != 0) as i32;
                            if unlikely!(__ret_warn_on) != 0 {
                                let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                                unsafe {
                                    core::arch::asm!(
                                        "601: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 601b - ., 3; .popsection\n# {0}",
                                        const 601i32,
                                        options(nostack, att_syntax),
                                    );
                                    core::arch::asm!(
                                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                        sym __slate_asm_string_fpu__init_system_xstate_9,
                                        sym __slate_asm_string_fpu__init_system_xstate_10,
                                        const 955i32,
                                        const 2305i32,
                                        const 16u64,
                                        options(nostack, att_syntax),
                                    );
                                    core::arch::asm!(
                                        "602: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 602b - ., 4; .popsection\n# {0}",
                                        const 602i32,
                                        options(nostack, att_syntax),
                                    );
                                }
                            }
                            (__ret_warn_on != 0) as i64;
                        }
                        set_cpu_cap!(
                            core::ptr::addr_of_mut!(boot_cpu_data),
                            4i32.wrapping_mul(32i32).wrapping_add(27)
                        );
                        set_bit(
                            4i32.wrapping_mul(32i32).wrapping_add(27) as i64,
                            core::ptr::addr_of_mut!(cpu_caps_set) as *mut u64,
                        );
                        print_xstate_offset_size();
                        unsafe {
                            printk__4!(
                                c"\x016x86/fpu: Enabled xstate features 0x%llx, context size is %d bytes, using '%s' format.\n"
                                    .as_ptr() as *mut u8,
                                fpu_kernel_cfg.max_features,
                                fpu_kernel_cfg.max_size,
                                if (test_cpu_cap!(
                                    core::ptr::addr_of_mut!(boot_cpu_data),
                                    7i32.wrapping_mul(32i32).wrapping_add(10)
                                ) as i32) != 0 {
                                    c"compacted".as_ptr() as *mut u8
                                } else {
                                    c"standard".as_ptr() as *mut u8
                                }
                            );
                        }
                        return;
                    }
                }
            }
        }
    }
    fpu__init_disable_system_xstate(
        legacy_size,
    ); // something went wrong, try to boot without any XSAVE support
}

/// Restore minimal FPU state after suspend:
#[unsafe(no_mangle)]
extern "C" fn fpu__resume_cpu() {
    // Restore XCR0 on xsave capable CPUs:
    if __static_cpu_has__const3(4i32.wrapping_mul(32i32).wrapping_add(26) as u16) {
        xsetbv(XCR_XFEATURE_ENABLED_MASK as u32, unsafe { fpu_user_cfg.max_features });
    }
    // Restore IA32_XSS. The same CPUID bit enumerates support
    // of XSAVES and MSR_IA32_XSS.
    if __static_cpu_has__const4(10i32.wrapping_mul(32i32).wrapping_add(3) as u16) {
        wrmsrq(
            MSR_IA32_XSS as u32,
            xfeatures_mask_supervisor() | xfeatures_mask_independent(),
        );
    }
    if fpu_state_size_dynamic() {
        wrmsrq(
            MSR_IA32_XFD as u32,
            unsafe { (*(*x86_task_fpu(get_current())).fpstate).xfd },
        );
    }
}

/// Given an xstate feature nr, calculate where in the xsave
/// buffer the state is.  Callers should ensure that the buffer
/// is valid.
fn __raw_xsave_addr(xsave: *mut xregs_state, xfeature_nr: i32) -> *mut () {
    let xcomp_bv: u64 = unsafe { (*xsave).header.xcomp_bv };
    let mut __v0: i64;
    let __ret_warn_on: i32 = !xfeature_enabled(xfeature_nr as u32) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "603: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 603b - ., 3; .popsection\n# {0}",
                const 603i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___raw_xsave_addr_1,
                sym __slate_asm_string___raw_xsave_addr_2,
                const 1002i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "604: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 604b - ., 4; .popsection\n# {0}",
                const 604i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return core::ptr::null_mut::<()>();
    }
    if __static_cpu_has__const8(7i32.wrapping_mul(32i32).wrapping_add(10) as u16) {
        let mut __v3: i64;
        let __ret_warn_on: i32 = (xcomp_bv & BIT_ULL!(xfeature_nr) == 0) as i32;
        if unlikely!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "605: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 605b - ., 3; .popsection\n# {0}",
                    const 605i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string___raw_xsave_addr_4,
                    sym __slate_asm_string___raw_xsave_addr_5,
                    const 1006i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "606: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 606b - ., 4; .popsection\n# {0}",
                    const 606i32,
                    options(nostack, att_syntax),
                );
            }
        }
        __v3 = (__ret_warn_on != 0) as i64;
        if __v3 != 0 {
            return core::ptr::null_mut::<()>();
        }
    }
    unsafe {
        ((xsave as *mut ()) as *const u8)
            .wrapping_offset(xfeature_get_offset(xcomp_bv, xfeature_nr) as isize)
            as *mut ()
    }
}

/// Given the xsave area and a state inside, this function returns the
/// address of the state.
///
/// This is the API that is called to get xstate address in either
/// standard format or compacted format of xsave area.
///
/// Note that if there is no data for the field in the xsave buffer
/// this will return NULL.
///
/// Inputs:
/// 	xstate: the thread's storage area for all FPU data
/// 	xfeature_nr: state which is defined in xsave.h (e.g. XFEATURE_FP,
/// 	XFEATURE_SSE, etc...)
/// Output:
/// 	address of the state in the xsave area, or NULL if the
/// 	field is not present in the xsave buffer.
#[unsafe(no_mangle)]
extern "C" fn get_xsave_addr(xsave: *mut xregs_state, xfeature_nr: i32) -> *mut () {
    // Do we even *have* xsave state?
    if !test_cpu_cap!(
        core::ptr::addr_of_mut!(boot_cpu_data),
        4i32.wrapping_mul(32i32).wrapping_add(26)
    ) {
        return core::ptr::null_mut::<()>();
    }
    // We should not ever be requesting features that we
    // have not enabled.
    let mut __v0: i64;
    let __ret_warn_on: i32 = !xfeature_enabled(xfeature_nr as u32) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "607: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 607b - ., 3; .popsection\n# {0}",
                const 607i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_get_xsave_addr_1,
                sym __slate_asm_string_get_xsave_addr_2,
                const 1043i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "608: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 608b - ., 4; .popsection\n# {0}",
                const 608i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return core::ptr::null_mut::<()>();
    }
    // This assumes the last 'xsave*' instruction to
    // have requested that 'xfeature_nr' be saved.
    // If it did not, we might be seeing and old value
    // of the field in the buffer.
    //
    // This can happen because the last 'xsave' did not
    // request that this feature be saved (unlikely)
    // or because the "init optimization" caused it
    // to not be saved.
    if (unsafe { (*xsave).header.xfeatures }) & BIT_ULL!(xfeature_nr) == 0 {
        return core::ptr::null_mut::<()>();
    }
    __raw_xsave_addr(xsave, xfeature_nr)
}

/// Given an xstate feature nr, calculate where in the xsave buffer the state is.
/// The xsave buffer should be in standard format, not compacted (e.g. user mode
/// signal frames).
#[unsafe(no_mangle)]
extern "C" fn get_xsave_addr_user(xsave: *mut xregs_state, xfeature_nr: i32) -> *mut () {
    let mut __v0: i64;
    let __ret_warn_on: i32 = !xfeature_enabled(xfeature_nr as u32) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "609: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 609b - ., 3; .popsection\n# {0}",
                const 609i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_get_xsave_addr_user_1,
                sym __slate_asm_string_get_xsave_addr_user_2,
                const 1071i32,
                const 2307i32,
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
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return core::ptr::null_mut::<()>();
    }
    unsafe {
        ((xsave as *mut ()) as *const u8)
            .wrapping_offset(xstate_offsets.0[xfeature_nr as usize] as isize) as *mut ()
    }
}

/// This will go out and modify PKRU register to set the access
/// rights for @pkey to @init_val.
#[unsafe(no_mangle)]
extern "C" fn arch_set_user_pkey_access(pkey: i32, init_val: u64) -> i32 {
    let mut old_pkru: u32 = 0;
    let mut new_pkru_bits: u32 = 0;
    let mut pkey_shift: i32 = 0;
    // This check implies XSAVE support.  OSPKE only gets
    // set if we enable XSAVE and we enable PKU in XCR0.
    if !__static_cpu_has__const2(16i32.wrapping_mul(32i32).wrapping_add(4) as u16) {
        return EINVAL.wrapping_neg();
    }
    // This code should only be called with valid 'pkey'
    // values originating from in-kernel users.  Complain
    // if a bad value is observed.
    let mut __v0: i64;
    let __ret_warn_on: i32 = (pkey >= arch_max_pkey__2!()) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "611: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 611b - ., 3; .popsection\n# {0}",
                const 611i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_arch_set_user_pkey_access_1,
                sym __slate_asm_string_arch_set_user_pkey_access_2,
                const 1100i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "612: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 612b - ., 4; .popsection\n# {0}",
                const 612i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EINVAL.wrapping_neg();
    }
    // Set the bits we need in PKRU:
    if init_val & (PKEY_DISABLE_ACCESS as u64) != 0 {
        new_pkru_bits |= PKRU_AD_BIT;
    }
    if init_val & (PKEY_DISABLE_WRITE as u64) != 0 {
        new_pkru_bits |= PKRU_WD_BIT;
    }
    // Shift the bits in to the correct place in PKRU for pkey:
    pkey_shift = pkey.wrapping_mul(PKRU_BITS_PER_PKEY);
    new_pkru_bits <<= pkey_shift;
    // Get old PKRU and mask off any old bits in place:
    old_pkru = read_pkru();
    old_pkru &= !((PKRU_AD_BIT | PKRU_WD_BIT) << pkey_shift);
    // Write old part along with new part:
    write_pkru(old_pkru | new_pkru_bits);
    0
}

fn copy_feature(
    from_xstate: bool,
    to: &mut membuf,
    xstate: *mut (),
    init_xstate: *mut (),
    size: u32,
) {
    {
        let __t0 = (if from_xstate { xstate } else { init_xstate }) as *const ();
        membuf_write(to, __t0, size as u64)
    };
}

/// __copy_xstate_to_uabi_buf - Copy kernel saved xstate to a UABI buffer
/// @to:		membuf descriptor
/// @fpstate:	The fpstate buffer from which to copy
/// @xfeatures:	The mask of xfeatures to save (XSAVE mode only)
/// @pkru_val:	The PKRU value to store in the PKRU component
/// @copy_mode:	The requested copy mode
///
/// Converts from kernel XSAVE or XSAVES compacted format to UABI conforming
/// format, i.e. from the kernel internal hardware dependent storage format
/// to the requested @mode. UABI XSTATE is always uncompacted!
///
/// It supports partial copy but @to.pos always starts from zero.
#[unsafe(no_mangle)]
extern "C" fn __copy_xstate_to_uabi_buf(
    mut to: membuf,
    fpstate: *mut fpstate,
    xfeatures: u64,
    pkru_val: u32,
    copy_mode: u32,
) {
    let off_mxcsr: u32 = offsetof__16!(fxregs_state) as u32;
    let xinit: *mut xregs_state = unsafe {
        core::ptr::addr_of_mut!(init_fpstate.regs.xsave)
    };
    let xsave: *mut xregs_state = unsafe {
        core::ptr::addr_of_mut!((*fpstate).regs.xsave)
    };
    let mut zerofrom: u32 = 0;
    let mut i: u32 = 0;
    let mut xfeature: u32 = 0;
    let mut header: xstate_header = xstate_header::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(header) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut mask: u64 = 0;
    unsafe {
        memset(
            core::ptr::addr_of_mut!(header) as *mut (),
            0i32,
            core::mem::size_of::<xstate_header>() as u64,
        )
    };
    header.xfeatures = unsafe { (*xsave).header.xfeatures };
    // Mask out the feature bits depending on copy mode
    match copy_mode {
        XSTATE_COPY_FP => {
            header.xfeatures &= XFEATURE_MASK_FP!() as u64;
        }
        XSTATE_COPY_FX => {
            header.xfeatures &= (XFEATURE_MASK_FP!() | XFEATURE_MASK_SSE!()) as u64;
        }
        XSTATE_COPY_XSAVE => {
            header.xfeatures &= (unsafe { (*fpstate).user_xfeatures }) & xfeatures;
        }
        _ => {}
    }
    // Copy FP state up to MXCSR
    {
        let __t0 = header.xfeatures & (XFEATURE_MASK_FP!() as u64) != 0;
        let __t1 = unsafe { core::ptr::addr_of_mut!((*xsave).i387) as *mut () };
        let __t2 = unsafe { core::ptr::addr_of_mut!((*xinit).i387) as *mut () };
        copy_feature(__t0, &mut to, __t1, __t2, off_mxcsr)
    };
    // Copy MXCSR when SSE or YMM are set in the feature mask
    {
        let __t3 = header.xfeatures
            & ((XFEATURE_MASK_SSE!() | XFEATURE_MASK_YMM!()) as u64) != 0;
        let __t4 = unsafe { core::ptr::addr_of_mut!((*xsave).i387.mxcsr) as *mut () };
        let __t5 = unsafe { core::ptr::addr_of_mut!((*xinit).i387.mxcsr) as *mut () };
        copy_feature(__t3, &mut to, __t4, __t5, core::mem::size_of::<u64>() as u32)
    };
    // Copy the remaining FP state
    {
        let __t6 = header.xfeatures & (XFEATURE_MASK_FP!() as u64) != 0;
        let __t7 = unsafe { core::ptr::addr_of_mut!((*xsave).i387.st_space) as *mut () };
        let __t8 = unsafe { core::ptr::addr_of_mut!((*xinit).i387.st_space) as *mut () };
        copy_feature(__t6, &mut to, __t7, __t8, core::mem::size_of::<[u32; 32]>() as u32)
    };
    // Copy the SSE state - shared with YMM, but independently managed
    {
        let __t9 = header.xfeatures & (XFEATURE_MASK_SSE!() as u64) != 0;
        let __t10 = unsafe {
            core::ptr::addr_of_mut!((*xsave).i387.xmm_space) as *mut ()
        };
        let __t11 = unsafe {
            core::ptr::addr_of_mut!((*xinit).i387.xmm_space) as *mut ()
        };
        copy_feature(
            __t9,
            &mut to,
            __t10,
            __t11,
            core::mem::size_of::<[u32; 64]>() as u32,
        )
    };
    if copy_mode == XSTATE_COPY_XSAVE {
        // Zero the padding area
        membuf_zero(&mut to, core::mem::size_of::<[u32; 12]>() as u64);
        // Copy xsave->i387.sw_reserved
        {
            let __t12 = core::ptr::addr_of_mut!(xstate_fx_sw_bytes) as *const ();
            membuf_write(&mut to, __t12, core::mem::size_of::<[u32; 12]>() as u64)
        };
        // Copy the user space relevant state of @xsave->header
        {
            let __t13 = core::ptr::addr_of_mut!(header) as *const ();
            membuf_write(&mut to, __t13, core::mem::size_of::<xstate_header>() as u64)
        };
        zerofrom = offsetof__22!() as u32;
        // This 'mask' indicates which states to copy from fpstate.
        // Those extended states that are not present in fpstate are
        // either disabled or initialized:
        //
        // In non-compacted format, disabled features still occupy
        // state space but there is no state to copy from in the
        // compacted init_fpstate. The gap tracking will zero these
        // states.
        //
        // The extended features have an all zeroes init state. Thus,
        // remove them from 'mask' to zero those features in the user
        // buffer instead of retrieving them from init_fpstate.
        mask = header.xfeatures;
        i = 0;
        loop {
            i = next_xfeature_order(i, mask);
            if (unsafe { xfeature_uncompact_order.0[i as usize] }) == 4294967295 {
                break;
            }
            xfeature = unsafe { xfeature_uncompact_order.0[i as usize] };
            // If there was a feature or alignment gap, zero the space
            // in the destination buffer.
            if zerofrom < unsafe { xstate_offsets.0[xfeature as usize] } {
                {
                    let __t14 = unsafe {
                        xstate_offsets.0[xfeature as usize].wrapping_sub(zerofrom) as u64
                    };
                    membuf_zero(&mut to, __t14)
                };
            }
            if xfeature == XFEATURE_PKRU {
                let mut pkru: pkru_state = pkru_state {
                    pkru: 0,
                    ..pkru_state::ZERO
                };
                // PKRU is not necessarily up to date in the
                // XSAVE buffer. Use the provided value.
                pkru.pkru = pkru_val;
                {
                    let __t15 = core::ptr::addr_of_mut!(pkru) as *const ();
                    membuf_write(
                        &mut to,
                        __t15,
                        core::mem::size_of::<pkru_state>() as u64,
                    )
                };
            } else {
                {
                    let __t16 = __raw_xsave_addr(xsave, xfeature as i32) as *const ();
                    let __t17 = unsafe { xstate_sizes.0[xfeature as usize] as u64 };
                    membuf_write(&mut to, __t16, __t17)
                };
            }
            // Keep track of the last copied state in the non-compacted
            // target buffer for gap zeroing.
            zerofrom = unsafe {
                xstate_offsets.0[xfeature as usize]
                    .wrapping_add(xstate_sizes.0[xfeature as usize])
            };
            i = i.wrapping_add(1);
        }
    }
    if to.left != 0 {
        {
            let __t18 = to.left;
            membuf_zero(&mut to, __t18)
        };
    }
}

/// copy_xstate_to_uabi_buf - Copy kernel saved xstate to a UABI buffer
/// @to:		membuf descriptor
/// @tsk:	The task from which to copy the saved xstate
/// @copy_mode:	The requested copy mode
///
/// Converts from kernel XSAVE or XSAVES compacted format to UABI conforming
/// format, i.e. from the kernel internal hardware dependent storage format
/// to the requested @mode. UABI XSTATE is always uncompacted!
///
/// It supports partial copy but @to.pos always starts from zero.
#[unsafe(no_mangle)]
extern "C" fn copy_xstate_to_uabi_buf(
    to: membuf,
    tsk: *mut task_struct,
    copy_mode: u32,
) {
    unsafe {
        __copy_xstate_to_uabi_buf(
            to,
            (*x86_task_fpu(tsk)).fpstate,
            (*(*x86_task_fpu(tsk)).fpstate).user_xfeatures,
            (*tsk).thread.pkru,
            copy_mode,
        )
    };
}

fn copy_from_buffer(
    dst: *mut (),
    offset: u32,
    size: u32,
    kbuf: *const (),
    ubuf: *const (),
) -> i32 {
    if !::slate_support::opaque_is_null(kbuf) {
        unsafe {
            memcpy(
                dst,
                (kbuf as *const u8).wrapping_offset(offset as isize) as *const (),
                size as u64,
            )
        };
    } else {
        if copy_from_user(
            dst,
            unsafe { (ubuf as *const u8).wrapping_offset(offset as isize) as *const () },
            size as u64,
        ) != 0 {
            return EFAULT.wrapping_neg();
        }
    }
    0
}

/// copy_uabi_to_xstate - Copy a UABI format buffer to the kernel xstate
/// @fpstate:	The fpstate buffer to copy to
/// @kbuf:	The UABI format buffer, if it comes from the kernel
/// @ubuf:	The UABI format buffer, if it comes from userspace
/// @pkru:	The location to write the PKRU value to
///
/// Converts from the UABI format into the kernel internal hardware
/// dependent format.
///
/// This function ultimately has three different callers with distinct PKRU
/// behavior.
/// 1.	When called from sigreturn the PKRU register will be restored from
/// 	@fpstate via an XRSTOR. Correctly copying the UABI format buffer to
/// 	@fpstate is sufficient to cover this case, but the caller will also
/// 	pass a pointer to the thread_struct's pkru field in @pkru and updating
/// 	it is harmless.
/// 2.	When called from ptrace the PKRU register will be restored from the
/// 	thread_struct's pkru field. A pointer to that is passed in @pkru.
/// 	The kernel will restore it manually, so the XRSTOR behavior that resets
/// 	the PKRU register to the hardware init value (0) if the corresponding
/// 	xfeatures bit is not set is emulated here.
/// 3.	When called from KVM the PKRU register will be restored from the vcpu's
/// 	pkru field. A pointer to that is passed in @pkru. KVM hasn't used
/// 	XRSTOR and hasn't had the PKRU resetting behavior described above. To
/// 	preserve that KVM behavior, it passes NULL for @pkru if the xfeatures
/// 	bit is not set.
fn copy_uabi_to_xstate(
    fpstate: *mut fpstate,
    kbuf: *const (),
    ubuf: *const (),
    pkru: *mut u32,
) -> i32 {
    let xsave: *mut xregs_state = unsafe {
        core::ptr::addr_of_mut!((*fpstate).regs.xsave)
    };
    let mut offset: u32 = 0;
    let mut size: u32 = 0;
    let mut hdr: xstate_header = xstate_header::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(hdr) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut mask: u64 = 0;
    offset = offsetof__31!() as u32;
    if copy_from_buffer(
        core::ptr::addr_of_mut!(hdr) as *mut (),
        offset,
        core::mem::size_of::<xstate_header>() as u32,
        kbuf,
        ubuf,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    if validate_user_xstate_header(
        core::ptr::addr_of_mut!(hdr) as *const xstate_header,
        fpstate,
    ) != 0 {
        return EINVAL.wrapping_neg();
    }
    // Validate MXCSR when any of the related features is in use
    mask = (XFEATURE_MASK_FP!() | XFEATURE_MASK_SSE!() | XFEATURE_MASK_YMM!()) as u64;
    if hdr.xfeatures & mask != 0 {
        let mut mxcsr: [u32; 2] = [0u32; 2];
        offset = offsetof__16!(fxregs_state) as u32;
        if copy_from_buffer(
            mxcsr.as_mut_ptr() as *mut (),
            offset,
            core::mem::size_of::<[u32; 2]>() as u32,
            kbuf,
            ubuf,
        ) != 0 {
            return EFAULT.wrapping_neg();
        }
        // Reserved bits in MXCSR must be zero.
        if mxcsr[0] & !unsafe { mxcsr_feature_mask } != 0 {
            return EINVAL.wrapping_neg();
        }
        // SSE and YMM require MXCSR even when FP is not in use.
        if hdr.xfeatures & (XFEATURE_MASK_FP!() as u64) == 0 {
            unsafe {
                (*xsave).i387.mxcsr = mxcsr[0];
                (*xsave).i387.mxcsr_mask = mxcsr[1];
            }
        }
    }
    for i in 0..XFEATURE_MAX as i32 {
        mask = BIT_ULL!(i);
        if hdr.xfeatures & mask != 0 {
            let dst: *mut () = __raw_xsave_addr(xsave, i);
            offset = unsafe { xstate_offsets.0[i as usize] };
            size = unsafe { xstate_sizes.0[i as usize] };
            if copy_from_buffer(dst, offset, size, kbuf, ubuf) != 0 {
                return EFAULT.wrapping_neg();
            }
        }
    }
    if hdr.xfeatures & (XFEATURE_MASK_PKRU!() as u64) != 0 {
        let mut xpkru: *mut pkru_state = core::ptr::null_mut();
        xpkru = __raw_xsave_addr(xsave, XFEATURE_PKRU as i32) as *mut pkru_state;
        unsafe {
            *pkru = (*xpkru).pkru;
        }
    } else {
        // KVM may pass NULL here to indicate that it does not need
        // PKRU updated.
        if !::slate_support::opaque_is_null(pkru) {
            unsafe {
                *pkru = 0;
            }
        }
    }
    // The state that came in from userspace was user-state only.
    // Mask all the user states out of 'xfeatures':
    unsafe {
        (*xsave).header.xfeatures &= XFEATURE_MASK_SUPERVISOR_ALL!() as u64;
    }
    // Add back in the features that came in from userspace:
    unsafe {
        (*xsave).header.xfeatures |= hdr.xfeatures;
    }
    0
}

/// Convert from a ptrace standard-format kernel buffer to kernel XSAVE[S]
/// format and copy to the target thread. Used by ptrace and KVM.
#[unsafe(no_mangle)]
extern "C" fn copy_uabi_from_kernel_to_xstate(
    fpstate: *mut fpstate,
    kbuf: *const (),
    pkru: *mut u32,
) -> i32 {
    copy_uabi_to_xstate(fpstate, kbuf, core::ptr::null::<()>(), pkru)
}

/// Convert from a sigreturn standard-format user-space buffer to kernel
/// XSAVE[S] format and copy to the target thread. This is called from the
/// sigreturn() and rt_sigreturn() system calls.
#[unsafe(no_mangle)]
extern "C" fn copy_sigframe_from_user_to_xstate(
    tsk: *mut task_struct,
    ubuf: *const (),
) -> i32 {
    unsafe {
        copy_uabi_to_xstate(
            (*x86_task_fpu(tsk)).fpstate,
            core::ptr::null::<()>(),
            ubuf,
            core::ptr::addr_of_mut!((*tsk).thread.pkru),
        )
    }
}

fn validate_independent_components(mask: u64) -> bool {
    let mut xchk: u64 = 0;
    let mut __v0: i64;
    let __ret_warn_on: i32 = !__static_cpu_has__const4(
        10i32.wrapping_mul(32i32).wrapping_add(3) as u16,
    ) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "613: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 613b - ., 3; .popsection\n# {0}",
                const 613i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_validate_independent_components_1,
                sym __slate_asm_string_validate_independent_components_2,
                const 1419i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "614: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 614b - ., 4; .popsection\n# {0}",
                const 614i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return false;
    }
    xchk = !xfeatures_mask_independent();
    let mut __v3: i64;
    let __ret_warn_on: i32 = (mask == 0 || mask & xchk != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "615: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 615b - ., 3; .popsection\n# {0}",
                const 615i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_validate_independent_components_4,
                sym __slate_asm_string_validate_independent_components_5,
                const 1424i32,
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
    __v3 = (__ret_warn_on != 0) as i64;
    if __v3 != 0 {
        return false;
    }
    true
}

/// xsaves - Save selected components to a kernel xstate buffer
/// @xstate:	Pointer to the buffer
/// @mask:	Feature mask to select the components to save
///
/// The @xstate buffer must be 64 byte aligned and correctly initialized as
/// XSAVES does not write the full xstate header. Before first use the
/// buffer should be zeroed otherwise a consecutive XRSTORS from that buffer
/// can #GP.
///
/// The feature mask must be a subset of the independent features.
#[unsafe(no_mangle)]
extern "C" fn xsaves(xstate: *mut xregs_state, mask: u64) {
    let mut err: i32 = 0;
    if !validate_independent_components(mask) {
        return;
    }
    unsafe {
        core::arch::asm!(
            "1:xsaves64 ({0:r})\n\txor %eax, %eax\n2:\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long (2b) - .\n .long 15 \n .popsection\n",
            in(reg) xstate,
            lateout("ax") err,
            in("ax") mask as u32,
            in("dx") (mask >> 32i32) as u32,
            options(nostack, att_syntax),
        );
    }
    let __ret_warn_on: i32 = (err != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "617: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 617b - ., 3; .popsection\n# {0}",
                const 617i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_xsaves_0,
                sym __slate_asm_string_xsaves_1,
                const 1450i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "618: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 618b - ., 4; .popsection\n# {0}",
                const 618i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
}

/// xrstors - Restore selected components from a kernel xstate buffer
/// @xstate:	Pointer to the buffer
/// @mask:	Feature mask to select the components to restore
///
/// The @xstate buffer must be 64 byte aligned and correctly initialized
/// otherwise XRSTORS from that buffer can #GP.
///
/// Proper usage is to restore the state which was saved with
/// xsaves() into @xstate.
///
/// The feature mask must be a subset of the independent features.
#[unsafe(no_mangle)]
extern "C" fn xrstors(xstate: *mut xregs_state, mask: u64) {
    let mut err: i32 = 0;
    if !validate_independent_components(mask) {
        return;
    }
    unsafe {
        core::arch::asm!(
            "1:xrstors64 ({0:r})\n\txor %eax, %eax\n2:\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long (2b) - .\n .long 15 \n .popsection\n",
            in(reg) xstate,
            lateout("ax") err,
            in("ax") mask as u32,
            in("dx") (mask >> 32i32) as u32,
            options(nostack, att_syntax),
        );
    }
    let __ret_warn_on: i32 = (err != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "619: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 619b - ., 3; .popsection\n# {0}",
                const 619i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_xrstors_0,
                sym __slate_asm_string_xrstors_1,
                const 1474i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "620: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 620b - ., 4; .popsection\n# {0}",
                const 620i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
}

/// Ensure that a subsequent XSAVE* or XRSTOR* instruction with RFBM=@mask
/// can safely operate on the @fpstate buffer.
fn xstate_op_valid(fpstate: *mut fpstate, mut mask: u64, rstor: bool) -> bool {
    let mut __v0: u64;
    __this_cpu_preempt_check(c"read".as_ptr() as *const u8);
    let mut __v1: u64;
    let mut pscr_ret__: u64 = 0;
    __verify_pcpu_ptr__4!();
    match (const { core::mem::size_of::<u64>() }) as u64 {
        1 => {
            let mut __v2: u64;
            let mut pfo_val__: u8 = 0;
            {
                let __t0: u32;
                unsafe {
                    core::arch::asm!(
                        "movb %gs:{1}(%rip), {0:l}",
                        lateout(reg) __t0,
                        sym xfd_state,
                        options(pure, readonly, nostack, att_syntax),
                    );
                }
                pfo_val__ = __t0 as u8;
            }
            __v2 = pfo_val__ as u64;
            pscr_ret__ = __v2;
        }
        2 => {
            let mut __v4: u64;
            let mut pfo_val__: u16 = 0;
            unsafe {
                core::arch::asm!(
                    "movw %gs:{1}(%rip), {0:x}",
                    lateout(reg) pfo_val__,
                    sym xfd_state,
                    options(pure, readonly, nostack, att_syntax),
                );
            }
            __v4 = pfo_val__ as u64;
            pscr_ret__ = __v4;
        }
        4 => {
            let mut __v5: u64;
            let mut pfo_val__: u32 = 0;
            unsafe {
                core::arch::asm!(
                    "movl %gs:{1}(%rip), {0:e}",
                    lateout(reg) pfo_val__,
                    sym xfd_state,
                    options(pure, readonly, nostack, att_syntax),
                );
            }
            __v5 = pfo_val__ as u64;
            pscr_ret__ = __v5;
        }
        8 => {
            let mut __v6: u64;
            let mut pfo_val__: u64 = 0;
            unsafe {
                core::arch::asm!(
                    "movq %gs:{1}(%rip), {0:r}",
                    lateout(reg) pfo_val__,
                    sym xfd_state,
                    options(pure, readonly, nostack, att_syntax),
                );
            }
            __v6 = (pfo_val__ as u64) as u64;
            pscr_ret__ = __v6;
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    __v1 = pscr_ret__;
    __v0 = __v1;
    let xfd: u64 = __v0;
    if (unsafe { (*fpstate).xfd }) == xfd {
        return true;
    }
    // The XFD MSR does not match fpstate->xfd. That's invalid when
    // the passed in fpstate is current's fpstate.
    if unsafe { (*fpstate).xfd == (*(*x86_task_fpu(get_current())).fpstate).xfd } {
        return false;
    }
    // XRSTOR(S) from init_fpstate are always correct as it will just
    // bring all components into init state and not read from the
    // buffer. XSAVE(S) raises #PF after init.
    if fpstate == core::ptr::addr_of_mut!(init_fpstate) {
        return rstor;
    }
    // XSAVE(S): clone(), fpu_swap_kvm_fpstate()
    // XRSTORS(S): fpu_swap_kvm_fpstate()
    // No XSAVE/XRSTOR instructions (except XSAVE itself) touch
    // the buffer area for XFD-disabled state components.
    mask &= !xfd;
    // Remove features which are valid in fpstate. They
    // have space allocated in fpstate.
    mask &= !unsafe { (*fpstate).xfeatures };
    // Any remaining state components in 'mask' might be written
    // by XSAVE/XRSTOR. Fail validation it found.
    mask == 0
}

#[unsafe(no_mangle)]
extern "C" fn xfd_validate_state(fpstate: *mut fpstate, mask: u64, rstor: bool) {
    let __ret_warn_on: i32 = !xstate_op_valid(fpstate, mask, rstor) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "621: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 621b - ., 3; .popsection\n# {0}",
                const 621i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_xfd_validate_state_0,
                sym __slate_asm_string_xfd_validate_state_1,
                const 1543i32,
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
    (__ret_warn_on != 0) as i64;
}

#[unsafe(link_section = ".init.text")]
extern "C" fn xfd_update_static_branch() -> i32 {
    // If init_fpstate.xfd has bits set then dynamic features are
    // available and the dynamic sizing must be enabled.
    if (unsafe { init_fpstate.xfd }) != 0 {
        static_branch_enable!(core::ptr::addr_of_mut!(__fpu_state_size_dynamic));
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_xfd_update_static_branch_624: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(xfd_update_static_branch),
    )
};

#[unsafe(no_mangle)]
extern "C" fn fpstate_free(fpu: *mut fpu) {
    if !::slate_support::opaque_is_null(unsafe { (*fpu).fpstate })
        && unsafe { (*fpu).fpstate != core::ptr::addr_of_mut!((*fpu).__fpstate) } {
        unsafe { vfree((*fpu).fpstate as *const ()) };
    }
}

/// fpstate_realloc - Reallocate struct fpstate for the requested new features
///
/// @xfeatures:	A bitmap of xstate features which extend the enabled features
/// 		of that task
/// @ksize:	The required size for the kernel buffer
/// @usize:	The required size for user space buffers
/// @guest_fpu:	Pointer to a guest FPU container. NULL for host allocations
///
/// Note vs. vmalloc(): If the task with a vzalloc()-allocated buffer
/// terminates quickly, vfree()-induced IPIs may be a concern, but tasks
/// with large states are likely to live longer.
///
/// Returns: 0 on success, -ENOMEM on allocation error.
fn fpstate_realloc(
    xfeatures: u64,
    ksize: u32,
    usize: u32,
    guest_fpu: *mut fpu_guest,
) -> i32 {
    let fpu: *mut fpu = unsafe { x86_task_fpu(get_current()) };
    let mut curfps: *mut fpstate = core::ptr::null_mut();
    let mut newfps: *mut fpstate = core::ptr::null_mut::<fpstate>();
    let mut fpsize: u32 = 0;
    let mut in_use: bool = false;
    fpsize = (ksize as u64).wrapping_add(ALIGN!(64u64, 64i32)) as u32;
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = unsafe { vzalloc_noprof(fpsize as u64) };
        alloc_tag_restore!();
    } else {
        _res = unsafe { vzalloc_noprof(fpsize as u64) };
    }
    __v1 = _res;
    __v0 = __v1;
    newfps = __v0 as *mut fpstate;
    if ::slate_support::opaque_is_null(newfps) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*newfps).size = ksize;
        (*newfps).user_size = usize;
    }
    unsafe { (*newfps).__slate_bits_0.__set_is_valloc(1u32) };
    // When a guest FPU is supplied, use @guest_fpu->fpstate
    // as reference independent whether it is in use or not.
    curfps = unsafe {
        if !::slate_support::opaque_is_null(guest_fpu) {
            (*guest_fpu).fpstate
        } else {
            (*fpu).fpstate
        }
    };
    // Determine whether @curfps is the active fpstate
    in_use = (unsafe { (*fpu).fpstate }) == curfps;
    if !::slate_support::opaque_is_null(guest_fpu) {
        unsafe { (*newfps).__slate_bits_0.__set_is_guest(1u32) };
        unsafe {
            (*newfps).__slate_bits_0
                .__set_is_confidential((*curfps).__slate_bits_0.__get_is_confidential())
        };
        unsafe {
            (*newfps).__slate_bits_0
                .__set_in_use((*curfps).__slate_bits_0.__get_in_use())
        };
        unsafe {
            (*guest_fpu).xfeatures |= xfeatures;
            (*guest_fpu).uabi_size = usize;
        }
    }
    fpregs_lock();
    // If @curfps is in use, ensure that the current state is in the
    // registers before swapping fpstate as that might invalidate it
    // due to layout changes.
    if in_use && test_thread_flag!(TIF_NEED_FPU_LOAD) != 0 {
        fpregs_restore_userregs();
    }
    unsafe {
        (*newfps).xfeatures = (*curfps).xfeatures | xfeatures;
        (*newfps).user_xfeatures = (*curfps).user_xfeatures | xfeatures;
        (*newfps).xfd = (*curfps).xfd & !xfeatures;
    }
    // Do the final updates within the locked region
    unsafe {
        xstate_init_xcomp_bv(
            core::ptr::addr_of_mut!((*newfps).regs.xsave),
            (*newfps).xfeatures,
        )
    };
    if !::slate_support::opaque_is_null(guest_fpu) {
        unsafe {
            (*guest_fpu).fpstate = newfps;
        }
        // If curfps is active, update the FPU fpstate pointer
        if in_use {
            unsafe {
                (*fpu).fpstate = newfps;
            }
        }
    } else {
        unsafe {
            (*fpu).fpstate = newfps;
        }
    }
    if in_use {
        xfd_update_state(unsafe { (*fpu).fpstate });
    }
    fpregs_unlock();
    // Only free valloc'ed state
    if !::slate_support::opaque_is_null(curfps)
        && (unsafe { (*curfps).__slate_bits_0.__get_is_valloc() as i32 }) != 0 {
        unsafe { vfree(curfps as *const ()) };
    }
    0
}

fn validate_sigaltstack(usize: u32) -> i32 {
    let mut thread: *mut task_struct = core::ptr::null_mut();
    let leader: *mut task_struct = unsafe { (*get_current()).group_leader };
    let mut framesize: u64 = unsafe { get_sigframe_size() };
    unsafe {
        lockdep_assert_held!(
            core::ptr::addr_of_mut!((*(*get_current()).sighand).siglock)
        );
    }
    // get_sigframe_size() is based on fpu_user_cfg.max_size
    framesize = framesize.wrapping_sub(unsafe { fpu_user_cfg.max_size as u64 });
    framesize = framesize.wrapping_add(usize as u64);
    let mut __v0: *mut task_struct;
    let mut __v1: *mut list_head;
    if !(((const { core::mem::size_of::<*mut list_head>() }) as u64)
        == ((const { core::mem::size_of::<u8>() }) as u64)
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i16>() }) as u64)
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i32>() }) as u64)
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_625() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*(*leader).signal).thread_head)).next)
                as *const *mut list_head,
        )
    };
    __v0 = unsafe {
        (((__v1 as *mut ()) as *const u8).wrapping_offset(-(offsetof__20!() as isize))
            as *mut ()) as *mut task_struct
    };
    thread = __v0;
    while unsafe {
        core::ptr::addr_of_mut!((*thread).thread_node)
            != core::ptr::addr_of_mut!((*(*leader).signal).thread_head)
    } {
        if (unsafe { (*thread).sas_ss_size }) != 0
            && (unsafe { (*thread).sas_ss_size }) < framesize {
            return ENOSPC.wrapping_neg();
        }
        let mut __v3: *mut task_struct;
        let mut __v4: *mut list_head;
        if !(((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_626() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v4 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*thread).thread_node.next)
                    as *const *mut list_head,
            )
        };
        __v3 = unsafe {
            (((__v4 as *mut ()) as *const u8)
                .wrapping_offset(-(offsetof__20!() as isize)) as *mut ())
                as *mut task_struct
        };
        thread = __v3;
    }
    0
}

fn __xstate_request_perm(permitted: u64, requested: u64, guest: bool) -> i32 {
    // This deliberately does not exclude !XSAVES as we still might
    // decide to optionally context switch XCR0 or talk the silicon
    // vendors into extending XFD for the pre AMX states, especially
    // AVX512.
    let compacted: bool = __static_cpu_has__const8(
        7i32.wrapping_mul(32i32).wrapping_add(10) as u16,
    );
    let fpu: *mut fpu = unsafe { x86_task_fpu((*get_current()).group_leader) };
    let mut perm: *mut fpu_state_perm = core::ptr::null_mut();
    let mut ksize: u32 = 0;
    let mut usize: u32 = 0;
    let mut mask: u64 = 0;
    let mut ret: i32 = 0;
    // Check whether fully enabled
    if permitted & requested == requested {
        return 0;
    }
    // Calculate the resulting kernel state size.  Note, @permitted also
    // contains supervisor xfeatures even though supervisor are always
    // permitted for kernel and guest FPUs, and never permitted for user
    // FPUs.
    mask = permitted | requested;
    ksize = xstate_calculate_size(mask, compacted);
    // Calculate the resulting user state size.  Take care not to clobber
    // the supervisor xfeatures in the new mask!
    usize = xstate_calculate_size(
        mask & (XFEATURE_MASK_USER_SUPPORTED!() as u64),
        false,
    );
    if !guest {
        ret = validate_sigaltstack(usize);
        if ret != 0 {
            return ret;
        }
    }
    perm = unsafe {
        if guest {
            core::ptr::addr_of_mut!((*fpu).guest_perm)
        } else {
            core::ptr::addr_of_mut!((*fpu).perm)
        }
    };
    // Pairs with the READ_ONCE() in xstate_get_group_perm()
    unsafe {
        __WRITE_ONCE__11!((*perm).__state_perm, mask);
    }
    // Protected by sighand lock
    unsafe {
        (*perm).__state_size = ksize;
        (*perm).__user_state_size = usize;
    }
    ret
}

/// Permissions array to map facilities with more than one component
static xstate_prctl_req: __SlateAlign16<[u64; 20]> = __SlateAlign16(
    {
        let mut __t0: [u64; 20] = unsafe { core::mem::zeroed() };
        __t0[18] = (1i32 << (XFEATURE_XTILE_DATA as i32)) as u64;
        __t0
    },
);

fn xstate_request_perm(mut idx: u64, guest: bool) -> i32 {
    let mut permitted: u64 = 0;
    let mut requested: u64 = 0;
    let mut ret: i32 = 0;
    if idx >= (XFEATURE_MAX as u64) {
        return EINVAL.wrapping_neg();
    }
    // Look up the facility mask which can require more than
    // one xstate component.
    let mut __v0: u64;
    let _i: u64 = idx;
    let _s: u64 = ((core::mem::size_of::<[u64; 20]>() as u64)
            / (core::mem::size_of::<u64>() as u64))
        .wrapping_add(
            (core::mem::size_of::<__SlateRecord_xstate_c_1735_2>() as i32) as u64,
        );
    let mut __v1: u64;
    let __idx: u64 = _i;
    let __sz: u64 = _s;
    let mut __mask: u64 = 0;
    unsafe {
        core::arch::asm!(
            "cmp {1:r},{2:r}; sbb {0:r},{0:r}",
            lateout(reg) __mask,
            in(reg) __sz,
            in(reg) __idx,
            options(nostack, att_syntax),
        );
    }
    __v1 = __mask;
    let _mask: u64 = __v1;
    __v0 = (_i & _mask) as u64;
    idx = __v0;
    requested = xstate_prctl_req.0[idx as usize];
    if requested == 0 {
        return EOPNOTSUPP.wrapping_neg();
    }
    if (unsafe { fpu_user_cfg.max_features }) & requested != requested {
        return EOPNOTSUPP.wrapping_neg();
    }
    // Lockless quick check
    permitted = xstate_get_group_perm(guest);
    if permitted & requested == requested {
        return 0;
    }
    // Protect against concurrent modifications
    spin_lock_irq(
        unsafe { core::ptr::addr_of_mut!((*(*get_current()).sighand).siglock) },
    );
    permitted = xstate_get_group_perm(guest);
    // First vCPU allocation locks the permissions.
    if guest && permitted & FPU_GUEST_PERM_LOCKED!() != 0 {
        ret = EBUSY.wrapping_neg();
    } else {
        ret = __xstate_request_perm(permitted, requested, guest);
    }
    spin_unlock_irq(
        unsafe { core::ptr::addr_of_mut!((*(*get_current()).sighand).siglock) },
    );
    ret
}

#[unsafe(no_mangle)]
extern "C" fn __xfd_enable_feature(xfd_err: u64, guest_fpu: *mut fpu_guest) -> i32 {
    let xfd_event: u64 = xfd_err & (XFEATURE_MASK_USER_DYNAMIC!() as u64);
    let mut perm: *mut fpu_state_perm = core::ptr::null_mut();
    let mut ksize: u32 = 0;
    let mut usize: u32 = 0;
    let mut fpu: *mut fpu = core::ptr::null_mut();
    if xfd_event == 0 {
        if ::slate_support::opaque_is_null(guest_fpu) {
            let __ret_do_once: bool = true;
            let mut __v0: i64;
            let __ret_cond: bool = __ret_do_once;
            let mut __ret_once: bool = false;
            if unlikely__2!(__ret_cond) != 0
                && unlikely__2!(!unsafe { __already_done }) != 0 {
                unsafe {
                    __already_done = true;
                }
                __ret_once = true;
            }
            __v0 = __ret_once as i64;
            if __v0 != 0 {
                printk_index_wrap!(
                    c"\x013XFD: Invalid xfd error: %016llx\n".as_ptr() as *mut u8,
                    xfd_err
                );
            }
            __ret_do_once as i64;
        }
        return 0;
    }
    // Protect against concurrent modifications
    spin_lock_irq(
        unsafe { core::ptr::addr_of_mut!((*(*get_current()).sighand).siglock) },
    );
    // If not permitted let it die
    if xstate_get_group_perm(!::slate_support::opaque_is_null(guest_fpu)) & xfd_event
        != xfd_event {
        spin_unlock_irq(
            unsafe { core::ptr::addr_of_mut!((*(*get_current()).sighand).siglock) },
        );
        return EPERM.wrapping_neg();
    }
    fpu = unsafe { x86_task_fpu((*get_current()).group_leader) };
    perm = unsafe {
        if !::slate_support::opaque_is_null(guest_fpu) {
            core::ptr::addr_of_mut!((*fpu).guest_perm)
        } else {
            core::ptr::addr_of_mut!((*fpu).perm)
        }
    };
    ksize = unsafe { (*perm).__state_size };
    usize = unsafe { (*perm).__user_state_size };
    // The feature is permitted. State size is sufficient.  Dropping
    // the lock is safe here even if more features are added from
    // another task, the retrieved buffer sizes are valid for the
    // currently requested feature(s).
    spin_unlock_irq(
        unsafe { core::ptr::addr_of_mut!((*(*get_current()).sighand).siglock) },
    );
    // Try to allocate a new fpstate. If that fails there is no way
    // out.
    if fpstate_realloc(xfd_event, ksize, usize, guest_fpu) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

#[unsafe(link_section = ".data..once")]
static mut __already_done: bool = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
extern "C" fn xfd_enable_feature(xfd_err: u64) -> i32 {
    __xfd_enable_feature(xfd_err, core::ptr::null_mut::<fpu_guest>())
}

#[unsafe(no_mangle)]
extern "C" fn xstate_get_guest_group_perm() -> u64 {
    xstate_get_group_perm(true)
}

/// fpu_xstate_prctl - xstate permission operations
/// @option:	A subfunction of arch_prctl()
/// @arg2:	option argument
/// Return:	0 if successful; otherwise, an error code
///
/// Option arguments:
///
/// ARCH_GET_XCOMP_SUPP: Pointer to user space u64 to store the info
/// ARCH_GET_XCOMP_PERM: Pointer to user space u64 to store the info
/// ARCH_REQ_XCOMP_PERM: Facility number requested
///
/// For facilities which require more than one XSTATE component, the request
/// must be the highest state component number related to that facility,
/// e.g. for AMX which requires XFEATURE_XTILE_CFG(17) and
/// XFEATURE_XTILE_DATA(18) this would be XFEATURE_XTILE_DATA(18).
#[unsafe(no_mangle)]
extern "C" fn fpu_xstate_prctl(option: i32, arg2: u64) -> i64 {
    let uptr: *mut u64 = arg2 as *mut u64;
    let mut permitted: u64 = 0;
    let mut supported: u64 = 0;
    let idx: u64 = arg2;
    let mut guest: bool = false;
    match option {
        0x1021 => {
            supported = unsafe {
                fpu_user_cfg.max_features | fpu_user_cfg.legacy_features
            };
            let mut __v0: i64;
            might_fault();
            let mut __v1: i64;
            let mut __ret_pu: i32 = 0;
            let mut __ptr_pu: *mut () = core::ptr::null_mut();
            let mut __val_pu: u64 = 0;
            let mut __x: u64 = supported;
            let __ptr: *mut u64 = uptr;
            __chk_user_ptr!();
            __ptr_pu = __ptr as *mut ();
            __val_pu = __x;
            {
                let __t1: u64;
                unsafe {
                    core::arch::asm!(
                        "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                        const 8u64,
                        out(reg) _,
                        inlateout("cx") __ptr_pu as u64 => __t1,
                        in("ax") __val_pu,
                        options(att_syntax),
                    );
                }
                __ret_pu = __t1 as i32;
            }
            instrument_put_user!(__x, __ptr);
            __v1 = __ret_pu as i64;
            __v0 = __v1;
            return __v0;
        }
        0x1022 => {
            permitted = xstate_get_host_group_perm();
            // Lockless snapshot as it can also change right after the
            // dropping the lock.
            permitted &= XFEATURE_MASK_USER_SUPPORTED!() as u64;
            let mut __v2: i64;
            might_fault();
            let mut __v3: i64;
            let mut __ret_pu: i32 = 0;
            let mut __ptr_pu: *mut () = core::ptr::null_mut();
            let mut __val_pu: u64 = 0;
            let mut __x: u64 = permitted;
            let __ptr: *mut u64 = uptr;
            __chk_user_ptr!();
            __ptr_pu = __ptr as *mut ();
            __val_pu = __x;
            {
                let __t2: u64;
                unsafe {
                    core::arch::asm!(
                        "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                        const 8u64,
                        out(reg) _,
                        inlateout("cx") __ptr_pu as u64 => __t2,
                        in("ax") __val_pu,
                        options(att_syntax),
                    );
                }
                __ret_pu = __t2 as i32;
            }
            instrument_put_user!(__x, __ptr);
            __v3 = __ret_pu as i64;
            __v2 = __v3;
            return __v2;
        }
        0x1024 => {
            permitted = xstate_get_guest_group_perm();
            permitted &= XFEATURE_MASK_USER_SUPPORTED!() as u64;
            let mut __v4: i64;
            might_fault();
            let mut __v5: i64;
            let mut __ret_pu: i32 = 0;
            let mut __ptr_pu: *mut () = core::ptr::null_mut();
            let mut __val_pu: u64 = 0;
            let mut __x: u64 = permitted;
            let __ptr: *mut u64 = uptr;
            __chk_user_ptr!();
            __ptr_pu = __ptr as *mut ();
            __val_pu = __x;
            {
                let __t3: u64;
                unsafe {
                    core::arch::asm!(
                        "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                        const 8u64,
                        out(reg) _,
                        inlateout("cx") __ptr_pu as u64 => __t3,
                        in("ax") __val_pu,
                        options(att_syntax),
                    );
                }
                __ret_pu = __t3 as i32;
            }
            instrument_put_user!(__x, __ptr);
            __v5 = __ret_pu as i64;
            __v4 = __v5;
            return __v4;
        }
        0x1025 => {
            guest = true;
            return xstate_request_perm(idx, guest) as i64;
        }
        0x1023 => {
            return xstate_request_perm(idx, guest) as i64;
        }
        _ => {
            return EINVAL.wrapping_neg() as i64;
        }
    }
    unsafe { core::mem::zeroed() }
}

// Report the amount of time elapsed in millisecond since last AVX512
// use in the task. Report -1 if no AVX-512 usage.
fn avx512_status(m: *mut seq_file, task: *mut task_struct) {
    let mut timestamp: u64 = 0;
    let mut delta: i64 = -1;
    // AVX-512 usage is not tracked for kernel threads. Don't report anything.
    if (unsafe { (*task).flags }) & ((PF_KTHREAD | PF_USER_WORKER) as u32) != 0 {
        return;
    }
    let mut __v0: u64;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_630() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*x86_task_fpu(task)).avx512_timestamp) as *const u64,
        )
    };
    timestamp = __v0;
    if timestamp != 0 {
        delta = unsafe {
            core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                .wrapping_sub(timestamp) as i64
        };
        // Cap to LONG_MAX if time difference > LONG_MAX
        if delta < 0 {
            delta = LONG_MAX;
        }
        delta = jiffies_to_msecs(delta as u64) as i64;
    }
    unsafe {
        seq_put_decimal_ll(m, c"AVX512_elapsed_ms:\t".as_ptr() as *const u8, delta)
    };
    unsafe { seq_putc(m, b'\n') };
}

/// Report architecture specific information
#[unsafe(no_mangle)]
extern "C" fn proc_pid_arch_status(
    m: *mut seq_file,
    ns: *mut pid_namespace,
    pid: *mut pid,
    task: *mut task_struct,
) -> i32 {
    // Report AVX512 state if the processor and build option supported.
    if __static_cpu_has__const5(9i32.wrapping_mul(32i32).wrapping_add(16) as u16) {
        avx512_status(m, task);
    }
    0
}

static owner_name: &core::ffi::CStr = c"LINUX";

/// Dump type, size, offset and flag values for every xfeature that is present.
fn dump_xsave_layout_desc(cprm: *mut coredump_params) -> i32 {
    let mut num_records: i32 = 0;
    let mut i: i32 = 0;
    i = XFEATURE_YMM as i32;
    loop {
        i = find_next_bit(
            unsafe {
                (core::ptr::addr_of_mut!(fpu_user_cfg.max_features) as *mut u64)
                    as *const u64
            },
            8u64.wrapping_mul(core::mem::size_of::<u64>() as u64),
            i as u64,
        ) as i32;
        if (i as u64) >= 8u64.wrapping_mul(core::mem::size_of::<u64>() as u64) {
            break;
        }
        let mut xc: x86_xfeat_component = unsafe {
            x86_xfeat_component {
                r#type: i as u32,
                size: xstate_sizes.0[i as usize],
                offset: xstate_offsets.0[i as usize],
                flags: 0,
            }
        }; // reserved for future use
        if (unsafe {
            dump_emit(
                cprm,
                core::ptr::addr_of_mut!(xc) as *const (),
                core::mem::size_of::<x86_xfeat_component>() as i32,
            )
        }) == 0 {
            return -1;
        }
        num_records = num_records.wrapping_add(1);
        i = i.wrapping_add(1);
    }
    num_records
}

fn get_xsave_desc_size() -> u32 {
    let mut cnt: u32 = 0;
    let mut i: u32 = 0;
    i = XFEATURE_YMM;
    loop {
        i = find_next_bit(
            unsafe {
                (core::ptr::addr_of_mut!(fpu_user_cfg.max_features) as *mut u64)
                    as *const u64
            },
            8u64.wrapping_mul(core::mem::size_of::<u64>() as u64),
            i as u64,
        ) as u32;
        if (i as u64) >= 8u64.wrapping_mul(core::mem::size_of::<u64>() as u64) {
            break;
        }
        cnt = cnt.wrapping_add(1);
        i = i.wrapping_add(1);
    }
    (cnt as u64).wrapping_mul(core::mem::size_of::<x86_xfeat_component>() as u64) as u32
}

#[unsafe(no_mangle)]
extern "C" fn elf_coredump_extra_notes_write(cprm: *mut coredump_params) -> i32 {
    let mut num_records: i32 = 0;
    let mut en: elf64_note = elf64_note::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(en) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    if (unsafe { fpu_user_cfg.max_features }) == 0 {
        return 0;
    }
    en.n_namesz = core::mem::size_of::<[u8; 6]>() as u32;
    en.n_descsz = get_xsave_desc_size();
    en.n_type = NT_X86_XSAVE_LAYOUT as u32;
    if (unsafe {
        dump_emit(
            cprm,
            core::ptr::addr_of_mut!(en) as *const (),
            core::mem::size_of::<elf64_note>() as i32,
        )
    }) == 0 {
        return 1;
    }
    if (unsafe { dump_emit(cprm, owner_name.as_ptr() as *const (), en.n_namesz as i32) })
        == 0 {
        return 1;
    }
    if (unsafe { dump_align(cprm, 4i32) }) == 0 {
        return 1;
    }
    num_records = dump_xsave_layout_desc(cprm);
    if num_records < 0 {
        return 1;
    }
    // Total size should be equal to the number of records
    if (core::mem::size_of::<x86_xfeat_component>() as u64)
        .wrapping_mul(num_records as u64) != (en.n_descsz as u64) {
        return 1;
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn elf_coredump_extra_notes_size() -> i32 {
    let mut size: i32 = 0;
    if (unsafe { fpu_user_cfg.max_features }) == 0 {
        return 0;
    }
    // .note header
    size = core::mem::size_of::<elf64_note>() as i32;
    //  Name plus alignment to 4 bytes
    size = (size as u64)
        .wrapping_add(roundup__2!(core::mem::size_of::<[u8; 6]>() as u64, 4i32)) as i32;
    size = (size as u32).wrapping_add(get_xsave_desc_size()) as i32;
    size
}

static __slate_asm_string___raw_xsave_addr_1: [u8; 1] = *b"\0";

static __slate_asm_string___raw_xsave_addr_2: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string___raw_xsave_addr_4: [u8; 1] = *b"\0";

static __slate_asm_string___raw_xsave_addr_5: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_arch_set_user_pkey_access_1: [u8; 1] = *b"\0";

static __slate_asm_string_arch_set_user_pkey_access_2: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_copy_size_1: [u8; 1] = *b"\0";

static __slate_asm_string_check_copy_size_2: [u8; 55] = *b"/home/takashi/c-corpus/linux/include/linux/ucopysize.h\0";

static __slate_asm_string_check_xstate_against_struct_10: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_11: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_16: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_17: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_22: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_23: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_28: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_29: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_34: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_35: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_4: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_40: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_41: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_46: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_47: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_5: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_52: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_53: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_58: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_59: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_64: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_65: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_70: [u8; 47] = *b"[%s]: struct is %zu bytes, cpu state %d bytes\n\0";

static __slate_asm_string_check_xstate_against_struct_71: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_check_xstate_against_struct_75: [u8; 56] = *b"XSAVE consistency problem: No structure for xstate: %d\n\0";

static __slate_asm_string_check_xstate_against_struct_76: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_fpregs_restore_userregs_8: [u8; 1] = *b"\0";

static __slate_asm_string_fpregs_restore_userregs_9: [u8; 59] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/context.h\0";

static __slate_asm_string_fpu__init_system_xstate_10: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_fpu__init_system_xstate_5: [u8; 1] = *b"\0";

static __slate_asm_string_fpu__init_system_xstate_6: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_fpu__init_system_xstate_9: [u8; 1] = *b"\0";

static __slate_asm_string_get_xsave_addr_1: [u8; 1] = *b"\0";

static __slate_asm_string_get_xsave_addr_2: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_get_xsave_addr_user_1: [u8; 1] = *b"\0";

static __slate_asm_string_get_xsave_addr_user_2: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_os_xrstor_booting_0: [u8; 1] = *b"\0";

static __slate_asm_string_os_xrstor_booting_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_paranoid_xstate_size_valid_10: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_paranoid_xstate_size_valid_3: [u8; 81] = *b"XSAVE consistency problem: Got supervisor feature %d, but XSAVES not advertised\n\0";

static __slate_asm_string_paranoid_xstate_size_valid_4: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_paranoid_xstate_size_valid_9: [u8; 54] = *b"XSAVE consistency problem: size %u != kernel_size %u\n\0";

static __slate_asm_string_validate_independent_components_1: [u8; 1] = *b"\0";

static __slate_asm_string_validate_independent_components_2: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_validate_independent_components_4: [u8; 1] = *b"\0";

static __slate_asm_string_validate_independent_components_5: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_xfd_validate_state_0: [u8; 1] = *b"\0";

static __slate_asm_string_xfd_validate_state_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_xfeature_size_0: [u8; 1] = *b"\0";

static __slate_asm_string_xfeature_size_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_xfeature_size_2: [u8; 1] = *b"\0";

static __slate_asm_string_xfeature_size_3: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_xrstors_0: [u8; 1] = *b"\0";

static __slate_asm_string_xrstors_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";

static __slate_asm_string_xsaves_0: [u8; 1] = *b"\0";

static __slate_asm_string_xsaves_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/arch/x86/kernel/fpu/xstate.c\0";
