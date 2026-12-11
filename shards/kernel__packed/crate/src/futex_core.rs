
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
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! Fast Userspace Mutexes (which I call "Futexes!").
//! (C) Rusty Russell, IBM 2002
//!
//! Generalized futexes, futex requeueing, misc fixes by Ingo Molnar
//! (C) Copyright 2003 Red Hat Inc, All Rights Reserved
//!
//! Removed page pinning, fix privately mapped COW pages and other cleanups
//! (C) Copyright 2003, 2004 Jamie Lokier
//!
//! Robust futex support started by Ingo Molnar
//! (C) Copyright 2006 Red Hat Inc, All Rights Reserved
//! Thanks to Thomas Gleixner for suggestions, analysis and fixes.
//!
//! PI-futex support started by Ingo Molnar and Thomas Gleixner
//! Copyright (C) 2006 Red Hat, Inc., Ingo Molnar <mingo@redhat.com>
//! Copyright (C) 2006 Timesys Corp., Thomas Gleixner <tglx@timesys.com>
//!
//! PRIVATE futexes by Eric Dumazet
//! Copyright (C) 2007 Eric Dumazet <dada1@cosmosbay.com>
//!
//! Requeue-PI support by Darren Hart <dvhltc@us.ibm.com>
//! Copyright (C) IBM Corporation, 2009
//! Thanks to Thomas Gleixner for conceptual design and careful reviews.
//!
//! Thanks to Ben LaHaise for yelling "hashed waitqueues" loudly
//! enough at me, Linus for the original (flawed) idea, Matthew
//! Kirkwood for proof-of-concept implementation.
//!
//! "The futexes are also cursed."
//! "But they come in a choice of three flavours!"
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
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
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
//! Internal kernel timer frequency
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
//! inhibit tail-call optimization
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! warning conditions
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
//! virt_to_page(kaddr) returns a valid pointer if and only if
//! virt_addr_valid(kaddr) returns true.
//! Check at compile time that something is of a particular type.
//! Always evaluates to 1 so you may use it easily in comparisons.
//! Prevent speculative execution past this barrier.
//! const_*() definitions provide good compile-time optimizations when
//! the passed arguments can be resolved at compile time.
//! We do the locked ops that don't return the old value as
//! a mask operation on a byte.
//! writeable
//! Operation not permitted
//! This error code is special: arch syscall entry code will return
//! -ENOSYS if users try to call a syscall that doesn't exist.  To keep
//! failures of syscalls that really do exist distinguishable from
//! failures due to attempts to use a nonexistent syscall, syscall
//! implementations should refrain from returning -ENOSYS.
//! restart by calling sys_restart_syscall
//! Kernel pointers have redundant information, so we can use a
//! scheme where we can return either an error code or a normal
//! pointer with the same return value.
//!
//! This should be a per-architecture thing, to allow different
//! error and pointer decisions.
//! Helper macro for scoped_guard().
//!
//! Note that the "!__is_cond_ptr(_name)" part of the condition ensures that
//! compiler would be sure that for the unconditional locks the body of the
//! loop (caller-provided code glued to the else clause) could not be skipped.
//! It is needed because the other part - "__guard_ptr(_name)(&scope)" - is too
//! hard to deduce (even if could be proven true for unconditional locks).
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
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! used to decode ioctl numbers..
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
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
//! signal pending
//! set if VM shared between processes
//! These constants are defined in the MSan LLVM instrumentation pass.
//! ignore signal
//! bit-flags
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
//! Instruction opcode for WRMSRNS supported in binutils >= 2.40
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
//! Desired design of maximum size and alignment (see RFC2553)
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
//! MXCSR will be initialized
//! mprotect needs to preserve PAT and encryption bits when updating
//! vm_page_prot
//! 6 because 6 should be plenty and struct tlb_state will fit in two cache
//! lines.
//! The 'typeof' will create at _least_ a 32-bit type, but
//!
//! will happily also take a bigger type and the 'shrl' will
//!
//! clear the upper bits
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
//! override the generic impl
//! __get_unaligned_t - read an unaligned value from memory.
//! @type:	the type to load from the pointer.
//! @ptr:	the pointer to load from.
//!
//! Use memcpy to affect an unaligned type sized load avoiding undefined behavior
//! from approaches like type punning that require -fno-strict-aliasing in order
//! to be correct. As type may be const, use __unqual_scalar_typeof to map to a
//! non-const type - you can't memcpy into a const type. The
//! __get_unaligned_ctrl_type gives __unqual_scalar_typeof its required
//! expression rather than type, a pointer is used to avoid warnings about mixing
//! the use of 0 and NULL. The void* cast silences ubsan warnings.
//! Must be a compile-time constant, so implement it as a macro
//! Resource type
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
//! number of env pointers
//! See the comment in asm-generic/io.h about ioremap_np().
//! 8237 DMA controllers
//! We are using top down, so it is safe to use 0 here
//! Generate SD flag indexes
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
//! kunmap_local - Unmap a page mapped via kmap_local_page().
//! @__addr: An address within the page mapped
//!
//! @__addr can be any address within the mapped page.  Commonly it is the
//! address return from kmap_local_page(), but it can also include offsets.
//!
//! Unmapping should be done in the reverse order of the mapping.  See
//! kmap_local_page() for details.
//! ***DANGEROUS*** don't add guard page
//! 	0x10
//!
//! 	0x20
//!
//! 	0x40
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
// AUX clock support. AUXiliary clocks are dynamically configured by
// enabling a clock ID. These clock can be steered independently of the
// core timekeeper. The kernel can support up to 8 auxiliary clocks, but
// the actual limit depends on eventual architecture constraints vs. VDSO.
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
// Format: <modname>__<counter>_<line>_<fn>
// Format: __<prefix>__<iid><id>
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
// Intel-defined CPU features, CPUID level 0x00000007:0 (EBX), word 9
// "fsgsbase" RDFSBASE, WRFSBASE, RDGSBASE, WRGSBASE instructions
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
// No such file or directory
// No such device or address
// Argument list too long
// No such device
// Text file busy
// No space left on device
// Invalid system call number
// Value too large for defined data type
// Operation not supported on transport endpoint
// Memory page has hardware error
// Operation is not supported
// To support Context Analysis, we need to allow the compiler to see the
// acquisition and release of the context lock. However, the "cleanup" helpers
// wrap the lock in a struct passed through separate helper functions, which
// hides the lock alias from the compiler (no inter-procedural analysis).
//
// To make it work, we introduce an explicit alias to the context lock instance
// that is "cleaned" up with a separate cleanup helper. This helper is a dummy
// function that does nothing at runtime, but has the "_unlock" attribute to
// tell the compiler what happens at the end of the scope.
//
// To generalize the pattern, the WITH_LOCK_GUARD_1_ATTRS() macro should be used
// to redefine the constructor, which then also creates the alias variable with
// the right "cleanup" attribute, *after* DECLARE_LOCK_GUARD_1_ATTRS() has been
// used.
//
// Example usage:
//
//   DECLARE_LOCK_GUARD_1_ATTRS(mutex, __acquires(_T), __releases(*(struct mutex **)_T))
//   #define class_mutex_constructor(_T) WITH_LOCK_GUARD_1_ATTRS(mutex, _T)
//
// Note: To support the for-loop based scoped helpers, the auxiliary variable
// must be a pointer to the "class" type because it is defined in the same
// statement as the guard variable. However, we initialize it with the lock
// pointer (despite the type mismatch, the compiler's alias analysis still works
// as expected). The "_unlock" attribute receives a pointer to the auxiliary
// variable (a double pointer to the class type), and must be cast and
// dereferenced appropriately.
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
// clamp - return a value clamped to a given range with typechecking
// @val: current value
// @lo: lowest allowable value
// @hi: highest allowable value
//
// This macro checks @val/@lo/@hi to make sure they have compatible
// signedness.
// swap - swap values of @a and @b
// @a: first value
// @b: second value
// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
// N 32-bit words worth of info
// signal notifications exist
// rescheduling necessary
// idle is polling for TIF_NEED_RESCHED
// Run RSEQ fast path
// re-arm the timer
// SCHED_ISO: reserved but not implemented yet
// disable sas during sighandling
// If !LOCKDEP, the value is meaningless
// Writer mask
// Remapping rwlock architecture specific functions to the corresponding
// queued rwlock functions.
// Same as rb_first(), but O(1)
// Don't call further
// Implementation specific max size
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
// __put_unaligned_t - write an unaligned value to memory.
// @type:	the type of the value to store.
// @val:	the value to store.
// @ptr:	the pointer to store to.
//
// Use memcpy to affect an unaligned type sized store avoiding undefined
// behavior from approaches like type punning that require -fno-strict-aliasing
// in order to be correct. The void* cast silences ubsan warnings.
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// Resource extended types
// No address assigned yet
// Set the IDR flag and the IDR_FREE tag
// 8 bit slave DMA, channels 0..3
// 16 bit master DMA, ch 4(=slave input)..7
// single-channel mask (w)
// mode register (w)
// clear pointer flip-flop (w)
// single-channel mask (w)
// mode register (w)
// clear pointer flip-flop (w)
// DMA page registers
// Generate SD flag bits
// Internal flags that share the struct mempolicy flags word with
// "mode flags".  These flags are allocated from bit 0 up, as they
// are never OR'ed into the mode in mempolicy API arguments.
// identify shared policies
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

const CLOCK_MONOTONIC: i32 = 1i32;

const CLOCK_REALTIME: i32 = 0i32;

const EAGAIN: i32 = 11i32;

const EBUSY: i32 = 16i32;

const EFAULT: i32 = 14i32;

const EINVAL: i32 = 22i32;

const ENOMEM: i32 = 12i32;

const FH_CUSTOM: i32 = 0x01i32;

const FLAGS_CLOCKRT: i32 = 0x0020i32;

const FLAGS_MPOL: i32 = 0x0200i32;

const FLAGS_NUMA: i32 = 0x0080i32;

const FLAGS_ROBUST_LIST32: i32 = 0x0800i32;

const FLAGS_SHARED: i32 = 0x0010i32;

const FLAGS_SIZE_32: i32 = 0x0002i32;

const FLAGS_SIZE_MASK: i32 = 0x0003i32;

const FOLIO_MAPPING_ANON: i32 = 0x1i32;

const FUTEX_BITSET_MATCH_ANY: u32 = 0xffffffffu32;

/// When FUTEX2_NUMA doubles the futex word, the second word is a node value.
/// The special value -1 indicates no-node. This is the same value as
/// NUMA_NO_NODE, except that value is not ABI, this is.
macro_rules! FUTEX_NO_NODE {
    () => {
        1i32.wrapping_neg()
    };
}

const FUTEX_OWNER_DIED: i32 = 0x40000000i32;

macro_rules! FUTEX_ROBUST_MAX_CS_RANGES {
    () => {
        1i32.wrapping_add(IS_ENABLED__2!())
    };
}

const FUTEX_ROBUST_MOD_MASK: u64 = 0x1u64;

const FUTEX_ROBUST_MOD_PI: u64 = 0x1u64;

const FUTEX_TID_MASK: i32 = 0x3fffffffi32;

const FUTEX_WAITERS: u32 = 0x80000000u32;

const FUT_OFF_INODE: i32 = 1i32;

const FUT_OFF_MMSHARED: i32 = 2i32;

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

const HANDLE_DEATH_LIST: i32 = 0i32;

const HANDLE_DEATH_PENDING: i32 = 1i32;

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
        unlikely__2!(((($x) as *mut ()) as u64) >= (4095i32.wrapping_neg() as u64))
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

const LONG_MAX: i64 = (!0u64 >> 1i32) as i64;

const MAX_NUMNODES: i32 = 1i32 << 6i32;

const MAX_PAGE_ORDER: i32 = 10i32;

const MAX_RT_PRIO: i32 = 100i32;

const MAX_SCHEDULE_TIMEOUT: i64 = (!0u64 >> 1i32) as i64;

macro_rules! NUMA_NO_NODE {
    () => {
        1i32.wrapping_neg()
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

macro_rules! RELOC_HIDE {
    ($ptr:expr, $off:expr) => {
        (($ptr) as u64).wrapping_add(($off) as u64) as *mut ()
    };
}

const ROBUST_LIST_LIMIT: i32 = 2048i32;

const SINGLE_DEPTH_NESTING: i32 = 1i32;

const SIZE_MAX: u64 = !(0i32 as u64);

const TASK_UNINTERRUPTIBLE: i32 = 0x00000002i32;

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! VM_BUG_ON_PAGE {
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

macro_rules! X86_EFLAGS_ZF {
    () => {
        _BITUL!(6i32)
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

macro_rules! __GFP_ZERO {
    () => {
        BIT!(___GFP_ZERO_BIT as i32) as u32
    };
}

macro_rules! __READ_ONCE {
    ($x:expr) => {
        unsafe { core::ptr::read_volatile(core::ptr::addr_of!($x) as *const i32) }
    };
}

macro_rules! __READ_ONCE__2 {
    ($x:expr) => {
        unsafe { core::ptr::read_volatile(core::ptr::addr_of!($x) as *const i64) }
    };
}

macro_rules! __WRITE_ONCE__11 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut i64, $val)
        };
    };
}

macro_rules! __WRITE_ONCE {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut list_head,
                $val,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__3 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut i32, $val)
        };
    };
}

macro_rules! __WRITE_ONCE__47 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut futex_private_hash,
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
macro_rules! __acquire__3 {
    ($x:expr) => {
        __acquire_ctx_lock__2(($x) as *const spinlock);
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

macro_rules! __chk_user_ptr {
    () => {
        0i32;
    };
}

macro_rules! __cmp_once__3 {
    ($type:ty, $x:expr, $y:expr) => {
        {
            let mut __v: $type;
            let __UNIQUE_ID_x__1: $type = ($x) as $type;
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

macro_rules! __is_cond_ptr__6 {
    () => {
        unsafe { class_mutex_is_conditional }
    };
}

macro_rules! __is_cond_ptr__3 {
    () => {
        unsafe { class_raw_spinlock_irq_is_conditional }
    };
}

macro_rules! __is_cond_ptr__2 {
    () => {
        unsafe { class_rcu_is_conditional }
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

macro_rules! __must_be_array__10 {
    () => {
        core::mem::size_of::<__SlateRecord_core_c_1877_4>() as i32
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__38 {
    () => {
        ((const { core::mem::size_of::<*mut spinlock>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut spinlock>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut spinlock>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut spinlock>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__5 {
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
macro_rules! __native_word__7 {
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
macro_rules! __native_word__3 {
    () => {
        ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__26 {
    () => {
        ((const { core::mem::size_of::<*mut futex_private_hash>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut futex_private_hash>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut futex_private_hash>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut futex_private_hash>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__70 {
    () => {
        ((const { core::mem::size_of::<*mut mempolicy>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut mempolicy>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut mempolicy>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut mempolicy>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__4 {
    () => {
        ((const { core::mem::size_of::<i32>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<i32>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<i32>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<i32>() }) as u64)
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

/// __release() - function to release context lock exclusively
/// @x: context lock instance pointer
///
/// No-op function that releases the given context lock instance @x.
macro_rules! __release__3 {
    ($x:expr) => {
        __release_ctx_lock__1(($x) as *const raw_spinlock);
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
        if is_signed_type__2!() {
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
macro_rules! __sign_use__5 {
    ($ux:expr) => {
        if is_signed_type!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32.wrapping_mul(((core::mem::size_of::<u64>() as u64) < 4) as i32),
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
macro_rules! __sign_use__6 {
    ($ux:expr) => {
        if is_signed_type__3!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32.wrapping_mul(((core::mem::size_of::<u32>() as u64) < 4) as i32),
                )
        }
    };
}

macro_rules! __smp_mb__after_atomic {
    () => {};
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

macro_rules! __types_ok3__8 {
    ($ux:expr, $uy:expr, $uz:expr) => {
        __sign_use__6!($ux) & __sign_use__2!($uy) & __sign_use__6!($uz)
    };
}

macro_rules! __types_ok__3 {
    ($ux:expr, $uy:expr) => {
        __sign_use__2!($ux) & __sign_use__2!($uy)
    };
}

macro_rules! __types_ok__5 {
    ($ux:expr, $uy:expr) => {
        __sign_use__2!($ux) & __sign_use__5!($uy)
    };
}

macro_rules! __uaccess_begin {
    () => {
        stac();
    };
}

macro_rules! __uaccess_end {
    () => {
        clac();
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
macro_rules! __verify_pcpu_ptr__9 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<u32>() as *const ();
        __vpp_verify;
    };
}

macro_rules! absolute_pointer {
    ($val:expr) => {
        RELOC_HIDE!(($val) as *mut (), 0i32)
    };
}

macro_rules! access_ok__2 {
    ($addr:expr, $size:expr) => {
        likely!(__access_ok(($addr) as *const (), ($size) as u64))
    };
}

macro_rules! access_ok {
    ($addr:expr, $size:expr) => {
        likely!(__access_ok($addr, $size))
    };
}

macro_rules! alloc_tag_restore {
    () => {};
}

macro_rules! arch_atomic_fetch_sub {
    ($i:expr, $v:expr) => {
        arch_atomic_fetch_add($i.wrapping_neg(), $v)
    };
}

macro_rules! arch_futex_robust_unlock_get_pop {
    ($regs:expr) => {
        x86_futex_robust_unlock_get_pop($regs)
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
macro_rules! bitop__7 {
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

macro_rules! can_do_masked_user_access {
    () => {
        1i32
    };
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

macro_rules! cond_resched__10 {
    () => {
        let mut __v: i32;
        __might_resched(
            c"/home/takashi/c-corpus/linux/kernel/futex/core.c".as_ptr() as *const u8,
            1095i32,
            0u32,
        );
        __v = _cond_resched();
    };
}

macro_rules! cond_resched__12 {
    () => {
        let mut __v: i32;
        __might_resched(
            c"/home/takashi/c-corpus/linux/kernel/futex/core.c".as_ptr() as *const u8,
            1313i32,
            0u32,
        );
        __v = _cond_resched();
    };
}

macro_rules! cond_resched__16 {
    () => {
        let mut __v: i32;
        __might_resched(
            c"/home/takashi/c-corpus/linux/kernel/futex/core.c".as_ptr() as *const u8,
            1195i32,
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
macro_rules! container_of__107 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__83!($type) as isize)) as *mut ())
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
macro_rules! container_of__5 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__10!($type) as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

/// cpumask_bits - get the bits in a cpumask
/// @maskp: the struct cpumask *
///
/// You should only assume nr_cpu_ids bits of this mask are valid.  This is
/// a macro so it's const-correct.
macro_rules! cpumask_bits {
    ($maskp:expr) => {
        unsafe { (*$maskp).bits.as_ptr() }
    };
}

/// disable_context_analysis() - disables context analysis
///
/// Disables context analysis. Must be paired with a later
/// enable_context_analysis().
macro_rules! disable_context_analysis {
    () => {};
}

macro_rules! first_node {
    ($src:expr) => {
        __first_node(
            core::ptr::addr_of_mut!($src) as *const __SlateRecord_nodemask_types_h_17,
        )
    };
}

/// flex_array_size() - Calculate size of a flexible array member
///                     within an enclosing structure.
/// @p: Pointer to the structure.
/// @member: Name of the flexible array member.
/// @count: Number of elements in the array.
///
/// Calculates size of a flexible array of @count number of @member
/// elements, at the end of structure @p.
///
/// Return: number of bytes needed or SIZE_MAX on overflow.
macro_rules! flex_array_size__9 {
    ($count:expr) => {
        size_mul(
            $count,
            (core::mem::size_of::<futex_hash_bucket>() as u64)
                .wrapping_add(__must_be_array__10!() as u64),
        )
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
macro_rules! ilog2 {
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

/// instrument_get_user() - add instrumentation to get_user()-like macros
/// @to: destination variable, may not be address-taken
///
/// get_user() and friends are fragile, so it may depend on the implementation
/// whether the instrumentation happens before or after the data is copied from
/// the userspace.
macro_rules! instrument_get_user {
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
macro_rules! instrument_get_user__2 {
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

/// instrument_put_user() - add instrumentation to put_user()-like macros
/// @from: source address
/// @ptr: userspace pointer to copy to
/// @size: number of bytes to copy
///
/// put_user() and friends are fragile, so it may depend on the implementation
/// whether the instrumentation happens before or after the data is copied from
/// the userspace.
macro_rules! instrument_put_user__4 {
    ($from:expr, $ptr:expr) => {
        kmsan_copy_to_user(
            ($ptr) as *mut (),
            core::ptr::addr_of_mut!($from) as *const (),
            core::mem::size_of::<u64>() as u64,
            0u64,
        );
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
            core::mem::size_of::<u32>() as u64,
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
macro_rules! is_signed_type__3 {
    () => {
        (1i32.wrapping_neg() as u32) < (1i32 as u32)
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type__2 {
    () => {
        (1i32.wrapping_neg() as i32) < 1i32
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
macro_rules! list_entry {
    ($ptr:expr, $type:ty) => {
        container_of__5!($ptr, $type)
    };
}

macro_rules! lockdep_assert_held__3 {
    ($l:expr) => {
        __assume_ctx_lock__2(($l) as *const spinlock);
    };
}

macro_rules! might_sleep {
    () => {
        might_resched();
    };
}

/// min_t - return minimum of two values, using the specified type
/// @type: data type to use
/// @x: first value
/// @y: second value
macro_rules! min_t__4 {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once__3!($type, $x, $y)
    };
}

macro_rules! next_node__2 {
    ($n:expr, $src:expr) => {
        __next_node(
            ($n) as i32,
            core::ptr::addr_of_mut!($src) as *const __SlateRecord_nodemask_types_h_17,
        )
    };
}

/// No static inline type checking - see Subtlety (1) above.
macro_rules! node_isset {
    ($node:expr, $nodemask:expr) => {
        test_bit__2!($node, core::ptr::addr_of_mut!($nodemask.bits) as *mut u64)
    };
}

macro_rules! node_possible {
    ($node:expr) => {
        node_state($node, N_POSSIBLE)
    };
}

macro_rules! nodes_weight {
    ($nodemask:expr) => {
        __nodes_weight(
            core::ptr::addr_of_mut!($nodemask)
                as *const __SlateRecord_nodemask_types_h_17,
            (1i32 << 6i32) as u32,
        )
    };
}

macro_rules! num_possible_nodes {
    () => {
        num_node_state(N_POSSIBLE)
    };
}

macro_rules! offsetof__83 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, lock) as u64
    };
}

macro_rules! offsetof__117 {
    () => {
        core::mem::offset_of!(futex_key, both.offset) as u64
    };
}

macro_rules! offsetof__29 {
    () => {
        8u64
    };
}

macro_rules! offsetof__185 {
    () => {
        520u64
    };
}

macro_rules! offsetof__10 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, list) as u64
    };
}

macro_rules! offsetof__3 {
    () => {
        core::mem::offset_of!(futex_q, list.node_list) as u64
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

macro_rules! per_cpu_offset {
    ($x:expr) => {
        unsafe { __per_cpu_offset[($x) as usize] }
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
macro_rules! printk__6 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr) => {
        printk_index_wrap!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3,
            $__VA_ARGS____4
        );
    };
}

macro_rules! printk_index_wrap {
    ($_fmt:expr $(, $__VA_ARGS__:expr)*) => {
        let mut __v: i32;
        __printk_index_emit!();
        __v = unsafe { _printk(($_fmt) as *const u8, $($__VA_ARGS__,)*) };
    };
}

/// raw_seqcount_try_begin() - begin a seqcount_t read critical section
///                            w/o lockdep and w/o counter stabilization
/// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
/// @start: count to be passed to read_seqcount_retry()
///
/// Similar to raw_seqcount_begin(), except it enables eliding the critical
/// section entirely if odd, instead of doing the speculation knowing it will
/// fail.
///
/// Useful when counter stabilization is more or less equivalent to taking
/// the lock and there is a slowpath that does that.
///
/// If true, start will be set to the (even) sequence count read.
///
/// Return: true when a read critical section is started.
macro_rules! raw_seqcount_try_begin {
    ($s:expr, $start:expr) => {
        {
            let mut __v: bool;
            let mut __v2: u32;
            let __seq: u32 = seqprop_sequence__2!($s);
            kcsan_atomic_next(1000i32);
            __v2 = __seq;
            $start = __v2;
            __v = !(($start) & 1 != 0);
            __v
        }
    };
}

macro_rules! raw_spin_lock {
    ($lock:expr) => {
        unsafe { _raw_spin_lock($lock) };
    };
}

macro_rules! raw_spin_lock_irq {
    ($lock:expr) => {
        unsafe { _raw_spin_lock_irq($lock) };
    };
}

/// Always evaluate the 'subclass' argument to avoid that the compiler
/// warns about set-but-not-used variables when building with
/// CONFIG_DEBUG_LOCK_ALLOC=n and with W=1.
macro_rules! raw_spin_lock_nested {
    ($lock:expr, $subclass:expr) => {
        $subclass;
        unsafe { _raw_spin_lock($lock) };
    };
}

macro_rules! raw_spin_unlock {
    ($lock:expr) => {
        unsafe { _raw_spin_unlock($lock) };
    };
}

macro_rules! raw_spin_unlock_irq {
    ($lock:expr) => {
        unsafe { _raw_spin_unlock_irq($lock) };
    };
}

macro_rules! rcu_lock_acquire {
    () => {};
}

macro_rules! rcu_lock_release {
    () => {};
}

/// read_seqcount_retry() - end a seqcount_t read critical section
/// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
/// @start: count, from read_seqcount_begin()
///
/// read_seqcount_retry closes the read critical section of given
/// seqcount_t.  If the critical section was invalid, it must be ignored
/// (and typically retried).
///
/// Return: true if a read section retry is required, else false
macro_rules! read_seqcount_retry__2 {
    ($s:expr, $start:expr) => {
        do_read_seqcount_retry(seqprop_const_ptr__2!($s), $start)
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
macro_rules! roundup_pow_of_two {
    ($n:expr) => {
        if unsafe { __slate_intrinsic_f217c4720f04f6db($n) } {
            if ($n) == 1 {
                1u64
            } else {
                1u64 << ilog2!($n.wrapping_sub(1)).wrapping_add(1)
            }
        } else {
            __roundup_pow_of_two($n)
        }
    };
}

macro_rules! seqprop_const_ptr__2 {
    ($s:expr) => {
        __seqprop_const_ptr(($s) as *const seqcount)
    };
}

macro_rules! seqprop_sequence__2 {
    ($s:expr) => {
        __seqprop_sequence(($s) as *const seqcount)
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
macro_rules! small_const_nbits__2 {
    ($nbits:expr) => {
        (unsafe { __slate_intrinsic_f217c4720f04f6db($nbits) }) && ($nbits) <= 64
            && ($nbits) > 0
    };
}

macro_rules! smp_mb__after_atomic {
    () => {
        kcsan_mb!();
        __smp_mb__after_atomic!();
    };
}

macro_rules! spin_lock_nested {
    ($lock:expr, $subclass:expr) => {
        raw_spin_lock_nested!(spinlock_check($lock), $subclass);
        __release__3!(spinlock_check($lock));
        __acquire__3!($lock);
    };
}

macro_rules! static_branch_unlikely__3 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const3(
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

macro_rules! static_branch_unlikely__2 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const2(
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

/// struct_size() - Calculate size of structure with trailing flexible array.
/// @p: Pointer to the structure.
/// @member: Name of the array member.
/// @count: Number of elements in the array.
///
/// Calculates size of memory needed for structure of @p followed by an
/// array of @count number of @member elements.
///
/// Return: number of bytes needed or SIZE_MAX on overflow.
macro_rules! struct_size__7 {
    ($count:expr) => {
        size_add(64u64, flex_array_size__9!($count))
    };
}

/// struct_size_t() - Calculate size of structure with trailing flexible array
/// @type: structure type name.
/// @member: Name of the array member.
/// @count: Number of elements in the array.
///
/// Calculates size of memory needed for structure @type followed by an
/// array of @count number of @member elements. Prefer using struct_size()
/// when possible instead, to keep calculations associated with a specific
/// instance variable of type @type.
///
/// Return: number of bytes needed or SIZE_MAX on overflow.
macro_rules! struct_size_t__6 {
    ($count:expr) => {
        struct_size__7!($count)
    };
}

macro_rules! test_bit__5 {
    ($nr:expr, $addr:expr) => {
        bitop__7!($nr, $addr)
    };
}

macro_rules! test_bit__2 {
    ($nr:expr, $addr:expr) => {
        bitop__2!($nr, $addr)
    };
}

macro_rules! tracepoint_enabled__3 {
    () => {
        unsafe {
            static_branch_unlikely__2!(
                core::ptr::addr_of_mut!(__tracepoint_mmap_lock_acquire_returned.key)
            )
        }
    };
}

macro_rules! tracepoint_enabled__4 {
    () => {
        unsafe {
            static_branch_unlikely!(
                core::ptr::addr_of_mut!(__tracepoint_mmap_lock_start_locking.key)
            )
        }
    };
}

macro_rules! tracepoint_enabled__5 {
    () => {
        unsafe {
            static_branch_unlikely__3!(
                core::ptr::addr_of_mut!(__tracepoint_mmap_lock_released.key)
            )
        }
    };
}

macro_rules! type_max {
    () => {
        __type_max!()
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

unsafe extern "C" {
    static kmsg_fops: file_operations;
    static mut __per_cpu_offset: [u64; 64];
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut __SCK__might_resched: static_call_key;
    static mut nr_node_ids: u32;
    static mut node_states: [__SlateRecord_nodemask_types_h_17; 6];
    static mut __cpu_possible_mask: cpumask;
    static mut __num_online_cpus: __SlateRecord_types_h_188;
    static mut __num_possible_cpus: u32;
    static cpuinfo_op: seq_operations;
    static mut __preempt_count: u64;
    static mut __SCK__preempt_schedule: static_call_key;
    static mut __SCK__cond_resched: static_call_key;
    static mut RCU: *const __ctx_lock_RCU;
    static mut numa_node: i32;
    static mut sighand_cachep: *mut kmem_cache;
    static mut __tracepoint_mmap_lock_start_locking: tracepoint;
    static mut __tracepoint_mmap_lock_acquire_returned: tracepoint;
    static mut __tracepoint_mmap_lock_released: tracepoint;
    static mut USER_PTR_MAX: u64;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static mut __start_runtime_shift___futex_shift: [i32; 0];
    static mut __stop_runtime_shift___futex_shift: [i32; 0];
    static mut __start_runtime_mask___futex_mask: [i32; 0];
    static mut __stop_runtime_mask___futex_mask: [i32; 0];
    static mut __start_runtime_ptr___futex_queues: [i32; 0];
    static mut __stop_runtime_ptr___futex_queues: [i32; 0];
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_0();
    fn ____wrong_branch_error() -> bool;
    fn __cmpxchg_wrong_size();
    fn __xadd_wrong_size();
    fn _find_next_bit(arg0: *const u64, arg1: u64, arg2: u64) -> u64;
    fn _find_first_bit(arg0: *const u64, arg1: u64) -> u64;
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn __bitmap_weight(arg0: *const u64, arg1: u32) -> u32;
    fn __cond_resched() -> i32;
    fn __SCT__might_resched() -> i32;
    fn __compiletime_assert_14();
    fn __compiletime_assert_15();
    fn __compiletime_assert_19();
    fn __compiletime_assert_20();
    fn __compiletime_assert_48();
    fn __compiletime_assert_51();
    fn lockdep_is_held(arg0: *const ()) -> i32;
    fn _raw_spin_lock(arg0: *mut raw_spinlock);
    fn _raw_spin_lock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irq(arg0: *mut raw_spinlock);
    fn __SCT__cond_resched() -> i32;
    fn pcpu_alloc_noprof(arg0: u64, arg1: u64, arg2: bool, arg3: u32) -> *mut ();
    fn free_percpu(arg0: *mut ());
    fn mutex_init_generic(arg0: *mut mutex);
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_unlock(arg0: *mut mutex);
    fn refcount_warn_saturate(arg0: *mut refcount_struct, arg1: u32);
    fn call_rcu(
        arg0: *mut callback_head,
        arg1: Option<unsafe extern "C" fn(*mut callback_head)>,
    );
    fn __rcu_read_lock();
    fn __rcu_read_unlock();
    fn get_state_synchronize_rcu() -> u64;
    fn poll_state_synchronize_rcu(arg0: u64) -> bool;
    fn rcu_is_watching() -> bool;
    fn kvfree_call_rcu(arg0: *mut kvfree_rcu_head, arg1: *mut ());
    fn mtree_load(arg0: *mut maple_tree, arg1: u64) -> *mut ();
    fn down_read(arg0: *mut rw_semaphore);
    fn up_read(arg0: *mut rw_semaphore);
    fn add_wait_queue(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn remove_wait_queue(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn wait_woken(arg0: *mut wait_queue_entry, arg1: u32, arg2: i64) -> i64;
    fn woken_wake_bit_function(
        arg0: *mut wait_queue_entry,
        arg1: u32,
        arg2: i32,
        arg3: *mut (),
    ) -> i32;
    fn ktime_add_safe(arg0: i64, arg1: i64) -> i64;
    fn __compiletime_assert_139();
    fn __compiletime_assert_140();
    fn __compiletime_assert_141();
    fn __compiletime_assert_142();
    fn __compiletime_assert_143();
    fn __compiletime_assert_144();
    fn __compiletime_assert_145();
    fn __compiletime_assert_146();
    fn __compiletime_assert_147();
    fn __compiletime_assert_148();
    fn __compiletime_assert_149();
    fn __compiletime_assert_150();
    fn __compiletime_assert_151();
    fn __compiletime_assert_152();
    fn __compiletime_assert_153();
    fn __compiletime_assert_154();
    fn __compiletime_assert_155();
    fn __compiletime_assert_156();
    fn __compiletime_assert_157();
    fn __compiletime_assert_191();
    fn alloc_pages_exact_nid_noprof(arg0: i32, arg1: u64, arg2: u32) -> *mut ();
    fn mmput_async(arg0: *mut mm_struct);
    fn __mmap_lock_do_trace_start_locking(arg0: *mut mm_struct, arg1: bool);
    fn __mmap_lock_do_trace_acquire_returned(
        arg0: *mut mm_struct,
        arg1: bool,
        arg2: bool,
    );
    fn __mmap_lock_do_trace_released(arg0: *mut mm_struct, arg1: bool);
    fn __get_user_bad() -> i32;
    fn __put_user_bad();
    fn __put_task_struct_rcu_cb(arg0: *mut callback_head);
    fn __task_pid_nr_ns(
        arg0: *mut task_struct,
        arg1: u32,
        arg2: *mut pid_namespace,
    ) -> i32;
    fn hrtimer_setup_sleeper_on_stack(arg0: *mut hrtimer_sleeper, arg1: i32, arg2: u32);
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_361();
    fn init_wait_var_entry(arg0: *mut wait_bit_queue_entry, arg1: *mut (), arg2: i32);
    fn wake_up_var(arg0: *mut ());
    fn __var_waitqueue(arg0: *mut ()) -> *mut wait_queue_head;
    fn __compiletime_assert_386();
    fn __compiletime_assert_392();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kvmalloc_node_noprof(arg0: u64, arg1: u64, arg2: u32, arg3: i32) -> *mut ();
    fn kvfree(arg0: *const ());
    fn cache_get_priv_group(arg0: *mut cacheinfo) -> *const attribute_group;
    fn __folio_put(arg0: *mut folio);
    fn fixup_user_fault(
        arg0: *mut mm_struct,
        arg1: u64,
        arg2: u32,
        arg3: *mut bool,
    ) -> i32;
    fn get_user_pages_fast(arg0: u64, arg1: i32, arg2: u32, arg3: *mut *mut page) -> i32;
    fn __folio_lock(arg0: *mut folio);
    fn folio_unlock(arg0: *mut folio);
    fn plist_add(arg0: *mut plist_node, arg1: *mut plist_head);
    fn plist_del(arg0: *mut plist_node, arg1: *mut plist_head);
    fn vmalloc_huge_node_noprof(arg0: u64, arg1: u32, arg2: i32) -> *mut ();
    fn put_pi_state(arg0: *mut futex_pi_state);
    fn futex_wake(arg0: *mut u32, arg1: u32, arg2: *mut (), arg3: i32, arg4: u32) -> i32;
    fn rt_mutex_futex_unlock(arg0: *mut rt_mutex_base);
    fn __compiletime_assert_583();
    fn __compiletime_assert_584();
    fn __compiletime_assert_585();
    fn __compiletime_assert_586();
    fn __compiletime_assert_591();
    fn __compiletime_assert_593();
    fn __compiletime_assert_597();
    fn __compiletime_assert_600();
    fn __compiletime_assert_601();
    fn __compiletime_assert_602();
    fn __compiletime_assert_613();
    fn __compiletime_assert_615();
    fn __compiletime_assert_618();
    fn __compiletime_assert_635();
    fn __compiletime_assert_636();
    fn __compiletime_assert_642();
    fn __compiletime_assert_644();
    fn __compiletime_assert_648();
    fn __compiletime_assert_650();
    fn __compiletime_assert_652();
    fn __compiletime_assert_653();
    fn __compiletime_assert_655();
    fn __compiletime_assert_659();
    fn __compiletime_assert_662();
    fn __compiletime_assert_669();
    fn __compiletime_assert_673();
    fn __compiletime_assert_674();
    fn __compiletime_assert_677();
    fn __compiletime_assert_680();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_a39e427d3b6c2df4(arg0: i32) -> bool;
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
struct kvfree_rcu_head {
    next: *mut kvfree_rcu_head,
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

fn kcsan_atomic_next(n: i32) {}

fn kcsan_check_access(ptr: *const (), size: u64, r#type: i32) {}

// kcsan_check_read - check regular read access for races
//
// @ptr: address of access
// @size: size of access
// kcsan_check_write - check regular write access for races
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
struct __kernel_timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct timespec64 {
    tv_sec: i64,
    tv_nsec: i64,
}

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
union __SlateRecord_static_call_types_h_65 {
    r#type: u64,
    mods: *mut static_call_mod,
    sites: *mut static_call_site,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_call_mod {}

#[inline(always)]
fn __must_check_overflow(overflow: bool) -> bool {
    unlikely__2!(overflow) != 0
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
fn size_add(addend1: u64, addend2: u64) -> u64 {
    let mut bytes: u64 = 0;
    if check_add_overflow!(addend1, addend2, core::ptr::addr_of_mut!(bytes)) {
        return SIZE_MAX;
    }
    bytes
}

// __set_flex_counter() - Set the counter associated with the given flexible
//                        array member that has been annoated by __counted_by().
// @FAM: Instance of flexible array member within a given struct.
// @COUNT: Value to store to the __counted_by annotated @FAM_PTR's counter.
//
// This is a no-op if no annotation exists. Count needs to be checked with
// overflows_flex_counter_type() before using this function.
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
struct lock_class_key {}

impl lock_class_key {
    const ZERO: Self = Self {};
}

#[repr(C)]
#[derive(Clone, Copy)]
struct lockdep_map {}

#[inline(always)]
fn __acquire_ctx_lock__1(var: &raw_spinlock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__1(var: &raw_spinlock) {}

#[inline(always)]
fn __release_ctx_lock__1(var: *const raw_spinlock) {}

#[inline(always)]
fn __release_shared_ctx_lock__1(var: &raw_spinlock) {}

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

#[inline(always)]
fn __assume_ctx_lock__1(var: &raw_spinlock) {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct bug_entry {
    bug_addr_disp: i32,
    format_disp: i32,
    file_disp: i32,
    line: u16,
    flags: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fred_cs {
    __slate_bits_0: __slate_bits::__SlateBits97U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fred_ss {
    __slate_bits_0: __slate_bits::__SlateBits98U0,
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
            unsafe { __compiletime_assert_0() };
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

fn kmsan_unpoison_memory(address: *const (), size: u64) {}

fn kmsan_copy_to_user(to: *mut (), from: *const (), to_copy: u64, left: u64) {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_jump_label_h_95 {
    r#type: u64,
    entries: *mut jump_entry,
    next: *mut static_key_mod,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct range {
    start: u64,
    end: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_mod {}

#[inline(always)]
fn const_test_bit(nr: u64, addr: *const u64) -> bool {
    let p: *const u64 = (addr as *const u64).wrapping_offset(BIT_WORD!(nr) as isize);
    let mask: u64 = BIT_MASK!(nr);
    let val: u64 = unsafe { *p };
    val & mask != 0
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
struct __SlateRecord_find_h_67 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_find_h_207 {}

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
struct perf_event {}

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

#[inline(always)]
fn instrument_read_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_read_write!(v, size);
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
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
        if unlikely!(__ret_warn_on) != 0 {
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

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

#[inline(always)]
fn instrument_atomic_read(v: *const (), size: u64) {
    kasan_check_read(v, size as u32);
    kcsan_check_atomic_read!(v, size);
    instrument_atomic_check_alignment(v, size);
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

#[inline(always)]
fn _test_bit(nr: u64, addr: *const u64) -> bool {
    instrument_atomic_read(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_bit(nr, addr)
}

fn test_and_set_bit_lock(nr: i64, addr: *mut u64) -> bool {
    instrument_atomic_read_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_and_set_bit_lock(nr, addr)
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

fn rol32(word: u32, shift: u32) -> u32 {
    word << (shift & 31) | word >> (shift.wrapping_neg() & 31)
}

fn fls_long(l: u64) -> u32 {
    if ((const { core::mem::size_of::<u64>() }) as u64) == 4 {
        return fls(l as u32) as u32;
    }
    fls64(l) as u32
}

// assign_bit - Assign value to a bit in memory
// @nr: the bit to set
// @addr: the address to start counting from
// @value: the value to assign
#[repr(C)]
#[derive(Clone, Copy)]
struct mutex_waiter {}

#[inline(always)]
fn __ilog2_u32(n: u32) -> i32 {
    fls(n).wrapping_sub(1)
}

#[inline(always)]
fn __ilog2_u64(n: u64) -> i32 {
    fls64(n).wrapping_sub(1)
}

#[inline(always)]
fn is_power_of_2(n: u64) -> bool {
    n.wrapping_sub(1) < n ^ n.wrapping_sub(1)
}

fn __roundup_pow_of_two(n: u64) -> u64 {
    1u64 << fls_long(n.wrapping_sub(1))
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
#[inline(always)]
fn get_order(mut size: u64) -> i32 {
    if unsafe { __slate_intrinsic_f217c4720f04f6db(size) } {
        if size == 0 {
            return BITS_PER_LONG.wrapping_sub(PAGE_SHIFT);
        }
        if size < 1u64 << PAGE_SHIFT {
            return 0;
        }
        return ilog2!(size.wrapping_sub(1)).wrapping_sub(PAGE_SHIFT).wrapping_add(1);
    }
    size = size.wrapping_sub(1);
    size >>= PAGE_SHIFT;
    fls64(size)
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

#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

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
    __slate_bits_0: __slate_bits::__SlateBits122U0,
}

#[inline(always)]
fn IS_ERR(ptr: *const ()) -> bool {
    IS_ERR_VALUE!(ptr as u64) != 0
}

#[inline(always)]
fn IS_ERR_OR_NULL(ptr: *const ()) -> bool {
    unlikely__2!(ptr.is_null()) != 0 || IS_ERR_VALUE!(ptr as u64) != 0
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
            sym __tracepoint_mmap_lock_start_locking,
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
fn arch_static_branch__const2(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_mmap_lock_acquire_returned,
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
fn arch_static_branch__const3(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_mmap_lock_released,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct orc_entry {
    sp_offset: i16,
    bp_offset: i16,
    __slate_bits_0: __slate_bits::__SlateBits129U0,
}

#[inline(always)]
fn arch_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    // Note for KASAN: we deliberately don't use READ_ONCE_NOCHECK() here,
    // it's non-inlined function that increases binary size and stack usage.
    unsafe { __READ_ONCE!((*v).counter) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

#[inline(always)]
fn arch_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    unsafe {
        __WRITE_ONCE__3!((*v).counter, i);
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
fn arch_atomic_dec(v: *mut __SlateRecord_types_h_188) {
    unsafe {
        core::arch::asm!(
            "lock decl ({0:r})",
            in(reg) core::ptr::addr_of_mut!((*v).counter),
            options(nostack, att_syntax),
        );
    }
}

#[inline(always)]
fn arch_atomic_dec_and_test(v: *mut __SlateRecord_types_h_188) -> bool {
    let mut __v0: bool;
    let mut c: bool = false;
    {
        let __t0: u8;
        unsafe {
            core::arch::asm!(
                "lock decl ({0:r})\nsete {1}",
                in(reg) core::ptr::addr_of_mut!((*v).counter),
                lateout(reg_byte) __t0,
                options(nostack, att_syntax),
            );
        }
        c = __t0 != 0;
    }
    __v0 = c;
    __v0
}

#[inline(always)]
fn arch_atomic_fetch_add(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    let mut __v0: i32;
    let mut __ret: i32 = i;
    match (const { core::mem::size_of::<i32>() }) as u64 {
        1 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddb {0:l}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        2 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddw {0:x}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        4 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddl {0:e}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        8 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddq {0:r}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        _ => {
            unsafe { __xadd_wrong_size() };
        }
    }
    __v0 = __ret;
    __v0
}

#[inline(always)]
fn arch_atomic_try_cmpxchg(
    v: *mut __SlateRecord_types_h_188,
    old: &mut i32,
    new: i32,
) -> bool {
    let mut __v0: i64;
    let mut success: bool = false;
    let _old: *mut i32 = old as *mut i32;
    let mut __old: i32 = unsafe { *_old };
    let __new: i32 = new;
    match (const { core::mem::size_of::<i32>() }) as u64 {
        1 => {
            let __ptr: *mut u8 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u8
            };
            let __t0: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgb {2:e}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t0,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t0 != 0;
        }
        2 => {
            let __ptr: *mut u16 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u16
            };
            let __t1: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgw {2:e}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t1,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t1 != 0;
        }
        4 => {
            let __ptr: *mut u32 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u32
            };
            let __t2: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgl {2:e}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t2,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t2 != 0;
        }
        8 => {
            let __ptr: *mut u64 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u64
            };
            let __t3: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgq {2:e}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t3,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t3 != 0;
        }
        _ => {
            unsafe { __cmpxchg_wrong_size() };
        }
    }
    if unlikely__2!(!success) != 0 {
        unsafe {
            *_old = __old;
        }
    }
    __v0 = success as i64;
    __v0 != 0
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
fn arch_atomic64_read(v: *const __SlateRecord_types_h_195) -> i64 {
    unsafe { __READ_ONCE__2!((*v).counter) }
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
fn arch_atomic64_set(v: *mut __SlateRecord_types_h_195, i: i64) {
    unsafe {
        __WRITE_ONCE__11!((*v).counter, i);
    }
}

#[inline(always)]
fn arch_atomic64_dec_and_test(v: *mut __SlateRecord_types_h_195) -> bool {
    let mut __v0: bool;
    let mut c: bool = false;
    {
        let __t0: u8;
        unsafe {
            core::arch::asm!(
                "lock decq ({0:r})\nsete {1}",
                in(reg) core::ptr::addr_of_mut!((*v).counter),
                lateout(reg_byte) __t0,
                options(nostack, att_syntax),
            );
        }
        c = __t0 != 0;
    }
    __v0 = c;
    __v0
}

#[inline(always)]
fn arch_atomic64_add_return(i: i64, v: *mut __SlateRecord_types_h_195) -> i64 {
    let mut __v0: i64;
    let mut __ret: i64 = i;
    match (const { core::mem::size_of::<i64>() }) as u64 {
        1 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddb {0:l}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        2 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddw {0:x}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        4 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddl {0:r}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        8 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddq {0:r}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        _ => {
            unsafe { __xadd_wrong_size() };
        }
    }
    __v0 = __ret;
    i.wrapping_add(__v0)
}

#[inline(always)]
fn arch_atomic64_try_cmpxchg(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    let mut __v0: i64;
    let mut success: bool = false;
    let _old: *mut i64 = old;
    let mut __old: i64 = unsafe { *_old };
    let __new: i64 = new;
    match (const { core::mem::size_of::<i64>() }) as u64 {
        1 => {
            let __ptr: *mut u8 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u8
            };
            let __t0: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgb {2:r}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t0,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t0 != 0;
        }
        2 => {
            let __ptr: *mut u16 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u16
            };
            let __t1: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgw {2:r}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t1,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t1 != 0;
        }
        4 => {
            let __ptr: *mut u32 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u32
            };
            let __t2: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgl {2:r}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t2,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t2 != 0;
        }
        8 => {
            let __ptr: *mut u64 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u64
            };
            let __t3: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgq {2:r}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t3,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t3 != 0;
        }
        _ => {
            unsafe { __cmpxchg_wrong_size() };
        }
    }
    if unlikely__2!(!success) != 0 {
        unsafe {
            *_old = __old;
        }
    }
    __v0 = success as i64;
    __v0 != 0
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
fn raw_atomic_fetch_sub_release(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_fetch_sub!(i, v)
}

#[inline(always)]
fn raw_atomic_inc(v: *mut __SlateRecord_types_h_188) {
    arch_atomic_inc(v);
}

#[inline(always)]
fn raw_atomic_dec(v: *mut __SlateRecord_types_h_188) {
    arch_atomic_dec(v);
}

#[inline(always)]
fn raw_atomic_try_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_188,
    old: &mut i32,
    new: i32,
) -> bool {
    arch_atomic_try_cmpxchg(v, old, new)
}

#[inline(always)]
fn raw_atomic_dec_and_test(v: *mut __SlateRecord_types_h_188) -> bool {
    arch_atomic_dec_and_test(v)
}

#[inline(always)]
fn raw_atomic64_read(v: *const __SlateRecord_types_h_195) -> i64 {
    arch_atomic64_read(v)
}

#[inline(always)]
fn raw_atomic64_set(v: *mut __SlateRecord_types_h_195, i: i64) {
    arch_atomic64_set(v, i);
}

#[inline(always)]
fn raw_atomic64_add_return(i: i64, v: *mut __SlateRecord_types_h_195) -> i64 {
    arch_atomic64_add_return(i, v)
}

#[inline(always)]
fn raw_atomic64_inc_return(v: *mut __SlateRecord_types_h_195) -> i64 {
    raw_atomic64_add_return(1i64, v)
}

#[inline(always)]
fn raw_atomic64_try_cmpxchg(
    v: *mut __SlateRecord_types_h_195,
    old: &mut i64,
    new: i64,
) -> bool {
    arch_atomic64_try_cmpxchg(v, old as *mut i64, new)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

#[inline(always)]
fn raw_atomic64_try_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    arch_atomic64_try_cmpxchg(v, old, new)
}

#[inline(always)]
fn raw_atomic64_dec_and_test(v: *mut __SlateRecord_types_h_195) -> bool {
    arch_atomic64_dec_and_test(v)
}

#[inline(always)]
fn raw_atomic64_fetch_add_unless(
    v: *mut __SlateRecord_types_h_195,
    a: i64,
    u: i64,
) -> i64 {
    let mut c: i64 = raw_atomic64_read(v as *const __SlateRecord_types_h_195);
    while !(unlikely__2!(c == u) != 0) {
        if {
            let __t0 = c.wrapping_add(a);
            raw_atomic64_try_cmpxchg(v, &mut c, __t0)
        } {
            break;
        }
    }
    c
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

#[inline(always)]
fn raw_atomic64_add_unless(v: *mut __SlateRecord_types_h_195, a: i64, u: i64) -> bool {
    raw_atomic64_fetch_add_unless(v, a, u) != u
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

#[inline(always)]
fn raw_atomic64_inc_not_zero(v: *mut __SlateRecord_types_h_195) -> bool {
    raw_atomic64_add_unless(v, 1i64, 0i64)
}

#[inline(always)]
fn raw_atomic_long_read(v: *const __SlateRecord_types_h_195) -> i64 {
    raw_atomic64_read(v)
}

#[inline(always)]
fn raw_atomic_long_set(v: *mut __SlateRecord_types_h_195, i: i64) {
    raw_atomic64_set(v, i);
}

#[inline(always)]
fn raw_atomic_long_add_return(i: i64, v: *mut __SlateRecord_types_h_195) -> i64 {
    raw_atomic64_add_return(i, v)
}

#[inline(always)]
fn raw_atomic_long_dec_and_test(v: *mut __SlateRecord_types_h_195) -> bool {
    raw_atomic64_dec_and_test(v)
}

#[inline(always)]
fn raw_atomic_long_inc_not_zero(v: *mut __SlateRecord_types_h_195) -> bool {
    raw_atomic64_inc_not_zero(v)
}

#[inline(always)]
fn atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_read(v)
}

#[inline(always)]
fn atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    instrument_atomic_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_set(v, i);
}

#[inline(always)]
fn atomic_fetch_sub_release(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    kcsan_release!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_fetch_sub_release(i, v)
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
fn atomic_dec(v: *mut __SlateRecord_types_h_188) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_dec(v);
}

#[inline(always)]
fn atomic_try_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_188,
    old: &mut i32,
    new: i32,
) -> bool {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    instrument_read_write(
        (old as *mut i32) as *const (),
        core::mem::size_of::<i32>() as u64,
    );
    raw_atomic_try_cmpxchg_relaxed(v, old, new)
}

#[inline(always)]
fn atomic_dec_and_test(v: *mut __SlateRecord_types_h_188) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_dec_and_test(v)
}

#[inline(always)]
fn atomic64_read(v: *const __SlateRecord_types_h_195) -> i64 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic64_read(v)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[inline(always)]
fn atomic64_inc_return(v: *mut __SlateRecord_types_h_195) -> i64 {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic64_inc_return(v)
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
fn atomic64_try_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    instrument_read_write(old as *const (), core::mem::size_of::<i64>() as u64);
    raw_atomic64_try_cmpxchg_relaxed(v, old, new)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_task {}

#[inline(always)]
fn atomic_long_read(v: *const __SlateRecord_types_h_195) -> i64 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_read(v)
}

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

#[inline(always)]
fn atomic_long_set(v: *mut __SlateRecord_types_h_195, i: i64) {
    instrument_atomic_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_set(v, i);
}

#[inline(always)]
fn atomic_long_add_return(i: i64, v: *mut __SlateRecord_types_h_195) -> i64 {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_add_return(i, v)
}

#[inline(always)]
fn atomic_long_dec_and_test(v: *mut __SlateRecord_types_h_195) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_dec_and_test(v)
}

#[inline(always)]
fn atomic_long_inc_not_zero(v: *mut __SlateRecord_types_h_195) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_inc_not_zero(v)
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

#[inline(always)]
fn find_next_bit(addr: *const u64, size: u64, offset: u64) -> u64 {
    if small_const_nbits__2!(size) {
        let mut val: u64 = 0;
        if unlikely__2!(offset >= size) != 0 {
            return size;
        }
        val = (unsafe { *addr }) & GENMASK!(size.wrapping_sub(1), offset);
        return if val != 0 { __ffs!(val) } else { size };
    }
    unsafe { _find_next_bit(addr, size, offset) }
}

#[inline(always)]
fn find_first_bit(addr: *const u64, size: u64) -> u64 {
    if small_const_nbits__2!(size) {
        let val: u64 = (unsafe { *addr }) & GENMASK__2!(size.wrapping_sub(1), 0i32);
        return if val != 0 { __ffs!(val) } else { size };
    }
    unsafe { _find_first_bit(addr, size) }
}

#[inline(always)]
fn find_next_bit_wrap(addr: *const u64, size: u64, offset: u64) -> u64 {
    let mut bit: u64 = find_next_bit(addr, size, offset);
    if bit < size || offset == 0 {
        return bit;
    }
    bit = find_first_bit(addr, offset);
    if bit < offset { bit } else { size }
}

#[inline(always)]
fn bitmap_weight(src: *const u64, nbits: u32) -> u32 {
    if small_const_nbits!(nbits) {
        return hweight_long((unsafe { *src }) & BITMAP_LAST_WORD_MASK!(nbits)) as u32;
    }
    unsafe { __bitmap_weight(src, nbits) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cpumask {
    bits: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_nodemask_types_h_17 {
    bits: [u64; 1],
}

#[inline(always)]
fn might_resched() {
    let mut __v0: Option<unsafe extern "C" fn() -> i32>;
    __v0 = unsafe {
        core::mem::transmute::<*const (), Option<unsafe extern "C" fn() -> i32>>(
            __SCT__might_resched as *const (),
        )
    };
    unsafe { __v0.unwrap()() };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq_flags {}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__might_resched_13: *mut () = core::ptr::addr_of_mut!(__SCK__might_resched)
    as *mut ();

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
}

fn __might_resched(file: *const u8, line: i32, offsets: u32) {}

fn might_fault() {}

fn INIT_LIST_HEAD(list: *mut list_head) {
    if !(__native_word__5!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_14() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).next, list);
    }
    if !(__native_word__5!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_15() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).prev, list);
    }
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

fn __list_del_entry_valid(entry: *mut list_head) -> bool {
    true
}

fn __list_del(prev: *mut list_head, next: *mut list_head) {
    unsafe {
        (*next).prev = prev;
    }
    if !(__native_word__5!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_19() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*prev).next, next);
    }
}

fn __list_del_entry(entry: *mut list_head) {
    if !__list_del_entry_valid(entry) {
        return;
    }
    unsafe { __list_del((*entry).prev, (*entry).next) };
}

fn list_del_init(entry: *mut list_head) {
    __list_del_entry(entry);
    INIT_LIST_HEAD(entry);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct files_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_restriction {}

fn list_is_head(list: *const list_head, head: *const list_head) -> i32 {
    (list == head) as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct css_set {}

fn list_empty(head: *const list_head) -> i32 {
    let mut __v0: *mut list_head;
    if !(__native_word__5!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_20() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*head).next) as *const *mut list_head,
        )
    };
    (__v0 == (head as *mut list_head)) as i32
}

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
// list_for_each_entry_safe - iterate over list of given type safe against removal of list entry
// @pos:	the type * to use as a loop cursor.
// @n:		another type * to use as temporary storage
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

// The inline keyword gives the compiler room to decide to inline, or
// not inline a function as it sees best.  However, as these functions
// are called in both __init and non-__init functions, if they are not
// inlined we will end up with a section mismatch error (of the type of
// freeable items not being freed).  So we must use __always_inline here
// to fix the problem.  If other functions in the future also end up in
// this situation they will also need to be annotated as __always_inline
#[inline(always)]
fn __nodes_weight(srcp: *const __SlateRecord_nodemask_types_h_17, nbits: u32) -> i32 {
    bitmap_weight(unsafe { (*srcp).bits.as_ptr() }, nbits) as i32
}

#[inline(always)]
fn __first_node(srcp: *const __SlateRecord_nodemask_types_h_17) -> u32 {
    let mut __v0: u64;
    let __UNIQUE_ID_x__46: i32 = MAX_NUMNODES;
    let __UNIQUE_ID_y__47: u64 = find_first_bit(
        unsafe { (*srcp).bits.as_ptr() },
        MAX_NUMNODES as u64,
    );
    if __types_ok__5!(__UNIQUE_ID_x__46, __UNIQUE_ID_y__47) == 0 {
        unsafe { __compiletime_assert_48() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if (__UNIQUE_ID_x__46 as u64) < __UNIQUE_ID_y__47 {
        __UNIQUE_ID_x__46 as u64
    } else {
        __UNIQUE_ID_y__47
    };
    __v0 as u32
}

#[inline(always)]
fn __next_node(n: i32, srcp: *const __SlateRecord_nodemask_types_h_17) -> u32 {
    let mut __v0: u64;
    let __UNIQUE_ID_x__49: i32 = MAX_NUMNODES;
    let __UNIQUE_ID_y__50: u64 = find_next_bit(
        unsafe { (*srcp).bits.as_ptr() },
        MAX_NUMNODES as u64,
        n.wrapping_add(1) as u64,
    );
    if __types_ok__5!(__UNIQUE_ID_x__49, __UNIQUE_ID_y__50) == 0 {
        unsafe { __compiletime_assert_51() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if (__UNIQUE_ID_x__49 as u64) < __UNIQUE_ID_y__50 {
        __UNIQUE_ID_x__49 as u64
    } else {
        __UNIQUE_ID_y__50
    };
    __v0 as u32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {}

#[inline(always)]
fn node_state(node: i32, state: u32) -> i32 {
    unsafe { node_isset!(node, node_states[state as usize]) }
}

#[inline(always)]
fn num_node_state(state: u32) -> i32 {
    unsafe { nodes_weight!(node_states[state as usize]) }
}

// for_each_cpu - iterate over every cpu in a mask
// @cpu: the (optionally unsigned) integer iterator
// @mask: the cpumask pointer
//
// After the loop, cpu is >= nr_cpu_ids.
// to_cpumask - convert a NR_CPUS bitmap to a struct cpumask *
// @bitmap: the bitmap
//
// There are a few places where cpumask_var_t isn't appropriate and
// static cpumasks must be used (eg. very early boot), yet we don't
// expose the definition of 'struct cpumask'.
//
// This does the conversion, and can be used as a constant initializer.
#[inline(always)]
fn num_online_cpus() -> u32 {
    raw_atomic_read(
        core::ptr::addr_of_mut!(__num_online_cpus) as *const __SlateRecord_types_h_188,
    ) as u32
}

#[inline(always)]
fn num_possible_cpus() -> u32 {
    unsafe { __num_possible_cpus }
}

#[inline(always)]
fn native_pause() {
    unsafe {
        core::arch::asm!("pause", options(nostack, att_syntax));
    }
}

#[inline(always)]
fn cpu_relax() {
    native_pause();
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
    __slate_bits_0: __slate_bits::__SlateBits130U0,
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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct rwsem_waiter {}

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
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_preempt_h_496 {
    lock: *mut (),
}

#[inline(always)]
fn class_preempt_destructor(_T: *mut __SlateRecord_preempt_h_496) {
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if unlikely__2!(preempt_count_dec_and_test!()) != 0 {
        unsafe {
            core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe {}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_57: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

#[inline(always)]
fn class_preempt_constructor() -> __SlateRecord_preempt_h_496 {
    let mut _t: __SlateRecord_preempt_h_496 = __SlateRecord_preempt_h_496 {
        lock: 1i32 as *mut (),
    };
    let _T: *mut __SlateRecord_preempt_h_496 = core::ptr::addr_of_mut!(_t);
    preempt_count_inc!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    return _t;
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
#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe_xol_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct alloc_tag_counters {
    bytes: u64,
    calls: u64,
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

#[inline(always)]
fn __acquire_ctx_lock__2(var: *const spinlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

#[inline(always)]
fn __acquire_shared_ctx_lock__2(var: &spinlock) {}

#[inline(always)]
fn __release_ctx_lock__2(var: &spinlock) {}

#[inline(always)]
fn __release_shared_ctx_lock__2(var: &spinlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ldt_struct {}

#[inline(always)]
fn __assume_ctx_lock__2(var: *const spinlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mem_cgroup {}

#[inline(always)]
fn __acquire_ctx_lock__3(var: &rwlock) {}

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

#[inline(always)]
fn __acquire_shared_ctx_lock__3(var: &rwlock) {}

#[inline(always)]
fn __release_ctx_lock__3(var: &rwlock) {}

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
fn __release_shared_ctx_lock__3(var: &rwlock) {}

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
fn __assume_ctx_lock__3(var: &rwlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwlock {
    raw_lock: qrwlock,
}

#[inline(always)]
fn __acquire_ctx_lock__4(var: &mutex) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__4(var: &mutex) {}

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

#[inline(always)]
fn __release_ctx_lock__4(var: &mutex) {}

#[inline(always)]
fn __release_shared_ctx_lock__4(var: &mutex) {}

#[inline(always)]
fn __assume_ctx_lock__4(var: *const mutex) {}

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
struct mutex {
    owner: __SlateRecord_types_h_195,
    wait_lock: raw_spinlock,
    osq: optimistic_spin_queue,
    first_waiter: *mut mutex_waiter,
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
struct folio_queue {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_mm_data {
    phash: futex_mm_phash,
    unlock: futex_unlock_cs_ranges,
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
struct plist_head {
    node_list: list_head,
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
struct kmem_cache {}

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
struct mnt_idmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_signal_h_23 {
    sig: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
union sigval {
    sival_int: i32,
    sival_ptr: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
struct k_sigaction {
    sa: sigaction,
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
struct tracepoint_func {
    func: *mut (),
    data: *mut (),
    prio: i32,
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
struct tracepoint_ext {
    regfunc: Option<unsafe extern "C" fn() -> i32>,
    unregfunc: Option<unsafe extern "C" fn()>,
    __slate_bits_0: __slate_bits::__SlateBits230U0,
}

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
#[inline(always)]
fn spinlock_check(lock: *mut spinlock) -> *mut raw_spinlock {
    unsafe { core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock) }
}

#[inline(always)]
fn spin_lock(lock: *mut spinlock) {
    unsafe {
        raw_spin_lock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[inline(always)]
fn spin_unlock(lock: *mut spinlock) {
    unsafe {
        raw_spin_unlock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

static class_raw_spinlock_irq_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_spinlock_h_574 {
    lock: *mut raw_spinlock,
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

#[inline(always)]
fn class_raw_spinlock_irq_destructor(_T: *mut __SlateRecord_spinlock_h_574) {
    unsafe {
        raw_spin_unlock_irq!((*_T).lock);
    }
}

#[inline(always)]
fn class_raw_spinlock_irq_lock_ptr(_T: &__SlateRecord_spinlock_h_574) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut raw_spinlock) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

#[inline(always)]
fn class_raw_spinlock_irq_constructor(
    l: *mut raw_spinlock,
) -> __SlateRecord_spinlock_h_574 {
    let mut _t: __SlateRecord_spinlock_h_574 = __SlateRecord_spinlock_h_574 {
        lock: l,
    };
    let _T: *mut __SlateRecord_spinlock_h_574 = core::ptr::addr_of_mut!(_t);
    unsafe {
        raw_spin_lock_irq!((*_T).lock);
    }
    return _t;
}

#[inline(always)]
fn __class_raw_spinlock_irq_cleanup_ctx(_T: *mut *mut __SlateRecord_spinlock_h_574) {}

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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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
struct sched_mm_cid {
    active: u32,
    cid: u32,
    node: hlist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct mm_cid_pcpu {
    cid: u32,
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
struct seqcount_raw_spinlock {
    seqcount: seqcount,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct seqcount_spinlock {
    seqcount: seqcount,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seqcount_rwlock {
    seqcount: seqcount,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct seqcount_mutex {
    seqcount: seqcount,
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

#[inline(always)]
fn __acquire_ctx_lock__5(var: &seqlock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__5(var: &seqlock) {}

#[inline(always)]
fn __release_ctx_lock__5(var: &seqlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

#[inline(always)]
fn __release_shared_ctx_lock__5(var: &seqlock) {}

#[inline(always)]
fn __assume_ctx_lock__5(var: &seqlock) {}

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
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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

// Convenience macros for the sake of wake_up():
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
struct posix_acl {}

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
    __slate_bits_0: __slate_bits::__SlateBits302U0,
    dl_timer: hrtimer,
    inactive_timer: hrtimer,
    rq: *mut rq,
    server_pick_task: Option<unsafe extern "C" fn(*mut sched_dl_entity, *mut rq_flags) -> *mut task_struct>,
    pi_se: *mut sched_dl_entity,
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
union rcu_special {
    b: __SlateRecord_sched_h_791,
    s: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_cmd {}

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
struct ns_common {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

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
struct kernfs_root {}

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

fn __mutex_init(lock: *mut mutex, name: *const u8, key: *mut lock_class_key) {
    unsafe { mutex_init_generic(lock) };
}

static class_mutex_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mutex_h_253 {
    lock: *mut mutex,
}

#[inline(always)]
fn class_mutex_destructor(_T: *mut __SlateRecord_mutex_h_253) {
    unsafe { mutex_unlock((*_T).lock) };
}

#[inline(always)]
fn class_mutex_lock_ptr(_T: &__SlateRecord_mutex_h_253) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut mutex) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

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
fn class_mutex_constructor(l: *mut mutex) -> __SlateRecord_mutex_h_253 {
    let mut _t: __SlateRecord_mutex_h_253 = __SlateRecord_mutex_h_253 {
        lock: l,
    };
    let _T: *mut __SlateRecord_mutex_h_253 = core::ptr::addr_of_mut!(_t);
    unsafe { mutex_lock((*_T).lock) };
    return _t;
}

#[inline(always)]
fn __class_mutex_cleanup_ctx(_T: *mut *mut __SlateRecord_mutex_h_253) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhash_head {
    next: *mut rhash_head,
}

fn refcount_read(r: *const refcount_struct) -> u32 {
    atomic_read(unsafe { core::ptr::addr_of!((*r).refs) }) as u32
}

fn __refcount_add_not_zero(
    i: i32,
    r: *mut refcount_struct,
    oldp: Option<&mut i32>,
) -> bool {
    let mut oldp = oldp;
    let mut old: i32 = refcount_read(r as *const refcount_struct) as i32;
    while !(old == 0) {
        if {
            let __t0 = unsafe { core::ptr::addr_of_mut!((*r).refs) };
            let __t1 = old.wrapping_add(i);
            atomic_try_cmpxchg_relaxed(__t0, &mut old, __t1)
        } {
            break;
        }
    }
    if let Some(oldp) = oldp.as_deref_mut() {
        *oldp = old;
    }
    if unlikely__2!(old < 0 || old.wrapping_add(i) < 0) != 0 {
        unsafe { refcount_warn_saturate(r, REFCOUNT_ADD_NOT_ZERO_OVF) };
    }
    old != 0
}

fn __refcount_inc_not_zero(r: *mut refcount_struct, oldp: Option<&mut i32>) -> bool {
    let mut oldp = oldp;
    __refcount_add_not_zero(1i32, r, oldp.as_deref_mut())
}

fn refcount_inc_not_zero(r: *mut refcount_struct) -> bool {
    __refcount_inc_not_zero(r, None)
}

fn __refcount_sub_and_test(
    i: i32,
    r: *mut refcount_struct,
    oldp: Option<&mut i32>,
) -> bool {
    let mut oldp = oldp;
    let old: i32 = atomic_fetch_sub_release(
        i,
        unsafe { core::ptr::addr_of_mut!((*r).refs) },
    );
    if let Some(oldp) = oldp.as_deref_mut() {
        *oldp = old;
    }
    if old > 0 && old == i {
        kcsan_rmb!();
        kcsan_rmb!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        return true;
    }
    if unlikely__2!(old <= 0 || old.wrapping_sub(i) < 0) != 0 {
        unsafe { refcount_warn_saturate(r, REFCOUNT_SUB_UAF) };
    }
    false
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
}

fn __refcount_dec_and_test(r: *mut refcount_struct, oldp: Option<&mut i32>) -> bool {
    let mut oldp = oldp;
    __refcount_sub_and_test(1i32, r, oldp.as_deref_mut())
}

fn refcount_dec_and_test(r: *mut refcount_struct) -> bool {
    __refcount_dec_and_test(r, None)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kref {
    refcount: refcount_struct,
}

#[inline(always)]
fn __acquire_ctx_lock__6(var: &__ctx_lock_RCU) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__6(var: *const __ctx_lock_RCU) {}

#[inline(always)]
fn __release_ctx_lock__6(var: &__ctx_lock_RCU) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct module_param_attrs {}

#[inline(always)]
fn __release_shared_ctx_lock__6(var: *const __ctx_lock_RCU) {}

#[inline(always)]
fn __assume_ctx_lock__6(var: &__ctx_lock_RCU) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __ctx_lock_RCU {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcu_gp_seq {
    norm: u64,
    exp: u64,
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
struct trace_eval_map {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mempolicy_h_54 {
    cpuset_mems_allowed: __SlateRecord_nodemask_types_h_17,
    user_nodemask: __SlateRecord_nodemask_types_h_17,
}

fn call_rcu_hurry(
    head: *mut callback_head,
    func: Option<unsafe extern "C" fn(*mut callback_head)>,
) {
    unsafe { call_rcu(head, func) };
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_rseq_h_79 {
    all: u32,
    __slate_anon_1: __SlateRecord_rseq_h_81,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_rseq_h_81 {
    request: u8,
    granted: u8,
    __reserved: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_vmalloc_h_53 {
    next: *mut vm_struct,
    llnode: llist_node,
}

fn rcu_read_lock_held() -> i32 {
    1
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
    unsafe {
        __acquire_shared__2!(RCU);
    }
    rcu_lock_acquire!();
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_futex_h_33 {
    i_seq: u64,
    pgoff: u64,
    offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_futex_h_39 {
    __slate_anon_0: __SlateRecord_futex_h_40,
    address: u64,
    offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_futex_h_40 {
    mm: *mut mm_struct,
    __tmp: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_futex_h_48 {
    ptr: u64,
    word: u64,
    offset: u32,
    node: u32,
}

impl __SlateRecord_futex_h_48 {
    const ZERO: Self = Self {
        ptr: 0u64,
        word: 0u64,
        offset: 0u32,
        node: 0u32,
    };
}

fn rcu_read_unlock() {
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
    rcu_lock_release!(); // Keep acq info for rls diags.
    unsafe {
        __release_shared__2!(RCU);
    }
    unsafe { __rcu_read_unlock() };
}

// The BUILD_BUG_ON() makes sure the rcu_head offset can be handled. See the
// comment of kfree_rcu() for details.
static class_rcu_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_rcupdate_h_1216 {
    lock: *mut (),
}

#[inline(always)]
fn class_rcu_destructor(_T: *mut __SlateRecord_rcupdate_h_1216) {
    rcu_read_unlock();
}

#[inline(always)]
fn class_rcu_lock_ptr(_T: &__SlateRecord_rcupdate_h_1216) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut ()) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

#[inline(always)]
fn class_rcu_constructor() -> __SlateRecord_rcupdate_h_1216 {
    let mut _t: __SlateRecord_rcupdate_h_1216 = __SlateRecord_rcupdate_h_1216 {
        lock: 1i32 as *mut (),
    };
    let _T: *mut __SlateRecord_rcupdate_h_1216 = core::ptr::addr_of_mut!(_t);
    rcu_read_lock();
    return _t;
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
struct ww_acquire_ctx {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_core_c_1877_4 {}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOWARN_BIT: u32 = 13;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const N_POSSIBLE: u32 = 0;

const PIDTYPE_PID: u32 = 0;

const REFCOUNT_ADD_NOT_ZERO_OVF: u32 = 0;

const REFCOUNT_SUB_UAF: u32 = 3;

const FAULT_FLAG_WRITE: u32 = 1;

const FOLL_WRITE: u32 = 1;

const PG_locked: u32 = 0;

const PG_swapbacked: u32 = 17;

const PG_swapcache: u32 = 10;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const FUTEX_STATE_OK: u32 = 0;

const FUTEX_STATE_EXITING: u32 = 1;

const FUTEX_STATE_DEAD: u32 = 2;

const FUTEX_READ: u32 = 0;

const FR_PERCPU: u32 = 0;

const FR_ATOMIC: u32 = 1;

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits302U0 {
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
    pub struct __SlateBits305U0 {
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
    pub struct __SlateBits122U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits130U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits596U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits669U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits607U0 {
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
    pub struct __SlateBits129U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits433U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits230U0 {
        #[bits(1)]
        pub faultable: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u64, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits97U0 {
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
    pub struct __SlateBits98U0 {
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

impl __slate_bits::__SlateBits122U0 {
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

impl __slate_bits::__SlateBits129U0 {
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

#[inline(always)]
fn __acquire_ctx_lock__7(var: &rw_semaphore) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__7(var: &rw_semaphore) {}

#[inline(always)]
fn __release_ctx_lock__7(var: &rw_semaphore) {}

#[inline(always)]
fn __release_shared_ctx_lock__7(var: &rw_semaphore) {}

#[inline(always)]
fn __assume_ctx_lock__7(var: &rw_semaphore) {}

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

// Add a ktime_t variable and a scalar nanosecond value.
// res = kt + nsval:
// Subtract a scalar nanosecod from a ktime_t variable
// res = kt - nsval:
// Map the ktime_t to timespec conversion to ns_to_timespec function
fn ktime_to_ns(kt: i64) -> i64 {
    kt
}

fn ns_to_ktime(ns: u64) -> i64 {
    ns as i64
}

core::arch::global_asm!(
    ".section\t\".initcall1.init\", \"a\"\t\t\n__initcall__kmod_core__683_2138_futex_init1:\t\t\t\n.long\t{0} - .\t\n.previous\t\t\t\t\t\n",
    sym futex_init,
    options(att_syntax),
);

// SEQCOUNT_LOCKNAME()	- Instantiate seqcount_LOCKNAME_t and helpers
// seqprop_LOCKNAME_*()	- Property accessors for seqcount_LOCKNAME_t
//
// @lockname:		"LOCKNAME" part of seqcount_LOCKNAME_t
// @locktype:		LOCKNAME canonical C data type
// @preemptible:	preemptibility of above locktype
// @lockbase:		prefix for associated lock/unlock
// 									 * Re-read the sequence counter since the (possibly			 * preempted) writer made progress.
// PREEMPT_RT relies on the above LOCK+UNLOCK
fn __seqprop_const_ptr(s: *const seqcount) -> *const seqcount {
    s
}

fn __seqprop_sequence(s: *const seqcount) -> u32 {
    let mut __v0: u32;
    let mut __v1: u32;
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_139() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of!((*s).sequence) as *const u32)
    };
    let ___p1: u32 = __v1;
    if !__native_word__3!() {
        unsafe { __compiletime_assert_140() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    __v0
}

#[inline(always)]
fn __seqprop_raw_spinlock_const_ptr(s: &seqcount_raw_spinlock) -> *const seqcount {
    core::ptr::addr_of!((*s).seqcount) as *const seqcount
}

#[inline(always)]
fn __seqprop_raw_spinlock_sequence(s: &seqcount_raw_spinlock) -> u32 {
    let mut __v0: u32;
    let mut __v1: u32;
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_141() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
        )
    };
    let ___p1: u32 = __v1;
    if !__native_word__3!() {
        unsafe { __compiletime_assert_142() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    let mut seq: u32 = __v0;
    if IS_ENABLED!() == 0 {
        return seq;
    }
    if false && unlikely!(seq & 1) != 0 {
        let mut __v2: u32;
        let mut __v3: u32;
        if !(__native_word__3!()
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_143() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = unsafe {
            core::ptr::read_volatile(
                (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
            )
        };
        let ___p1: u32 = __v3;
        if !__native_word__3!() {
            unsafe { __compiletime_assert_144() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        __v2 = ___p1;
        seq = __v2;
    }
    seq
}

#[inline(always)]
fn __seqprop_spinlock_const_ptr(s: &seqcount_spinlock) -> *const seqcount {
    core::ptr::addr_of!((*s).seqcount) as *const seqcount
}

#[inline(always)]
fn __seqprop_spinlock_sequence(s: &seqcount_spinlock) -> u32 {
    let mut __v0: u32;
    let mut __v1: u32;
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_145() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
        )
    };
    let ___p1: u32 = __v1;
    if !__native_word__3!() {
        unsafe { __compiletime_assert_146() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    let mut seq: u32 = __v0;
    if IS_ENABLED!() == 0 {
        return seq;
    }
    if false && unlikely!(seq & 1) != 0 {
        let mut __v2: u32;
        let mut __v3: u32;
        if !(__native_word__3!()
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_147() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = unsafe {
            core::ptr::read_volatile(
                (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
            )
        };
        let ___p1: u32 = __v3;
        if !__native_word__3!() {
            unsafe { __compiletime_assert_148() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        __v2 = ___p1;
        seq = __v2;
    }
    seq
}

#[inline(always)]
fn __seqprop_rwlock_const_ptr(s: &seqcount_rwlock) -> *const seqcount {
    core::ptr::addr_of!((*s).seqcount) as *const seqcount
}

#[inline(always)]
fn __seqprop_rwlock_sequence(s: &seqcount_rwlock) -> u32 {
    let mut __v0: u32;
    let mut __v1: u32;
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_149() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
        )
    };
    let ___p1: u32 = __v1;
    if !__native_word__3!() {
        unsafe { __compiletime_assert_150() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    let mut seq: u32 = __v0;
    if IS_ENABLED!() == 0 {
        return seq;
    }
    if false && unlikely!(seq & 1) != 0 {
        let mut __v2: u32;
        let mut __v3: u32;
        if !(__native_word__3!()
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_151() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = unsafe {
            core::ptr::read_volatile(
                (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
            )
        };
        let ___p1: u32 = __v3;
        if !__native_word__3!() {
            unsafe { __compiletime_assert_152() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        __v2 = ___p1;
        seq = __v2;
    }
    seq
}

#[inline(always)]
fn __seqprop_mutex_const_ptr(s: &seqcount_mutex) -> *const seqcount {
    core::ptr::addr_of!((*s).seqcount) as *const seqcount
}

#[inline(always)]
fn __seqprop_mutex_sequence(s: &seqcount_mutex) -> u32 {
    let mut __v0: u32;
    let mut __v1: u32;
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_153() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
        )
    };
    let ___p1: u32 = __v1;
    if !__native_word__3!() {
        unsafe { __compiletime_assert_154() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    let mut seq: u32 = __v0;
    if IS_ENABLED!() == 0 {
        return seq;
    }
    if true && unlikely!(seq & 1) != 0 {
        let mut __v2: u32;
        let mut __v3: u32;
        if !(__native_word__3!()
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_155() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = unsafe {
            core::ptr::read_volatile(
                (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
            )
        };
        let ___p1: u32 = __v3;
        if !__native_word__3!() {
            unsafe { __compiletime_assert_156() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        __v2 = ___p1;
        seq = __v2;
    }
    seq
}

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
fn do___read_seqcount_retry(s: *const seqcount, start: u32) -> i32 {
    kcsan_atomic_next(0i32);
    let mut __v0: u32;
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_157() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of!((*s).sequence) as *const u32)
    };
    ((__v0 != start) as i64) as i32
}

fn do_read_seqcount_retry(s: *const seqcount, start: u32) -> i32 {
    kcsan_rmb!();
    kcsan_rmb!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    do___read_seqcount_retry(s, start)
}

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

#[inline(always)]
fn __acquire_shared_ctx_lock__8(var: &srcu_struct) {}

#[inline(always)]
fn __release_ctx_lock__8(var: &srcu_struct) {}

#[inline(always)]
fn __release_shared_ctx_lock__8(var: &srcu_struct) {}

#[inline(always)]
fn __assume_ctx_lock__8(var: &srcu_struct) {}

// Values for SRCU Tree srcu_data ->srcu_reader_flavor, but also used by rcutorture.
// srcu_read_lock().
// srcu_read_lock_nmisafe().
// 					0x4		// SRCU-lite is no longer with us.
// srcu_read_lock_fast(), also NMI-safe.
// srcu_read_lock_fast_updown().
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
struct srcu_struct {
    srcu_ctrp: *mut srcu_ctr,
    sda: *mut srcu_data,
    srcu_reader_flavor: u8,
    dep_map: lockdep_map,
    srcu_sup: *mut srcu_usage,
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
    __slate_bits_0: __slate_bits::__SlateBits433U0,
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
    if !(__native_word!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_191() };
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

// folio_page - Return a page from a folio.
// @folio: The folio.
// @n: The page number to return.
//
// @n is relative to the start of the folio.  This function does not
// check that the page number lies within @folio; the caller is presumed
// to have a reference to the page.
fn const_folio_flags(folio: *const folio, n: u32) -> *const u64 {
    let page: *const page = unsafe { core::ptr::addr_of!((*folio).__slate_anon_0.page) };
    VM_BUG_ON_PGFLAGS!();
    VM_BUG_ON_PGFLAGS!();
    unsafe { core::ptr::addr_of!((*page.wrapping_offset(n as isize)).flags.f) }
}

fn folio_flags(folio: *mut folio, n: u32) -> *mut u64 {
    let page: *mut page = unsafe {
        core::ptr::addr_of_mut!((*folio).__slate_anon_0.page)
    };
    VM_BUG_ON_PGFLAGS!();
    VM_BUG_ON_PGFLAGS!();
    unsafe { core::ptr::addr_of_mut!((*page.wrapping_offset(n as isize)).flags.f) }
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
#[inline(always)]
fn folio_test_swapbacked(folio: *const folio) -> bool {
    test_bit__5!(PG_swapbacked as i32, const_folio_flags(folio, 0u32)) != 0
}

#[inline(always)]
fn folio_test_swapcache(folio: *const folio) -> bool {
    folio_test_swapbacked(folio)
        && test_bit__5!(PG_swapcache as i32, const_folio_flags(folio, 0u32)) != 0
}

#[inline(always)]
fn folio_test_anon(folio: *const folio) -> bool {
    (unsafe { (*folio).__slate_anon_0.__slate_anon_0.mapping as u64 })
        & (FOLIO_MAPPING_ANON as u64) != 0
}

#[inline(always)]
fn __acquire_ctx_lock__9(var: &local_lock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__9(var: &local_lock) {}

#[inline(always)]
fn __release_ctx_lock__9(var: &local_lock) {}

#[inline(always)]
fn __release_shared_ctx_lock__9(var: &local_lock) {}

#[inline(always)]
fn __assume_ctx_lock__9(var: &local_lock) {}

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

#[inline(always)]
fn __assume_ctx_lock__10(var: &local_trylock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct local_trylock {
    acquired: u8,
}

fn numa_node_id() -> i32 {
    let mut __v0: i32;
    let mut pscr_ret__: i32 = 0;
    __verify_pcpu_ptr!();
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
                        sym numa_node,
                        options(pure, readonly, nostack, att_syntax),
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
                    sym numa_node,
                    options(pure, readonly, nostack, att_syntax),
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
                    sym numa_node,
                    options(pure, readonly, nostack, att_syntax),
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
                    sym numa_node,
                    options(pure, readonly, nostack, att_syntax),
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
    __v0
}

fn mmget(mm: *mut mm_struct) {
    atomic_inc(unsafe { core::ptr::addr_of_mut!((*mm).__slate_anon_0.mm_users) });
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
// XA_STATE() - Declare an XArray operation state.
// @name: Name of this operation state (usually xas).
// @array: Array to operate on.
// @index: Initial index of interest.
//
// Declare and initialise an xa_state on the stack.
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

#[inline(always)]
fn __acquire_ctx_lock__11(var: &__context_bitlock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__11(var: &__context_bitlock) {}

#[inline(always)]
fn __release_ctx_lock__11(var: &__context_bitlock) {}

#[inline(always)]
fn __release_shared_ctx_lock__11(var: &__context_bitlock) {}

#[inline(always)]
fn __assume_ctx_lock__11(var: &__context_bitlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __context_bitlock {}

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
fn __mmap_lock_trace_start_locking(mm: *mut mm_struct, write: bool) {
    if tracepoint_enabled__4!() != 0 {
        unsafe { __mmap_lock_do_trace_start_locking(mm, write) };
    }
}

fn __mmap_lock_trace_acquire_returned(mm: *mut mm_struct, write: bool, success: bool) {
    if tracepoint_enabled__3!() != 0 {
        unsafe { __mmap_lock_do_trace_acquire_returned(mm, write, success) };
    }
}

fn __mmap_lock_trace_released(mm: *mut mm_struct, write: bool) {
    if tracepoint_enabled__5!() != 0 {
        unsafe { __mmap_lock_do_trace_released(mm, write) };
    }
}

// VMA locks do not behave like most ordinary locks found in the kernel, so we
// cannot quite have full lockdep tracking in the way we would ideally prefer.
//
// Read locks act as shared locks which exclude an exclusive lock being
// taken. We therefore mark these accordingly on read lock acquire/release.
//
// Write locks are acquired exclusively per-VMA, but released in a shared
// fashion, that is upon vma_end_write_all(), we update the mmap's seqcount such
// that write lock is released.
//
// We therefore cannot track write locks per-VMA, nor do we try. Mitigating this
// is the fact that, of course, we do lockdep-track the mmap lock rwsem which
// must be held when taking a VMA write lock.
//
// We do, however, want to indicate that during either acquisition of a VMA
// write lock or detachment of a VMA that we require the lock held be exclusive,
// so we utilise lockdep to do so.
fn mmap_lock_speculate_try_begin(mm: *mut mm_struct, seq: *mut u32) -> bool {
    // Since mmap_lock is a sleeping lock, and waiting for it to become
    // unlocked is more or less equivalent with taking it ourselves, don't
    // bother with the speculative path if mmap_lock is already write-locked
    // and take the slow path, which takes the lock.
    unsafe {
        raw_seqcount_try_begin!(
            core::ptr::addr_of_mut!((*mm).__slate_anon_0.mm_lock_seq),
            *seq
        )
    }
}

fn mmap_lock_speculate_retry(mm: *mut mm_struct, seq: u32) -> bool {
    (unsafe {
        read_seqcount_retry__2!(
            core::ptr::addr_of_mut!((*mm).__slate_anon_0.mm_lock_seq),
            seq
        )
    }) != 0
}

fn mmap_read_lock(mm: *mut mm_struct) {
    __mmap_lock_trace_start_locking(mm, false);
    unsafe { down_read(core::ptr::addr_of_mut!((*mm).__slate_anon_0.mmap_lock)) };
    __mmap_lock_trace_acquire_returned(mm, false, true);
}

fn mmap_read_unlock(mm: *mut mm_struct) {
    __mmap_lock_trace_released(mm, false);
    unsafe { up_read(core::ptr::addr_of_mut!((*mm).__slate_anon_0.mmap_lock)) };
}

#[inline(always)]
fn class_mmap_read_lock_destructor(p: *mut *mut mm_struct) {
    let _T: *mut mm_struct = unsafe { *p };
    mmap_read_unlock(_T);
}

#[inline(always)]
fn class_mmap_read_lock_constructor(_T: *mut mm_struct) -> *mut mm_struct {
    let mut __v0: *mut mm_struct;
    mmap_read_lock(_T);
    __v0 = _T;
    let t: *mut mm_struct = __v0;
    t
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
struct exception_table_entry {
    insn: i32,
    fixup: i32,
    data: i32,
}

#[unsafe(link_section = ".text.slate_distinct.futex_core.__runtime_fixup_ptr")]
extern "C" fn __runtime_fixup_ptr(r#where: *mut (), val: u64) {
    unsafe {
        *(r#where as *mut u64) = val;
    }
}

#[unsafe(link_section = ".text.slate_distinct.futex_core.__runtime_fixup_shift")]
extern "C" fn __runtime_fixup_shift(r#where: *mut (), val: u64) {
    unsafe {
        *(r#where as *mut u8) = val as u8;
    }
}

#[unsafe(link_section = ".text.slate_distinct.futex_core.__runtime_fixup_mask")]
extern "C" fn __runtime_fixup_mask(r#where: *mut (), val: u64) {
    unsafe {
        *(r#where as *mut u32) = val as u32;
    }
}

fn runtime_const_fixup(
    r#fn: Option<unsafe extern "C" fn(*mut (), u64)>,
    val: u64,
    mut start: *mut i32,
    end: *mut i32,
) {
    while start < end {
        unsafe {
            r#fn
                .unwrap()(
                ((start as *mut ()) as *const u8).wrapping_offset(*start as isize)
                    as *mut (),
                val,
            )
        };
        start = start.wrapping_offset(1 as isize);
    }
}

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
// eval x once
// eval ptr once
#[repr(C)]
#[derive(Clone, Copy)]
struct __large_struct {
    buf: [u64; 100],
}

// Tell gcc we read from memory instead of writing: this is because
// we do not write to any memory gcc knows about, so there are no
// aliasing issues.
#[inline(always)]
fn user_access_begin(ptr: *const (), len: u64) -> bool {
    if unlikely__2!(!(access_ok!(ptr, len) != 0)) != 0 {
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

fn pagefault_disable() {
    pagefault_disabled_inc();
    // make sure to have issued the store before a pagefault
    // can hit.
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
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
#[inline(always)]
fn __scoped_user_read_access_end(p: *const ()) {
    __uaccess_end!();
}

#[inline(always)]
fn __scoped_user_write_access_end(p: *const ()) {
    __uaccess_end!();
}

#[inline(always)]
fn __scoped_user_rw_access_end(p: *const ()) {
    user_access_end!();
}

// __scoped_user_access_begin - Start a scoped user access
// @mode:	The mode of the access class (read, write, rw)
// @uptr:	The pointer to access user space memory
// @size:	Size of the access
// @elbl:	Error label to goto when the access region is rejected
//
// Internal helper for __scoped_user_access(). Don't use directly.
// __scoped_user_access - Open a scope for user access
// @mode:	The mode of the access class (read, write, rw)
// @uptr:	The pointer to access user space memory
// @size:	Size of the access
// @elbl:	Error label to goto when the access region is rejected. It
// 		must be placed outside the scope
//
// If the user access function inside the scope requires a fault label, it
// can use @elbl or a different label outside the scope, which requires
// that user access which is implemented with ASM GOTO has been properly
// wrapped. See unsafe_get_user() for reference.
//
// 	scoped_user_rw_access(ptr, efault) {
// 		unsafe_get_user(rval, &ptr->rval, efault);
// 		unsafe_put_user(wval, &ptr->wval, efault);
// 	}
// 	return 0;
//  efault:
// 	return -EFAULT;
//
// The scope is internally implemented as a autoterminating nested for()
// loop, which can be left with 'return', 'break' and 'goto' at any
// point.
//
// When the scope is left user_##@_mode##_access_end() is automatically
// invoked.
//
// When the architecture supports masked user access and the access region
// which is determined by @uptr and @size is not a valid user space
// address, i.e. < TASK_SIZE, the scope sets the pointer to a faulting user
// space address and does not terminate early. This optimizes for the good
// case and lets the performance uncritical bad case go through the fault.
//
// The eventual modification of the pointer is limited to the scope.
// Outside of the scope the original pointer value is unmodified, so that
// the original pointer value is available for diagnostic purposes in an
// out of scope fault path.
//
// Nesting scoped user access into a user access scope is invalid and fails
// the build. Nesting into other guards, e.g. pagefault is safe.
//
// The masked variant does not check the size of the access and relies on a
// mapping hole (e.g. guard page) to catch an out of range pointer, the
// first access to user memory inside the scope has to be within
// @uptr ... @uptr + PAGE_SIZE - 1
//
// Don't use directly. Use scoped_masked_user_$MODE_access() instead.
// Force modified pointer usage within the scope
// scoped_user_read_access_size - Start a scoped user read access with given size
// @usrc:	Pointer to the user space address to read from
// @size:	Size of the access starting from @usrc
// @elbl:	Error label to goto when the access region is rejected
//
// For further information see __scoped_user_access() above.
// scoped_user_read_access - Start a scoped user read access
// @usrc:	Pointer to the user space address to read from
// @elbl:	Error label to goto when the access region is rejected
//
// The size of the access starting from @usrc is determined via sizeof(*@usrc)).
//
// For further information see __scoped_user_access() above.
// scoped_user_write_access_size - Start a scoped user write access with given size
// @udst:	Pointer to the user space address to write to
// @size:	Size of the access starting from @udst
// @elbl:	Error label to goto when the access region is rejected
//
// For further information see __scoped_user_access() above.
// scoped_user_write_access - Start a scoped user write access
// @udst:	Pointer to the user space address to write to
// @elbl:	Error label to goto when the access region is rejected
//
// The size of the access starting from @udst is determined via sizeof(*@udst)).
//
// For further information see __scoped_user_access() above.
// scoped_user_rw_access_size - Start a scoped user read/write access with given size
// @uptr:	Pointer to the user space address to read from and write to
// @size:	Size of the access starting from @uptr
// @elbl:	Error label to goto when the access region is rejected
//
// For further information see __scoped_user_access() above.
// scoped_user_rw_access - Start a scoped user read/write access
// @uptr:	Pointer to the user space address to read from and write to
// @elbl:	Error label to goto when the access region is rejected
//
// The size of the access starting from @uptr is determined via sizeof(*@uptr)).
//
// For further information see __scoped_user_access() above.
// get_user_inline - Read user data inlined
// @val:	The variable to store the value read from user memory
// @usrc:	Pointer to the user space memory to read from
//
// Return: 0 if successful, -EFAULT when faulted
//
// Inlined variant of get_user(). Only use when there is a demonstrable
// performance reason.
// put_user_inline - Write to user memory inlined
// @val:	The value to write
// @udst:	Pointer to the user space memory to write to
//
// Return: 0 if successful, -EFAULT when faulted
//
// Inlined variant of put_user(). Only use when there is a demonstrable
// performance reason.
fn put_task_struct(t: *mut task_struct) {
    if !refcount_dec_and_test(unsafe { core::ptr::addr_of_mut!((*t).usage) }) {
        return;
    }
    // Under PREEMPT_RT, we can't call __put_task_struct
    // in atomic context because it will indirectly
    // acquire sleeping locks. The same is true if the
    // current process has a mutex enqueued (blocked on
    // a PI chain).
    //
    // In !RT, it is always safe to call __put_task_struct().
    // Though, in order to simplify the code, resort to the
    // deferred call too.
    //
    // call_rcu() will schedule __put_task_struct_rcu_cb()
    // to be called in process context.
    //
    // __put_task_struct() is called when
    // refcount_dec_and_test(&t->usage) succeeds.
    //
    // This means that it can't "conflict" with
    // put_task_struct_rcu_user() which abuses ->rcu the same
    // way; rcu_users has a reference so task->usage can't be
    // zero after rcu_users 1 -> 0 transition.
    //
    // delayed_free_task() also uses ->rcu, but it is only called
    // when it fails to fork a process. Therefore, there is no
    // way it can conflict with __put_task_struct().
    unsafe {
        call_rcu(
            core::ptr::addr_of_mut!((*t).rcu),
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut callback_head)>>(
                __put_task_struct_rcu_cb as *const (),
            ),
        )
    };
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

fn task_pid_vnr(tsk: *mut task_struct) -> i32 {
    unsafe { __task_pid_nr_ns(tsk, PIDTYPE_PID, core::ptr::null_mut::<pid_namespace>()) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_sleeper {
    timer: hrtimer,
    task: *mut task_struct,
}

fn hrtimer_set_expires_range_ns(timer: *mut hrtimer, time: i64, delta: u64) {
    unsafe {
        (*timer)._softexpires = time;
        (*timer).node.expires = ktime_add_safe(time, ns_to_ktime(delta));
    }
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
    __slate_bits_0: __slate_bits::__SlateBits305U0,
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
fn get_nr_threads(task: *mut task_struct) -> i32 {
    unsafe { (*(*task).signal).nr_threads }
}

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
struct wait_bit_key {
    flags: *mut u64,
    bit_nr: i32,
    timeout: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_bit_queue_entry {
    key: wait_bit_key,
    wq_entry: wait_queue_entry,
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
    if !(__native_word__7!()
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
    __slate_bits_0: __slate_bits::__SlateBits596U0,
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
            unsafe { __compiletime_assert_392() };
            unsafe { core::hint::unreachable_unchecked() };
        }
    } else {
        unsafe {
            core::arch::asm!(
                "393: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 393b - ., 3; .popsection\n# {0}",
                const 393i32,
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
// __alloc_flex - Allocate an object that has a trailing flexible array
// @KMALLOC: kmalloc wrapper function to use for allocation.
// @GFP: GFP flags for the allocation.
// @TYPE: type of structure to allocate space for.
// @FAM: The name of the flexible array member of @TYPE structure.
// @COUNT: how many @FAM elements to allocate space for.
//
// Returns: Newly allocated pointer to @TYPE with @COUNT-many trailing
// @FAM elements, or NULL on failure or if @COUNT cannot be represented
// by the member of @TYPE that counts the @FAM elements (annotated via
// __counted_by()).
fn _kzalloc_noprof(size: u64, flags: u32, token: __SlateRecord_slab_h_532) -> *mut () {
    _kmalloc_noprof(size, flags | __GFP_ZERO!(), token)
}

#[inline(always)]
fn __free_kvfree(p: *mut ()) {
    let _T: *mut () = unsafe { *(p as *mut *mut ()) };
    if !IS_ERR_OR_NULL(_T as *const ()) {
        unsafe { kvfree(_T as *const ()) };
    }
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

fn compat_ptr(uptr: u32) -> *mut () {
    (uptr as u64) as *mut ()
}

fn ptr_to_compat(uptr: *mut ()) -> u32 {
    (uptr as u64) as u32
}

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

#[inline(always)]
fn __acquire_ctx_lock__12(var: &debugfs_cancellation) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__12(var: &debugfs_cancellation) {}

#[inline(always)]
fn __release_ctx_lock__12(var: &debugfs_cancellation) {}

#[inline(always)]
fn __release_shared_ctx_lock__12(var: &debugfs_cancellation) {}

#[inline(always)]
fn __assume_ctx_lock__12(var: &debugfs_cancellation) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct debugfs_cancellation {
    list: list_head,
    cancel: Option<unsafe extern "C" fn(*mut dentry, *mut ())>,
    cancel_data: *mut (),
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

fn __page_ref_mod_and_test(page: *mut page, v: i32, ret: i32) {}

fn page_ref_count(page: *const page) -> i32 {
    atomic_read(unsafe { core::ptr::addr_of!((*page)._refcount) })
}

fn page_ref_dec_and_test(page: *mut page) -> i32 {
    let ret: i32 = atomic_dec_and_test(
        unsafe { core::ptr::addr_of_mut!((*page)._refcount) },
    ) as i32;
    if page_ref_tracepoint_active!() != 0 {
        __page_ref_mod_and_test(page, -1i32, ret);
    }
    ret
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

#[repr(C)]
#[derive(Clone, Copy)]
struct cacheinfo {
    id: u32,
    r#type: u32,
    level: u32,
    coherency_line_size: u32,
    number_of_sets: u32,
    ways_of_associativity: u32,
    physical_line_partition: u32,
    size: u32,
    shared_cpu_map: cpumask,
    attributes: u32,
    fw_token: *mut (),
    disable_sysfs: bool,
    r#priv: *mut (),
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
    __slate_bits_0: __slate_bits::__SlateBits669U0,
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
    __slate_bits_0: __slate_bits::__SlateBits607U0,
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
fn put_page_testzero(page: *mut page) -> i32 {
    VM_BUG_ON_PAGE!();
    page_ref_dec_and_test(page)
}

fn folio_put_testzero(folio: *mut folio) -> i32 {
    put_page_testzero(unsafe { core::ptr::addr_of_mut!((*folio).__slate_anon_0.page) })
}

// 127: arbitrary random number, small enough to assemble well
fn folio_put(folio: *mut folio) {
    if folio_put_testzero(folio) != 0 {
        unsafe { __folio_put(folio) };
    }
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
fn vma_lookup(mm: *mut mm_struct, addr: u64) -> *mut vm_area_struct {
    unsafe {
        mtree_load(core::ptr::addr_of_mut!((*mm).__slate_anon_0.mm_mt), addr)
            as *mut vm_area_struct
    }
}

// Mask used for checking in page_pool_page_is_pp() below. page->pp_magic is
// OR'ed with PP_SIGNATURE after the allocation in order to preserve bit 0 for
// the head page of compound page and bit 1 for pfmemalloc page, as well as the
// bits used for the DMA index. page_is_pfmemalloc() is checked in
// __page_pool_put_page() to avoid recycling the pfmemalloc page.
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

fn page_pgoff(folio: *const folio, page: *const page) -> u64 {
    unsafe {
        (*folio).__slate_anon_0.__slate_anon_0.__slate_anon_3.index
            .wrapping_add(folio_page_idx(folio, page))
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_page_queue {
    folio: *mut folio,
    bit_nr: i32,
    wait: wait_queue_entry,
}

fn folio_trylock(folio: *mut folio) -> bool {
    likely!(!test_and_set_bit_lock(PG_locked as i64, folio_flags(folio, 0u32))) != 0
}

fn folio_lock(folio: *mut folio) {
    might_sleep!();
    if !folio_trylock(folio) {
        unsafe { __folio_lock(folio) };
    }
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

#[repr(C)]
#[derive(Clone, Copy)]
struct mempolicy {
    refcnt: __SlateRecord_types_h_188,
    mode: u16,
    flags: u16,
    nodes: __SlateRecord_nodemask_types_h_17,
    home_node: i32,
    w: __SlateRecord_mempolicy_h_54,
    rcu: callback_head,
}

fn plist_head_init(head: *mut plist_head) {
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*head).node_list) });
}

fn plist_node_init(node: *mut plist_node, prio: i32) {
    unsafe {
        (*node).prio = prio;
    }
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*node).prio_list) });
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*node).node_list) });
}

// plist_for_each_entry	- iterate over list of given type
// @pos:	the type * to use as a loop counter
// @head:	the head for your list
// @mem:	the name of the list_head within the struct
// plist_for_each_entry_safe - iterate safely over list of given type
// @pos:	the type * to use as a loop counter
// @n:		another type * to use as temporary storage
// @head:	the head for your list
// @m:		the name of the list_head within the struct
//
// Iterate over list of given type, safe against removal of list entry.
fn plist_node_empty(node: *const plist_node) -> i32 {
    list_empty(unsafe { core::ptr::addr_of!((*node).node_list) })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq_slice_ctrl {
    __slate_anon_0: __SlateRecord_rseq_h_79,
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct rseq {
    cpu_id_start: u32,
    cpu_id: u32,
    rseq_cs: u64,
    flags: u32,
    node_id: u32,
    mm_cid: u32,
    slice_ctrl: rseq_slice_ctrl,
    __reserved: u8,
    end: [u8; 0],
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

fn kmemleak_not_leak(ptr: *const ()) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list {
    next: *mut robust_list,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {
    list: robust_list,
    futex_offset: i64,
    list_op_pending: *mut robust_list,
}

// *(int *)UADDR2 = OPARG;
// *(int *)UADDR2 += OPARG;
// *(int *)UADDR2 |= OPARG;
// *(int *)UADDR2 &= ~OPARG;
// *(int *)UADDR2 ^= OPARG;
#[repr(C)]
#[derive(Clone, Copy)]
union futex_key {
    shared: __SlateRecord_futex_h_33,
    private: __SlateRecord_futex_h_39,
    both: __SlateRecord_futex_h_48,
}

#[unsafe(no_mangle)]
extern "C" fn futex_hash_allocate_default() -> i32 {
    let mut threads: u32 = 0;
    let mut buckets: u32 = 0;
    let mut current_buckets: u32 = 0;
    let mut fph: *mut futex_private_hash = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(unsafe { (*get_current()).mm }) {
        return 0;
    }
    {
        let mut scope: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_rcu_lock_ptr(&scope))
            || !__is_cond_ptr__2!() {
            if false {
                break;
            } else {
                threads = min_t__4!(
                    u32,
                    get_nr_threads(get_current()),
                    num_online_cpus()
                );
                let mut __v3: *mut futex_private_hash;
                let mut __v4: *mut futex_private_hash;
                if !(__native_word__26!()
                    || ((const { core::mem::size_of::<*mut futex_private_hash>() })
                        as u64) == ((const { core::mem::size_of::<i64>() }) as u64)) {
                    unsafe { __compiletime_assert_669() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v4 = unsafe {
                    core::ptr::read_volatile(
                        core::ptr::addr_of_mut!((*(*get_current()).mm).__slate_anon_0.futex.phash.hash)
                            as *const *mut futex_private_hash,
                    )
                };
                let __UNIQUE_ID_rcu_668: *mut futex_private_hash = __v4;
                RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
                __v3 = __UNIQUE_ID_rcu_668;
                fph = __v3;
                if !::slate_support::opaque_is_null(fph) {
                    if unsafe { (*fph).custom } {
                        return 0;
                    }
                    current_buckets = unsafe { (*fph).hash_mask.wrapping_add(1) };
                }
            }
            break;
        }
    }
    // The default allocation will remain within
    //   16 <= threads * 4 <= global hash size
    buckets = roundup_pow_of_two__2!(4u32.wrapping_mul(threads)) as u32;
    let mut __v7: u32;
    let __UNIQUE_ID_v__670: u32 = buckets;
    let __UNIQUE_ID_l__671: i32 = 16;
    let __UNIQUE_ID_h__672: u32 = unsafe { __futex_mask.wrapping_add(1) };
    if statically_true!((__UNIQUE_ID_l__671 as u32) > __UNIQUE_ID_h__672) {
        unsafe { __compiletime_assert_673() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if __types_ok3__8!(__UNIQUE_ID_v__670, __UNIQUE_ID_l__671, __UNIQUE_ID_h__672) == 0 {
        unsafe { __compiletime_assert_674() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v7 = if __UNIQUE_ID_v__670 >= __UNIQUE_ID_h__672 {
        __UNIQUE_ID_h__672
    } else if __UNIQUE_ID_v__670 <= (__UNIQUE_ID_l__671 as u32) {
        __UNIQUE_ID_l__671 as u32
    } else {
        __UNIQUE_ID_v__670
    };
    buckets = __v7;
    if current_buckets >= buckets {
        return 0;
    }
    futex_hash_allocate(buckets, 0u32)
}

#[unsafe(no_mangle)]
extern "C" fn futex_hash_free(mm: *mut mm_struct) {
    let mut fph: *mut futex_private_hash = core::ptr::null_mut();
    unsafe { free_percpu((*mm).__slate_anon_0.futex.phash.r#ref as *mut ()) };
    unsafe { kvfree((*mm).__slate_anon_0.futex.phash.hash_new as *const ()) };
    let mut __v0: *mut futex_private_hash;
    let mut __v1: *mut futex_private_hash;
    if !(__native_word__26!()
        || ((const { core::mem::size_of::<*mut futex_private_hash>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_655() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.hash)
                as *const *mut futex_private_hash,
        )
    };
    let __UNIQUE_ID_rcu_654: *mut futex_private_hash = __v1;
    __v0 = __UNIQUE_ID_rcu_654;
    fph = __v0;
    unsafe { kvfree(fph as *const ()) };
}

#[inline(always)]
fn x86_futex_robust_unlock_get_pop(regs: *mut pt_regs) -> *mut () {
    // If ZF is set then the cmpxchg succeeded and the pending op pointer
    // needs to be cleared.
    if (unsafe { (*regs).flags }) & X86_EFLAGS_ZF!() != 0 {
        unsafe { (*regs).dx as *mut () }
    } else {
        core::ptr::null_mut::<()>()
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex_base {
    wait_lock: raw_spinlock,
    waiters: rb_root_cached,
    owner: *mut task_struct,
}

#[inline(always)]
fn __acquire_ctx_lock__13(var: &rt_mutex) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__13(var: &rt_mutex) {}

#[inline(always)]
fn __release_ctx_lock__13(var: &rt_mutex) {}

#[inline(always)]
fn __release_shared_ctx_lock__13(var: &rt_mutex) {}

#[inline(always)]
fn __assume_ctx_lock__13(var: &rt_mutex) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex {
    rtmutex: rt_mutex_base,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wake_q_head {
    first: *mut wake_q_node,
    lastp: *mut *mut wake_q_node,
}

fn futex_atomic_cmpxchg_inatomic(
    uval: &mut u32,
    uaddr: *mut u32,
    mut oldval: u32,
    newval: u32,
) -> i32 {
    let mut ret: i32 = 0;
    '__slate_break_0: {
        let mut done: bool = false;
        while !done {
            let mut __v1: *mut u32;
            let mut __retptr: *mut u32 = core::ptr::null_mut();
            if can_do_masked_user_access!() != 0 {
                let mut __v2: *mut u32;
                let mut __masked_ptr: *mut u32 = uaddr;
                __masked_ptr = mask_user_address(__masked_ptr as *const ()) as *mut u32;
                __uaccess_begin!();
                __v2 = __masked_ptr;
                __retptr = __v2;
            } else {
                __retptr = uaddr;
                if !user_access_begin!(uaddr, core::mem::size_of::<u32>() as u64) {
                    break '__slate_break_0;
                }
            }
            __v1 = __retptr;
            let _tmpptr: *mut u32 = __v1;
            while !done {
                {
                    let mut uaddr: *mut u32 = _tmpptr;
                    let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(uaddr) as *mut _;
                    let __slate_cleanup_3 = ::slate_support::Guard(
                        &mut || __scoped_user_rw_access_end(
                            __slate_cleanup_ptr_3 as *mut _,
                        ),
                    );
                    while !done {
                        unsafe {
                            core::arch::asm!(
                                "\n1:\tlock cmpxchgl {2:e}, ({1:r})\n2:\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long (2b) - .\n.macro extable_type_reg type:req reg:req\n.set .Lfound, 0\n.set .Lregnr, 0\n.irp rs,rax,rcx,rdx,rbx,rsp,rbp,rsi,rdi,r8,r9,r10,r11,r12,r13,r14,r15\n.ifc \\reg, %\\rs\n.set .Lfound, .Lfound+1\n.long \\type + (.Lregnr << 8)\n.endif\n.set .Lregnr, .Lregnr+1\n.endr\n.set .Lregnr, 0\n.irp rs,eax,ecx,edx,ebx,esp,ebp,esi,edi,r8d,r9d,r10d,r11d,r12d,r13d,r14d,r15d\n.ifc \\reg, %\\rs\n.set .Lfound, .Lfound+1\n.long \\type + (.Lregnr << 8)\n.endif\n.set .Lregnr, .Lregnr+1\n.endr\n.if (.Lfound != 1)\n.error \"extable_type_reg: bad register argument\"\n.endif\n.endm\nextable_type_reg reg={0:e}, type=(17 | ((-14) << 16)) \n.purgem extable_type_reg\n .popsection\n",
                                inlateout(reg) ret => ret,
                                in(reg) uaddr,
                                in(reg) newval,
                                inlateout("ax") oldval => oldval,
                                options(nostack, att_syntax),
                            );
                        }
                        *uval = oldval;
                        done = true;
                    }
                }
                done = true;
            }
            done = true;
        }
        return ret;
    }
    EFAULT.wrapping_neg()
}

fn futex_size(flags: u32) -> u32 {
    (1i32 << (flags & (FLAGS_SIZE_MASK as u32))) as u32
}

fn should_fail_futex(fshared: bool) -> bool {
    false
}

fn futex_key_is_private(key: *mut futex_key) -> bool {
    // Relies on get_futex_key() to set either bit for shared
    // futexes -- see comment with union futex_key.
    (unsafe { (*key).both.offset }) & ((FUT_OFF_INODE | FUT_OFF_MMSHARED) as u32) == 0
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct futex_hash_bucket {
    waiters: __SlateRecord_types_h_188,
    lock: spinlock,
    chain: plist_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {
    list: list_head,
    pi_mutex: rt_mutex_base,
    owner: *mut task_struct,
    refcount: refcount_struct,
    key: futex_key,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_q {
    list: plist_node,
    task: *mut task_struct,
    lock_ptr: *mut spinlock,
    wake: Option<unsafe extern "C" fn(*mut wake_q_head, *mut futex_q)>,
    wake_data: *mut (),
    key: futex_key,
    pi_state: *mut futex_pi_state,
    rt_waiter: *mut rt_mutex_waiter,
    requeue_pi_key: *mut futex_key,
    bitset: u32,
    requeue_state: __SlateRecord_types_h_188,
    drop_fph: *mut futex_private_hash,
}

#[unsafe(no_mangle)]
extern "C" fn get_futex_key(
    uaddr: *mut u32,
    flags: u32,
    key: *mut futex_key,
    rw: u32,
) -> i32 {
    let mut address: u64 = uaddr as u64;
    let mm: *mut mm_struct = unsafe { (*get_current()).mm };
    let mut page: *mut page = core::ptr::null_mut();
    let mut folio: *mut folio = core::ptr::null_mut();
    let mut mapping: *mut address_space = core::ptr::null_mut();
    let mut node: i32 = 0;
    let mut err: i32 = 0;
    let mut size: i32 = 0;
    let mut ro: bool = false;
    let mut node_updated: bool = false;
    let mut fshared: bool = false;
    fshared = flags & (FLAGS_SHARED as u32) != 0;
    size = futex_size(flags) as i32;
    if flags & (FLAGS_NUMA as u32) != 0 {
        size = size.wrapping_mul(2);
    }
    // The futex address must be "naturally" aligned.
    unsafe {
        (*key).both.offset = (address % PAGE_SIZE!()) as u32;
    }
    if unlikely__2!(address & (size.wrapping_sub(1) as u64) != 0) != 0 {
        return EINVAL.wrapping_neg();
    }
    address = address.wrapping_sub(unsafe { (*key).both.offset as u64 });
    if unlikely__2!(!(access_ok__2!(uaddr, size) != 0)) != 0 {
        return EFAULT.wrapping_neg();
    }
    if unlikely__2!(should_fail_futex(fshared)) != 0 {
        return EFAULT.wrapping_neg();
    }
    node = FUTEX_NO_NODE!();
    let mut inode: *mut inode = core::ptr::null_mut();
    let mut shmem_swizzled: bool = false;
    let mut __x: u32 = 0;
    let mut _tmpdst_1: core::mem::MaybeUninit<*mut u32> = core::mem::MaybeUninit::uninit();
    let __slate_slot_3: *mut *mut u32 = core::ptr::addr_of_mut!(_tmpdst_1)
        as *mut *mut u32;
    let mut __retptr_1: *mut u32 = core::ptr::null_mut();
    let mut __v7: bool = false;
    let mut naddr_1: *mut u32 = core::ptr::null_mut();
    let mut __v8: bool = false;
    let mut x_u8__: u8 = 0;
    let mut __gu_val: u32 = 0;
    let mut _tmpsrc_1: core::mem::MaybeUninit<*mut u32> = core::mem::MaybeUninit::uninit();
    let __slate_slot_9: *mut *mut u32 = core::ptr::addr_of_mut!(_tmpsrc_1)
        as *mut *mut u32;
    let mut __retptr: *mut u32 = core::ptr::null_mut();
    let __slate_cleanup_ptr_9 = __slate_slot_9;
    let __slate_cleanup_armed_9 = core::cell::Cell::new(false);
    let __slate_cleanup_9 = ::slate_support::Guard(
        &mut || {
            if __slate_cleanup_armed_9.get() {
                unsafe {
                    __scoped_user_read_access_end(__slate_cleanup_ptr_9 as *mut _)
                };
            }
        },
    );
    let __slate_cleanup_ptr_3 = __slate_slot_3;
    let __slate_cleanup_armed_3 = core::cell::Cell::new(false);
    let __slate_cleanup_3 = ::slate_support::Guard(
        &mut || {
            if __slate_cleanup_armed_3.get() {
                unsafe {
                    __scoped_user_write_access_end(__slate_cleanup_ptr_3 as *mut _)
                };
            }
        },
    );
    if flags & (FLAGS_NUMA as u32) != 0 {
        let naddr: *mut u32 = unsafe {
            (((uaddr as *mut ()) as *const u8).wrapping_offset((size / 2) as isize)
                as *mut ()) as *mut u32
        };
        let _tmpsrc: *mut u32 = naddr;
        let mut _ret: i32 = 0;
        let mut done: bool = false;
        '__join_51: {
            '__join_52: {
                '__join_60: {
                    while !done {
                        let __slate_auto_bytes = (core::ptr::addr_of_mut!(__retptr)
                            as *mut *mut u32) as *mut u8;
                        unsafe {
                            core::ptr::write_bytes(
                                __slate_auto_bytes.add(0usize),
                                0u8,
                                8usize,
                            )
                        };
                        let mut __masked_ptr: *mut u32 = _tmpsrc;
                        __masked_ptr = mask_user_address(__masked_ptr as *const ())
                            as *mut u32;
                        __uaccess_begin!();
                        let __v10: *mut u32 = __masked_ptr;
                        __retptr = __v10;
                        let __v11: *mut u32 = __retptr;
                        let _tmpptr: *mut u32 = __v11;
                        while !done {
                            unsafe { core::ptr::write(__slate_slot_9, _tmpptr) };
                            __slate_cleanup_armed_9.set(true);
                            while !done {
                                let __slate_auto_bytes = (core::ptr::addr_of_mut!(__gu_val)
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
                                        lateout(reg) __gu_val,
                                        in(reg) *__slate_slot_9 as *mut __large_struct,
                                        label {
                                            __slate_asm_target = true;
                                        },
                                        options(nostack, att_syntax),
                                    );
                                }
                                if __slate_asm_target {
                                    break '__join_60;
                                } else {
                                    instrument_get_user!(__gu_val);
                                    node = (__gu_val as u32) as i32;
                                    if false {
                                        break '__join_60;
                                    } else {
                                        done = true;
                                    }
                                }
                            }
                            __slate_cleanup_armed_9.set(false);
                            __scoped_user_read_access_end(__slate_slot_9 as *mut _);
                            done = true;
                        }
                        done = true;
                    }
                    if false {
                        break '__join_52;
                    } else {
                        break '__join_51;
                    }
                }
                __slate_cleanup_armed_9.set(false);
                __scoped_user_read_access_end(__slate_slot_9 as *mut _);
            }
            _ret = -14;
        }
        let __v12: i32 = _ret;
        if __v12 != 0 {
            return EFAULT.wrapping_neg();
        } else {
            if node != FUTEX_NO_NODE!() {
                __v8 = (node as u32) >= (MAX_NUMNODES as u32)
                    || node_possible!(node) == 0;
            } else {
                __v8 = false;
            }
            if __v8 {
                return EINVAL.wrapping_neg();
            }
        }
    }
    if node == FUTEX_NO_NODE!() && flags & (FLAGS_MPOL as u32) != 0 {
        node = futex_mpol(mm, address);
        node_updated = true;
    }
    if flags & (FLAGS_NUMA as u32) != 0 {
        naddr_1 = unsafe {
            (((uaddr as *mut ()) as *const u8).wrapping_offset((size / 2) as isize)
                as *mut ()) as *mut u32
        };
        if node == FUTEX_NO_NODE!() {
            node = numa_node_id();
            node_updated = true;
        }
        if node_updated {
            let _tmpdst: *mut u32 = naddr_1;
            let mut _ret: i32 = 0;
            let mut done: bool = false;
            '__join_23: {
                '__join_24: {
                    '__join_32: {
                        while !done {
                            let __slate_auto_bytes = (core::ptr::addr_of_mut!(__retptr_1)
                                as *mut *mut u32) as *mut u8;
                            unsafe {
                                core::ptr::write_bytes(
                                    __slate_auto_bytes.add(0usize),
                                    0u8,
                                    8usize,
                                )
                            };
                            let mut __masked_ptr: *mut u32 = _tmpdst;
                            __masked_ptr = mask_user_address(__masked_ptr as *const ())
                                as *mut u32;
                            __uaccess_begin!();
                            let __v4: *mut u32 = __masked_ptr;
                            __retptr_1 = __v4;
                            let __v5: *mut u32 = __retptr_1;
                            let _tmpptr: *mut u32 = __v5;
                            while !done {
                                unsafe { core::ptr::write(__slate_slot_3, _tmpptr) };
                                __slate_cleanup_armed_3.set(true);
                                while !done {
                                    __x = node as u32;
                                    let __ptr: *mut u32 = unsafe { *__slate_slot_3 };
                                    __chk_user_ptr!();
                                    let mut __slate_asm_target: bool = false;
                                    unsafe {
                                        core::arch::asm!(
                                            "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                            in(reg) __x,
                                            in(reg) __ptr as *mut __large_struct,
                                            label {
                                                __slate_asm_target = true;
                                            },
                                            options(nostack, att_syntax),
                                        );
                                    }
                                    if __slate_asm_target {
                                        break '__join_32;
                                    } else {
                                        instrument_put_user!(__x, __ptr);
                                        if false {
                                            break '__join_32;
                                        } else {
                                            done = true;
                                        }
                                    }
                                }
                                __slate_cleanup_armed_3.set(false);
                                __scoped_user_write_access_end(__slate_slot_3 as *mut _);
                                done = true;
                            }
                            done = true;
                        }
                        if false {
                            break '__join_24;
                        } else {
                            break '__join_23;
                        }
                    }
                    __slate_cleanup_armed_3.set(false);
                    __scoped_user_write_access_end(__slate_slot_3 as *mut _);
                }
                _ret = -14;
            }
            let __v6: i32 = _ret;
            __v7 = __v6 != 0;
        } else {
            __v7 = false;
        }
        if __v7 {
            return EFAULT.wrapping_neg();
        }
    }
    unsafe {
        (*key).both.node = node as u32;
    }
    // PROCESS_PRIVATE futexes are fast.
    // As the mm cannot disappear under us and the 'key' only needs
    // virtual address, we dont even have to find the underlying vma.
    // Note : We do have to check 'uaddr' is a valid user address,
    //        but access_ok() should be faster than find_vma()
    if !fshared {
        // On no-MMU, shared futexes are treated as private, therefore
        // we must not include the current process in the key. Since
        // there is only one address space, the address is a unique key
        // on its own.
        unsafe {
            (*key).private.__slate_anon_0.mm = mm;
            (*key).private.address = address;
        }
        return 0;
    } else {
        '__join_0: {
            '__join_3: {
                loop {
                    if unlikely__2!(should_fail_futex(1i32 != 0i32)) != 0 {
                        return EFAULT.wrapping_neg();
                    } else {
                        // Ignore any VERIFY_READ mapping (futex common case)
                        err = unsafe {
                            get_user_pages_fast(
                                address,
                                1i32,
                                FOLL_WRITE,
                                core::ptr::addr_of_mut!(page),
                            )
                        };
                        // If write access is not required (eg. FUTEX_WAIT), try
                        // and get read-only access.
                        if err == EFAULT.wrapping_neg() && rw == FUTEX_READ {
                            err = unsafe {
                                get_user_pages_fast(
                                    address,
                                    1i32,
                                    0u32,
                                    core::ptr::addr_of_mut!(page),
                                )
                            };
                            ro = true;
                        }
                        if err < 0 {
                            return err;
                        } else {
                            err = 0;
                            // The treatment of mapping from this point on is critical. The folio
                            // lock protects many things but in this context the folio lock
                            // stabilizes mapping, prevents inode freeing in the shared
                            // file-backed region case and guards against movement to swap cache.
                            //
                            // Strictly speaking the folio lock is not needed in all cases being
                            // considered here and folio lock forces unnecessarily serialization.
                            // From this point on, mapping will be re-verified if necessary and
                            // folio lock will be acquired only if it is unavoidable
                            //
                            // Mapping checks require the folio so it is looked up now. For
                            // anonymous pages, it does not matter if the folio is split
                            // in the future as the key is based on the address. For
                            // filesystem-backed pages, the precise page is required as the
                            // index of the page determines the key.
                            folio = page_folio!(page);
                            let __v2: *mut address_space = unsafe {
                                core::ptr::read_volatile(
                                    core::ptr::addr_of_mut!((*folio).__slate_anon_0.__slate_anon_0.mapping)
                                        as *const *mut address_space,
                                )
                            };
                            mapping = __v2;
                            // If folio->mapping is NULL, then it cannot be an anonymous
                            // page; but it might be the ZERO_PAGE or in the gate area or
                            // in a special mapping (all cases which we are happy to fail);
                            // or it may have been a good file page when get_user_pages_fast
                            // found it, but truncated or holepunched or subjected to
                            // invalidate_complete_page2 before we got the folio lock (also
                            // cases which we are happy to fail).  And we hold a reference,
                            // so refcount care in invalidate_inode_page's remove_mapping
                            // prevents drop_caches from setting mapping to NULL beneath us.
                            //
                            // The case we do have to guard against is when memory pressure made
                            // shmem_writepage move it from filecache to swapcache beneath us:
                            // an unlikely race, but we do need to retry for folio->mapping.
                            if unlikely__2!(mapping.is_null()) != 0 {
                                let __slate_auto_bytes = (core::ptr::addr_of_mut!(shmem_swizzled)
                                    as *mut bool) as *mut u8;
                                unsafe {
                                    core::ptr::write_bytes(
                                        __slate_auto_bytes.add(0usize),
                                        0u8,
                                        1usize,
                                    )
                                };
                                // Folio lock is required to identify which special case above
                                // applies. If this is really a shmem page then the folio lock
                                // will prevent unexpected transitions.
                                folio_lock(folio);
                                shmem_swizzled = folio_test_swapcache(folio as *const folio)
                                    || !::slate_support::opaque_is_null(
                                        unsafe { (*folio).__slate_anon_0.__slate_anon_0.mapping },
                                    );
                                unsafe { folio_unlock(folio) };
                                folio_put(folio);
                                if !shmem_swizzled {
                                    return EFAULT.wrapping_neg();
                                }
                            } else {
                                // Private mappings are handled in a simple way.
                                //
                                // If the futex key is stored in anonymous memory, then the associated
                                // object is the mm which is implicitly pinned by the calling process.
                                //
                                // NOTE: When userspace waits on a MAP_SHARED mapping, even if
                                // it's a read-only handle, it's expected that futexes attach to
                                // the object not the particular process.
                                if folio_test_anon(folio as *const folio) {
                                    break '__join_3;
                                } else {
                                    let __slate_auto_bytes = (core::ptr::addr_of_mut!(inode)
                                        as *mut *mut inode) as *mut u8;
                                    unsafe {
                                        core::ptr::write_bytes(
                                            __slate_auto_bytes.add(0usize),
                                            0u8,
                                            8usize,
                                        )
                                    };
                                    // The associated futex object in this case is the inode and
                                    // the folio->mapping must be traversed. Ordinarily this should
                                    // be stabilised under folio lock but it's not strictly
                                    // necessary in this case as we just want to pin the inode, not
                                    // update i_pages or anything like that.
                                    //
                                    // The RCU read lock is taken as the inode is finally freed
                                    // under RCU. If the mapping still matches expectations then the
                                    // mapping->host can be safely accessed as being a valid inode.
                                    rcu_read_lock();
                                    let __v1: *mut address_space = unsafe {
                                        core::ptr::read_volatile(
                                            core::ptr::addr_of_mut!((*folio).__slate_anon_0.__slate_anon_0.mapping)
                                                as *const *mut address_space,
                                        )
                                    };
                                    if __v1 != mapping {
                                        rcu_read_unlock();
                                        folio_put(folio);
                                    } else {
                                        let __v0: *mut inode = unsafe {
                                            core::ptr::read_volatile(
                                                core::ptr::addr_of_mut!((*mapping).host)
                                                    as *const *mut inode,
                                            )
                                        };
                                        inode = __v0;
                                        if ::slate_support::opaque_is_null(inode) {
                                            rcu_read_unlock();
                                            folio_put(folio);
                                        } else {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                unsafe {
                    (*key).both.offset |= FUT_OFF_INODE as u32;
                } // inode-based key
                unsafe {
                    (*key).shared.i_seq = get_inode_sequence_number(inode);
                    (*key).shared.pgoff = page_pgoff(
                        folio as *const folio,
                        page as *const page,
                    );
                }
                rcu_read_unlock();
                break '__join_0;
            }
            // A RO anonymous page will never change and thus doesn't make
            // sense for futex operations.
            if unlikely__2!(should_fail_futex(1i32 != 0i32)) != 0 || ro {
                err = EFAULT.wrapping_neg();
            } else {
                unsafe {
                    (*key).both.offset |= FUT_OFF_MMSHARED as u32;
                } // ref taken on mm
                unsafe {
                    (*key).private.__slate_anon_0.mm = mm;
                    (*key).private.address = address;
                }
            }
        }
        folio_put(folio);
    }
    err
}

#[unsafe(no_mangle)]
extern "C" fn futex_q_lockptr_lock(q: *mut futex_q) {
    let mut lock_ptr: *mut spinlock = core::ptr::null_mut();
    // See futex_unqueue() why lock_ptr can change.
    let mut __UNIQUE_ID_guard_617: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_617) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    loop {
        let mut __v1: *mut spinlock;
        if !(__native_word__38!()
            || ((const { core::mem::size_of::<*mut spinlock>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_618() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*q).lock_ptr) as *const *mut spinlock,
            )
        };
        lock_ptr = __v1;
        spin_lock(lock_ptr);
        if unlikely__2!(lock_ptr != unsafe { (*q).lock_ptr }) != 0 {
            spin_unlock(lock_ptr);
            continue;
        }
        break;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_bucket_ref {
    hb: *mut futex_hash_bucket,
    fph: *mut futex_private_hash,
}

#[unsafe(no_mangle)]
extern "C" fn futex_private_hash(mm: *mut mm_struct) -> *mut futex_private_hash {
    // Ideally we don't loop. If there is a replacement in progress
    // then a new private hash is already prepared and a reference can't be
    // obtained once the last user dropped it's.
    // In that case we block on mm_struct::futex_hash_lock and either have
    // to perform the replacement or wait while someone else is doing the
    // job. Eitherway, on the second iteration we acquire a reference on the
    // new private hash or loop again because a new replacement has been
    // requested.
    loop {
        {
            let mut scope: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
            let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
            let __slate_cleanup_0 = ::slate_support::Guard(
                &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
            );
            while !::slate_support::opaque_is_null(class_rcu_lock_ptr(&scope))
                || !__is_cond_ptr__2!() {
                if false {
                    break;
                } else {
                    let mut fph: *mut futex_private_hash = core::ptr::null_mut();
                    let mut __v2: *mut futex_private_hash;
                    let mut __v3: *mut futex_private_hash;
                    if !(__native_word__26!()
                        || ((const { core::mem::size_of::<*mut futex_private_hash>() })
                            as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_591() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    __v3 = unsafe {
                        core::ptr::read_volatile(
                            core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.hash)
                                as *const *mut futex_private_hash,
                        )
                    };
                    let __UNIQUE_ID_rcu_590: *mut futex_private_hash = __v3;
                    RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
                    __v2 = __UNIQUE_ID_rcu_590;
                    fph = __v2;
                    if ::slate_support::opaque_is_null(fph) {
                        return core::ptr::null_mut::<futex_private_hash>();
                    }
                    if futex_private_hash_get(fph) {
                        return fph;
                    }
                }
                break;
            }
        }
        futex_pivot_hash(mm);
    }
}

#[inline(always)]
fn class_hbr_destructor(p: *mut futex_bucket_ref) {
    let _T: futex_bucket_ref = unsafe { *p };
    if !::slate_support::opaque_is_null(_T.fph) {
        futex_private_hash_put(_T.fph);
    }
}

#[inline(always)]
fn class_hbr_constructor(key: *mut futex_key) -> futex_bucket_ref {
    let t: futex_bucket_ref = futex_hash(key);
    return t;
}

#[inline(always)]
fn class_private_hash_destructor(p: *mut *mut futex_private_hash) {
    let _T: *mut futex_private_hash = unsafe { *p };
    if !::slate_support::opaque_is_null(_T) {
        futex_private_hash_put(_T);
    }
}

#[inline(always)]
fn class_private_hash_constructor(mm: *mut mm_struct) -> *mut futex_private_hash {
    let t: *mut futex_private_hash = futex_private_hash(mm);
    t
}

fn futex_match(key1: *mut futex_key, key2: *mut futex_key) -> i32 {
    (!::slate_support::opaque_is_null(key1) && !::slate_support::opaque_is_null(key2)
        && unsafe { (*key1).both.word == (*key2).both.word }
        && unsafe { (*key1).both.ptr == (*key2).both.ptr }
        && unsafe { (*key1).both.offset == (*key2).both.offset }) as i32
}

fn futex_cmpxchg_value_locked(
    curval: &mut u32,
    uaddr: *mut u32,
    uval: u32,
    newval: u32,
) -> i32 {
    let mut ret: i32 = 0;
    pagefault_disable();
    ret = futex_atomic_cmpxchg_inatomic(curval, uaddr, uval, newval);
    pagefault_enable();
    ret
}

#[unsafe(no_mangle)]
extern "C" fn __futex_queue(
    q: *mut futex_q,
    hb: *mut futex_hash_bucket,
    task: *mut task_struct,
) {
    let mut prio: i32 = 0;
    // The priority used to register this element is
    // - either the real thread-priority for the real-time threads
    // (i.e. threads with a priority lower than MAX_RT_PRIO)
    // - or MAX_RT_PRIO for non-RT threads.
    // Thus, all RT-threads are woken first in priority order, and
    // the others are woken last, in FIFO order.
    let mut __v0: i32;
    let __UNIQUE_ID_x__611: i32 = unsafe { (*get_current()).normal_prio };
    let __UNIQUE_ID_y__612: i32 = MAX_RT_PRIO;
    if __types_ok__3!(__UNIQUE_ID_x__611, __UNIQUE_ID_y__612) == 0 {
        unsafe { __compiletime_assert_613() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_x__611 < __UNIQUE_ID_y__612 {
        __UNIQUE_ID_x__611
    } else {
        __UNIQUE_ID_y__612
    };
    prio = __v0;
    plist_node_init(unsafe { core::ptr::addr_of_mut!((*q).list) }, prio);
    unsafe {
        plist_add(
            core::ptr::addr_of_mut!((*q).list),
            core::ptr::addr_of_mut!((*hb).chain),
        )
    };
    unsafe {
        (*q).task = task;
    }
}

#[unsafe(no_mangle)]
extern "C" fn futex_unqueue(q: *mut futex_q) -> i32 {
    let mut lock_ptr: *mut spinlock = core::ptr::null_mut();
    let mut ret: i32 = 0;
    // RCU so lock_ptr is not going away during locking.
    let mut __UNIQUE_ID_guard_614: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_614) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    // In the common case we don't take the spinlock, which is nice.
    loop {
        let mut __v1: *mut spinlock;
        if !(__native_word__38!()
            || ((const { core::mem::size_of::<*mut spinlock>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_615() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*q).lock_ptr) as *const *mut spinlock,
            )
        };
        lock_ptr = __v1;
        // q->lock_ptr can change between this read and the following spin_lock.
        // Use READ_ONCE to forbid the compiler from reloading q->lock_ptr and
        // optimizing lock_ptr out of the logic below.
        if !::slate_support::opaque_is_null(lock_ptr) {
            spin_lock(lock_ptr);
            // q->lock_ptr can change between reading it and
            // spin_lock(), causing us to take the wrong lock.  This
            // corrects the race condition.
            //
            // Reasoning goes like this: if we have the wrong lock,
            // q->lock_ptr must have changed (maybe several times)
            // between reading it and the spin_lock().  It can
            // change again after the spin_lock() but only if it was
            // already changed before the spin_lock().  It cannot,
            // however, change back to the original value.  Therefore
            // we can detect whether we acquired the correct lock.
            if unlikely__2!(lock_ptr != unsafe { (*q).lock_ptr }) != 0 {
                spin_unlock(lock_ptr);
                continue;
            }
            __futex_unqueue(q);
            if (unsafe { unlikely__3!((*q).pi_state) }) != 0 {
                unsafe {
                    core::arch::asm!(
                        "616: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 616b - ., 3; .popsection\n# {0}",
                        const 616i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                        sym __slate_asm_string_futex_unqueue_3,
                        sym __slate_asm_string_futex_unqueue_4,
                        const 915i32,
                        const 0i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                unsafe { core::hint::unreachable_unchecked() };
            }
            spin_unlock(lock_ptr);
            ret = 1;
        }
        break;
    }
    ret
}

fn futex_hb_waiters_inc(hb: *mut futex_hash_bucket) {
    atomic_inc(unsafe { core::ptr::addr_of_mut!((*hb).waiters) });
    // Full barrier (A), see the ordering comment above.
    smp_mb__after_atomic!();
}

fn futex_hb_waiters_dec(hb: *mut futex_hash_bucket) {
    atomic_dec(unsafe { core::ptr::addr_of_mut!((*hb).waiters) });
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_waiter_node {
    entry: rb_node,
    prio: i32,
    deadline: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex_waiter {
    tree: rt_waiter_node,
    pi_tree: rt_waiter_node,
    task: *mut task_struct,
    lock: *mut rt_mutex_base,
    wake_state: u32,
    ww_ctx: *mut ww_acquire_ctx,
}

#[unsafe(link_section = ".data..ro_after_init")]
static mut __futex_mask: u32 = unsafe { core::mem::zeroed() };

#[unsafe(link_section = ".data..ro_after_init")]
static mut __futex_shift: u32 = unsafe { core::mem::zeroed() };

#[unsafe(link_section = ".data..ro_after_init")]
static mut __futex_queues: *mut *mut futex_hash_bucket = unsafe { core::mem::zeroed() };

#[inline(always)]
fn futex_queues() -> *mut *mut futex_hash_bucket {
    let mut __v0: *mut *mut futex_hash_bucket;
    let mut __ret: *mut *mut futex_hash_bucket = core::ptr::null_mut();
    unsafe {
        core::arch::asm!(
            "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr___futex_queues,\"a\"\n\t.long 1b - {2} - .\n.popsection",
            lateout(reg) __ret,
            const 81985529216486895u64,
            const 8u64,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v0 = __ret;
    __v0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {
    state: i32,
    hash_mask: u32,
    rcu: callback_head,
    mm: *mut (),
    custom: bool,
    queues: [futex_hash_bucket; 0],
}

// Fault injections for futexes.
fn __futex_hash(
    key: *mut futex_key,
    mut fph: *mut futex_private_hash,
    fph_p: Option<&mut *mut futex_private_hash>,
) -> *mut futex_hash_bucket {
    let mut fph_p = fph_p;
    let mut node: i32 = unsafe { (*key).both.node as i32 };
    let mut hash: u32 = 0;
    if node == FUTEX_NO_NODE!() && futex_key_is_private(key) {
        if ::slate_support::opaque_is_null(fph) {
            let mut __v0: *mut futex_private_hash;
            let mut __v1: *mut futex_private_hash;
            if !(__native_word__26!()
                || ((const { core::mem::size_of::<*mut futex_private_hash>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_597() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = unsafe {
                core::ptr::read_volatile(
                    core::ptr::addr_of_mut!((*(*key).private.__slate_anon_0.mm).__slate_anon_0.futex.phash.hash)
                        as *const *mut futex_private_hash,
                )
            };
            let __UNIQUE_ID_rcu_596: *mut futex_private_hash = __v1;
            RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
            __v0 = __UNIQUE_ID_rcu_596;
            fph = __v0;
        }
        if !::slate_support::opaque_is_null(fph) && (unsafe { (*fph).hash_mask }) != 0 {
            if let Some(fph_p) = fph_p.as_deref_mut() {
                *fph_p = fph;
            }
            return __futex_hash_private(key, fph);
        }
    }
    hash = jhash2(
        (key as *mut u32) as *const u32,
        (offsetof__117!() / (core::mem::size_of::<u32>() as u64)) as u32,
        unsafe { (*key).both.offset },
    );
    if node == FUTEX_NO_NODE!() {
        // In case of !FLAGS_NUMA, use some unused hash bits to pick a
        // node -- this ensures regular futexes are interleaved across
        // the nodes and avoids having to allocate multiple
        // hash-tables.
        //
        // NOTE: this isn't perfectly uniform, but it is fast and
        // handles sparse node masks.
        let mut __v4: u32;
        let mut __ret: u32 = hash;
        unsafe {
            core::arch::asm!(
                "shrl $12,{0:e}\n1:\n.pushsection runtime_shift___futex_shift,\"a\"\n\t.long 1b - 1 - .\n.popsection",
                inlateout(reg) __ret => __ret,
                options(pure, nomem, nostack, att_syntax),
            );
        }
        __v4 = __ret;
        node = (__v4 % unsafe { nr_node_ids }) as i32;
        if node_possible!(node) == 0 {
            node = unsafe {
                find_next_bit_wrap(
                    core::ptr::addr_of_mut!(node_states[0].bits) as *const u64,
                    nr_node_ids as u64,
                    node as u64,
                ) as i32
            };
        }
    }
    let __v5: *mut futex_hash_bucket = unsafe {
        *futex_queues().wrapping_offset(node as isize)
    };
    let mut __v6: u32;
    let mut __ret: u32 = hash;
    unsafe {
        core::arch::asm!(
            "and $0x12345678, {0:e}\n1:\n.pushsection runtime_mask___futex_mask,\"a\"\n\t.long 1b - 4 - .\n.popsection",
            inlateout(reg) __ret => __ret,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v6 = __ret;
    __v5.wrapping_offset(__v6 as isize)
}

fn futex_ref_get(fph: *mut futex_private_hash) -> bool {
    let mm: *mut mm_struct = unsafe { (*fph).mm as *mut mm_struct };
    let mut __UNIQUE_ID_guard_647: __SlateRecord_preempt_h_496 = class_preempt_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_647) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_preempt_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __v1: i32;
    if !(__native_word__4!()
        || ((const { core::mem::size_of::<i32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_648() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of_mut!((*fph).state) as *const i32)
    };
    if __v1 == (FR_PERCPU as i32) {
        __this_cpu_preempt_check(c"add".as_ptr() as *const u8);
        __verify_pcpu_ptr__9!();
        match (const { core::mem::size_of::<u32>() }) as u64 {
            1 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = ((1i32 as u64) & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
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
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = ((1i32 as u64) & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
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
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = ((1i32 as u64) & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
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
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = 1i32 as u64;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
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
        return true;
    }
    atomic_long_inc_not_zero(
        unsafe { core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.atomic) },
    )
}

fn futex_ref_put(fph: *mut futex_private_hash) -> bool {
    let mm: *mut mm_struct = unsafe { (*fph).mm as *mut mm_struct };
    let mut __UNIQUE_ID_guard_649: __SlateRecord_preempt_h_496 = class_preempt_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_649) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_preempt_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __v1: i32;
    if !(__native_word__4!()
        || ((const { core::mem::size_of::<i32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_650() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of_mut!((*fph).state) as *const i32)
    };
    if __v1 == (FR_PERCPU as i32) {
        __this_cpu_preempt_check(c"add".as_ptr() as *const u8);
        __verify_pcpu_ptr__9!();
        match (const { core::mem::size_of::<u32>() }) as u64 {
            1 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as u32).wrapping_neg() == 1
                        || (1i32 as u32).wrapping_neg() == (-1i32 as u32)) {
                    (1i32 as u32).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = (1i32 as u32).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = (((1i32 as u32).wrapping_neg() as u64)
                            & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = (1i32 as u32).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
                                in(reg) (pto_val__ as u8) as u32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            2 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as u32).wrapping_neg() == 1
                        || (1i32 as u32).wrapping_neg() == (-1i32 as u32)) {
                    (1i32 as u32).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = (1i32 as u32).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = (((1i32 as u32).wrapping_neg() as u64)
                            & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = (1i32 as u32).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            4 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as u32).wrapping_neg() == 1
                        || (1i32 as u32).wrapping_neg() == (-1i32 as u32)) {
                    (1i32 as u32).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = (1i32 as u32).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = (((1i32 as u32).wrapping_neg() as u64)
                            & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = (1i32 as u32).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            8 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as u32).wrapping_neg() == 1
                        || (1i32 as u32).wrapping_neg() == (-1i32 as u32)) {
                    (1i32 as u32).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = (1i32 as u32).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = (1i32 as u32).wrapping_neg() as u64;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = (1i32 as u32).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:({0:r})",
                                in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                    as *mut u32,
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
        return false;
    }
    atomic_long_dec_and_test(
        unsafe { core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.atomic) },
    )
}

fn futex_ref_is_dead(fph: *mut futex_private_hash) -> bool {
    let mm: *mut mm_struct = unsafe { (*fph).mm as *mut mm_struct };
    let mut __UNIQUE_ID_guard_651: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_651) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __v1: i32;
    let mut __v2: i32;
    if !(__native_word__4!()
        || ((const { core::mem::size_of::<i32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_652() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v2 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of_mut!((*fph).state) as *const i32)
    };
    let ___p1: i32 = __v2;
    if !__native_word__4!() {
        unsafe { __compiletime_assert_653() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v1 = ___p1;
    if __v1 == (FR_PERCPU as i32) {
        return false;
    }
    atomic_long_read(
        unsafe {
            core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.atomic)
                as *const __SlateRecord_types_h_195
        },
    ) == 0
}

fn futex_private_hash_get(fph: *mut futex_private_hash) -> bool {
    futex_ref_get(fph)
}

#[unsafe(no_mangle)]
extern "C" fn futex_private_hash_put(fph: *mut futex_private_hash) {
    let mut mm: *mut mm_struct = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(fph) {
        return;
    }
    mm = unsafe { (*fph).mm as *mut mm_struct };
    if futex_ref_put(fph) {
        unsafe { wake_up_var(mm as *mut ()) };
    }
}

fn __futex_hash_private(
    key: *mut futex_key,
    fph: *mut futex_private_hash,
) -> *mut futex_hash_bucket {
    let mut hash: u32 = 0;
    hash = unsafe {
        jhash2(
            (core::ptr::addr_of_mut!((*key).private.address) as *mut ()) as *const u32,
            ((core::mem::size_of::<u64>() as u64) / 4) as u32,
            (*key).both.offset,
        )
    };
    unsafe {
        (core::ptr::addr_of_mut!((*fph).queues) as *mut futex_hash_bucket)
            .wrapping_offset((hash & (*fph).hash_mask) as isize)
    }
}

fn futex_rehash_private(old: *mut futex_private_hash, new: *mut futex_private_hash) {
    let mut hb_old: *mut futex_hash_bucket = core::ptr::null_mut();
    let mut hb_new: *mut futex_hash_bucket = core::ptr::null_mut();
    let slots: u32 = unsafe { (*old).hash_mask.wrapping_add(1) };
    let mut i: u32 = 0;
    i = 0;
    while i < slots {
        let mut this: *mut futex_q = core::ptr::null_mut();
        let mut tmp: *mut futex_q = core::ptr::null_mut();
        hb_old = unsafe {
            (core::ptr::addr_of_mut!((*old).queues) as *mut futex_hash_bucket)
                .wrapping_offset(i as isize)
        };
        spin_lock(unsafe { core::ptr::addr_of_mut!((*hb_old).lock) });
        let mut __v0: *mut futex_q;
        __v0 = unsafe {
            ((((*core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*hb_old).chain)).node_list)).next
                    as *mut ()) as *const u8)
                .wrapping_offset(-(offsetof__3!() as isize)) as *mut ()) as *mut futex_q
        };
        this = __v0;
        let mut __v1: *mut futex_q;
        __v1 = unsafe {
            ((((*this).list.node_list.next as *mut ()) as *const u8)
                .wrapping_offset(-(offsetof__3!() as isize)) as *mut ()) as *mut futex_q
        };
        tmp = __v1;
        while (unsafe {
            list_is_head(
                core::ptr::addr_of_mut!((*this).list.node_list) as *const list_head,
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*hb_old).chain)).node_list)
                    as *const list_head,
            )
        }) == 0 {
            unsafe {
                plist_del(
                    core::ptr::addr_of_mut!((*this).list),
                    core::ptr::addr_of_mut!((*hb_old).chain),
                )
            };
            futex_hb_waiters_dec(hb_old);
            let __ret_warn_on: i32 = unsafe {
                ((*this).lock_ptr != core::ptr::addr_of_mut!((*hb_old).lock)) as i32
            };
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                unsafe {
                    core::arch::asm!(
                        "578: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 578b - ., 3; .popsection\n# {0}",
                        const 578i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_futex_rehash_private_2,
                        sym __slate_asm_string_futex_rehash_private_3,
                        const 182i32,
                        const 2307i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "579: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 579b - ., 4; .popsection\n# {0}",
                        const 579i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            (__ret_warn_on != 0) as i64;
            hb_new = __futex_hash(
                unsafe { core::ptr::addr_of_mut!((*this).key) },
                new,
                None,
            );
            futex_hb_waiters_inc(hb_new);
            // The new pointer isn't published yet but an already
            // moved user can be unqueued due to timeout or signal.
            unsafe {
                spin_lock_nested!(
                    core::ptr::addr_of_mut!((*hb_new).lock),
                    SINGLE_DEPTH_NESTING
                );
            }
            unsafe {
                plist_add(
                    core::ptr::addr_of_mut!((*this).list),
                    core::ptr::addr_of_mut!((*hb_new).chain),
                )
            };
            unsafe {
                (*this).lock_ptr = core::ptr::addr_of_mut!((*hb_new).lock);
            }
            spin_unlock(unsafe { core::ptr::addr_of_mut!((*hb_new).lock) });
            this = tmp;
            let mut __v5: *mut futex_q;
            __v5 = unsafe {
                ((((*tmp).list.node_list.next as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__3!() as isize)) as *mut ())
                    as *mut futex_q
            };
            tmp = __v5;
        }
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*hb_old).lock) });
        i = i.wrapping_add(1);
    }
}

fn __futex_pivot_hash(mm: *mut mm_struct, new: *mut futex_private_hash) -> bool {
    let mmph: *mut futex_mm_phash = unsafe {
        core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash)
    };
    let mut fph: *mut futex_private_hash = core::ptr::null_mut();
    let __ret_warn_on: i32 = !::slate_support::opaque_is_null(
        unsafe { (*mmph).hash_new },
    ) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "580: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 580b - ., 3; .popsection\n# {0}",
                const 580i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___futex_pivot_hash_0,
                sym __slate_asm_string___futex_pivot_hash_1,
                const 204i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "581: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 581b - ., 4; .popsection\n# {0}",
                const 581i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let mut __v2: *mut futex_private_hash;
    RCU_LOCKDEP_WARN!(
        !((unsafe {
            lockdep_is_held(core::ptr::addr_of_mut!((*mmph).lock) as *const ())
        }) != 0)
    );
    __v2 = unsafe { (*mmph).hash };
    fph = __v2;
    if !::slate_support::opaque_is_null(fph) {
        if !futex_ref_is_dead(fph) {
            unsafe {
                (*mmph).hash_new = new;
            }
            return false;
        }
        futex_rehash_private(fph, new);
    }
    unsafe {
        (*new).state = FR_PERCPU as i32;
    }
    {
        let mut scope: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
        let __slate_cleanup_ptr_5 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_5 = ::slate_support::Guard(
            &mut || class_rcu_destructor(__slate_cleanup_ptr_5 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_rcu_lock_ptr(&scope))
            || !__is_cond_ptr__2!() {
            if false {
                break;
            } else {
                unsafe {
                    (*mmph).batches = get_state_synchronize_rcu();
                }
                disable_context_analysis!();
                let _r_a_p__v: u64 = new as u64;
                if false && _r_a_p__v == 0 {
                    if !(__native_word__26!()
                        || ((const { core::mem::size_of::<*mut futex_private_hash>() })
                            as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_583() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        __WRITE_ONCE__47!(
                            (*mmph).hash,
                            _r_a_p__v as *mut futex_private_hash
                        );
                    }
                } else {
                    kcsan_release!();
                    if !__native_word__26!() {
                        unsafe { __compiletime_assert_584() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        core::arch::asm!("", options(nostack, att_syntax));
                    }
                    if !(__native_word__26!()
                        || ((const { core::mem::size_of::<*mut futex_private_hash>() })
                            as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_585() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        __WRITE_ONCE__47!(
                            *core::ptr::addr_of_mut!((*mmph).hash),
                            RCU_INITIALIZER!(_r_a_p__v as *mut futex_private_hash)
                        );
                    }
                }
            }
            break;
        }
    }
    let ___p: *mut futex_private_hash = fph;
    let mut ___head: *mut kvfree_rcu_head = core::ptr::null_mut();
    if !::slate_support::opaque_is_null(___p) {
        if offsetof__29!() >= 4096 {
            unsafe { __compiletime_assert_586() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        ___head = unsafe {
            core::ptr::addr_of_mut!((*___p).rcu) as *mut kvfree_rcu_head
        };
        unsafe { kvfree_call_rcu(___head, ___p as *mut ()) };
    }
    true
}

fn futex_pivot_hash(mm: *mut mm_struct) {
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_constructor(
            unsafe { core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.lock) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_588: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.lock) as u64)
                as *mut ()) as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_588)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_mutex_lock_ptr(&scope))
            || !__is_cond_ptr__6!() {
            if false {
                break;
            } else {
                let mut fph: *mut futex_private_hash = core::ptr::null_mut();
                fph = unsafe { (*mm).__slate_anon_0.futex.phash.hash_new };
                if !::slate_support::opaque_is_null(fph) {
                    unsafe {
                        (*mm).__slate_anon_0.futex.phash.hash_new = core::ptr::null_mut::<futex_private_hash>();
                    }
                    __futex_pivot_hash(mm, fph);
                }
            }
            break;
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn futex_hash(key: *mut futex_key) -> futex_bucket_ref {
    let mut __slate_compound_2: futex_bucket_ref = unsafe { core::mem::zeroed() };
    loop {
        {
            let mut scope: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
            let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
            let __slate_cleanup_0 = ::slate_support::Guard(
                &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
            );
            while !::slate_support::opaque_is_null(class_rcu_lock_ptr(&scope))
                || !__is_cond_ptr__2!() {
                if false {
                    break;
                } else {
                    let mut fph: *mut futex_private_hash = core::ptr::null_mut::<futex_private_hash>();
                    let mut hb: *mut futex_hash_bucket = core::ptr::null_mut();
                    hb = __futex_hash(
                        key,
                        core::ptr::null_mut::<futex_private_hash>(),
                        Some(&mut fph),
                    );
                    if ::slate_support::opaque_is_null(fph)
                        || futex_private_hash_get(fph) {
                        return unsafe {
                            *{
                                __slate_compound_2 = futex_bucket_ref {
                                    hb: hb,
                                    fph: fph,
                                };
                                core::ptr::addr_of_mut!(__slate_compound_2)
                            }
                        };
                    }
                }
                break;
            }
        }
        futex_pivot_hash(unsafe { (*key).private.__slate_anon_0.mm });
    }
}

fn __futex_key_to_node(mm: *mut mm_struct, addr: u64) -> i32 {
    let vma: *mut vm_area_struct = vma_lookup(mm, addr);
    let mut mpol: *mut mempolicy = core::ptr::null_mut();
    let mut node: i32 = FUTEX_NO_NODE!();
    if ::slate_support::opaque_is_null(vma) {
        return FUTEX_NO_NODE!();
    }
    let mut __v0: *mut mempolicy;
    if !(__native_word__70!()
        || ((const { core::mem::size_of::<*mut mempolicy>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_593() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*vma).vm_policy) as *const *mut mempolicy,
        )
    };
    mpol = __v0;
    if ::slate_support::opaque_is_null(mpol) {
        return FUTEX_NO_NODE!();
    }
    match unsafe { (*mpol).mode as i32 } {
        1 => {
            node = unsafe { first_node!((*mpol).nodes) as i32 };
        }
        2 | 5 => {
            if (unsafe { (*mpol).home_node }) != NUMA_NO_NODE!() {
                node = unsafe { (*mpol).home_node };
            }
        }
        _ => {}
    }
    node
}

fn futex_key_to_node_opt(mm: *mut mm_struct, addr: u64) -> i32 {
    let mut seq: i32 = 0;
    let mut node: i32 = 0;
    let mut __UNIQUE_ID_guard_594: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_594) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    if !mmap_lock_speculate_try_begin(mm, core::ptr::addr_of_mut!(seq) as *mut u32) {
        return EBUSY.wrapping_neg();
    }
    node = __futex_key_to_node(mm, addr);
    if mmap_lock_speculate_retry(mm, seq as u32) {
        return EAGAIN.wrapping_neg();
    }
    node
}

fn futex_mpol(mm: *mut mm_struct, addr: u64) -> i32 {
    let mut node: i32 = 0;
    node = futex_key_to_node_opt(mm, addr);
    if node >= FUTEX_NO_NODE!() {
        return node;
    }
    let mut __UNIQUE_ID_guard_595: *mut mm_struct = class_mmap_read_lock_constructor(mm);
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_595) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mmap_read_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    __futex_key_to_node(mm, addr)
}

// __futex_hash - Return the hash bucket
// @key:	Pointer to the futex key for which the hash is calculated
// @fph:	Pointer to private hash if known
// @fph_p:	Pointer to a private hash pointer; output for the private hash
//              used when set.
//
// We hash on the keys returned from get_futex_key (see below) and return the
// corresponding hash bucket.
// If the FUTEX is PROCESS_PRIVATE then a per-process hash bucket (from the
// private hash) is returned if existing. Otherwise a hash bucket from the
// global hash is returned.
/// futex_setup_timer - set up the sleeping hrtimer.
/// @time:	ptr to the given timeout value
/// @timeout:	the hrtimer_sleeper structure to be set up
/// @flags:	futex flags
/// @range_ns:	optional range in ns
///
/// Return: Initialized hrtimer_sleeper structure or NULL if no timeout
/// 	   value given
#[unsafe(no_mangle)]
extern "C" fn futex_setup_timer(
    time: *mut i64,
    timeout: *mut hrtimer_sleeper,
    flags: i32,
    range_ns: u64,
) -> *mut hrtimer_sleeper {
    if ::slate_support::opaque_is_null(time) {
        return core::ptr::null_mut::<hrtimer_sleeper>();
    }
    unsafe {
        hrtimer_setup_sleeper_on_stack(
            timeout,
            if flags & FLAGS_CLOCKRT != 0 { CLOCK_REALTIME } else { CLOCK_MONOTONIC },
            HRTIMER_MODE_ABS,
        )
    };
    // If range_ns is 0, calling hrtimer_set_expires_range_ns() is
    // effectively the same as calling hrtimer_set_expires().
    unsafe {
        hrtimer_set_expires_range_ns(
            core::ptr::addr_of_mut!((*timeout).timer),
            *time,
            range_ns,
        )
    };
    timeout
}

/// Generate a machine wide unique identifier for this inode.
///
/// This relies on u64 not wrapping in the life-time of the machine; which with
/// 1ns resolution means almost 585 years.
///
/// This further relies on the fact that a well formed program will not unmap
/// the file while it has a (shared) futex waiting on it. This mapping will have
/// a file reference which pins the mount and inode.
///
/// If for some reason an inode gets evicted and read back in again, it will get
/// a new sequence number and will _NOT_ match, even though it is the exact same
/// file.
///
/// It is important that futex_match() will never have a false-positive, esp.
/// for PI futexes that can mess up the state. The above argues that false-negatives
/// are only possible for malformed programs.
fn get_inode_sequence_number(inode: *mut inode) -> u64 {
    let mut old: u64 = 0;
    // Does the inode already have a sequence number?
    old = atomic64_read(
        unsafe {
            core::ptr::addr_of_mut!((*inode).i_sequence)
                as *const __SlateRecord_types_h_195
        },
    ) as u64;
    if likely__2!(old) != 0 {
        return old;
    }
    loop {
        let new: u64 = atomic64_inc_return(core::ptr::addr_of_mut!(i_seq)) as u64;
        let mut __v0: i64;
        let __ret_warn_on: i32 = (new == 0) as i32;
        if unlikely!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "598: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 598b - ., 3; .popsection\n# {0}",
                    const 598i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_get_inode_sequence_number_1,
                    sym __slate_asm_string_get_inode_sequence_number_2,
                    const 469i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "599: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 599b - ., 4; .popsection\n# {0}",
                    const 599i32,
                    options(nostack, att_syntax),
                );
            }
        }
        __v0 = (__ret_warn_on != 0) as i64;
        if __v0 != 0 {
            continue;
        }
        old = 0;
        if !atomic64_try_cmpxchg_relaxed(
            unsafe { core::ptr::addr_of_mut!((*inode).i_sequence) },
            core::ptr::addr_of_mut!(old) as *mut i64,
            new as i64,
        ) {
            return old;
        }
        return new;
    }
}

static mut i_seq: __SlateRecord_types_h_195 = unsafe { core::mem::zeroed() };

// get_futex_key() - Get parameters which are the keys for a futex
// @uaddr:	virtual address of the futex
// @flags:	FLAGS_*
// @key:	address where result is stored.
// @rw:		mapping needs to be read/write (values: FUTEX_READ,
//              FUTEX_WRITE)
//
// Return: a negative error code or 0
//
// The key words are stored in @key on success.
//
// For shared mappings (when @fshared), the key is:
//
//   ( inode->i_sequence, page offset within mapping, offset_within_page )
//
// [ also see get_inode_sequence_number() ]
//
// For private mappings (or when !@fshared), the key is:
//
//   ( current->mm, address, 0 )
//
// This allows (cross process, where applicable) identification of the futex
// without keeping the page pinned for the duration of the FUTEX_WAIT.
//
// lock_page() might sleep, the caller should not hold a spinlock.
/// fault_in_user_writeable() - Fault in user address and verify RW access
/// @uaddr:	pointer to faulting user space address
///
/// Slow path to fixup the fault we just took in the atomic write
/// access to @uaddr.
///
/// We have no generic implementation of a non-destructive write to the
/// user address. We know that we faulted in the atomic pagefault
/// disabled section so we can as well avoid the #PF overhead by
/// calling get_user_pages() right away.
#[unsafe(no_mangle)]
extern "C" fn fault_in_user_writeable(uaddr: *mut u32) -> i32 {
    let mm: *mut mm_struct = unsafe { (*get_current()).mm };
    let mut ret: i32 = 0;
    mmap_read_lock(mm);
    ret = unsafe {
        fixup_user_fault(
            mm,
            uaddr as u64,
            FAULT_FLAG_WRITE,
            core::ptr::null_mut::<bool>(),
        )
    };
    mmap_read_unlock(mm);
    if ret < 0 { ret } else { 0 }
}

/// futex_top_waiter() - Return the highest priority waiter on a futex
/// @hb:		the hash bucket the futex_q's reside in
/// @key:	the futex key (to distinguish it from other futex futex_q's)
///
/// Must be called with the hb lock held.
#[unsafe(no_mangle)]
extern "C" fn futex_top_waiter(
    hb: *mut futex_hash_bucket,
    key: *mut futex_key,
) -> *mut futex_q {
    let mut this: *mut futex_q = core::ptr::null_mut();
    let mut __v0: *mut futex_q;
    __v0 = unsafe {
        ((((*core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*hb).chain)).node_list)).next
                as *mut ()) as *const u8)
            .wrapping_offset(-(offsetof__3!() as isize)) as *mut ()) as *mut futex_q
    };
    this = __v0;
    while (unsafe {
        list_is_head(
            core::ptr::addr_of_mut!((*this).list.node_list) as *const list_head,
            core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*hb).chain)).node_list)
                as *const list_head,
        )
    }) == 0 {
        if futex_match(unsafe { core::ptr::addr_of_mut!((*this).key) }, key) != 0 {
            return this;
        }
        let mut __v2: *mut futex_q;
        __v2 = unsafe {
            ((((*this).list.node_list.next as *mut ()) as *const u8)
                .wrapping_offset(-(offsetof__3!() as isize)) as *mut ()) as *mut futex_q
        };
        this = __v2;
    }
    core::ptr::null_mut::<futex_q>()
}

/// wait_for_owner_exiting - Block until the owner has exited
/// @ret: owner's current futex lock status
/// @exiting:	Pointer to the exiting task
///
/// Caller must hold a refcount on @exiting.
#[unsafe(no_mangle)]
extern "C" fn wait_for_owner_exiting(ret: i32, exiting: *mut task_struct) {
    if ret != EBUSY.wrapping_neg() {
        let __ret_warn_on: i32 = !::slate_support::opaque_is_null(exiting) as i32;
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
                    sym __slate_asm_string_wait_for_owner_exiting_0,
                    sym __slate_asm_string_wait_for_owner_exiting_1,
                    const 783i32,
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
        (__ret_warn_on != 0) as i64;
        return;
    }
    let mut __v2: i64;
    let __ret_warn_on: i32 = (ret == EBUSY.wrapping_neg()
        && ::slate_support::opaque_is_null(exiting)) as i32;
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
                sym __slate_asm_string_wait_for_owner_exiting_3,
                sym __slate_asm_string_wait_for_owner_exiting_4,
                const 787i32,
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
    __v2 = (__ret_warn_on != 0) as i64;
    if __v2 != 0 {
        return;
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*exiting).futex.exit_mutex)) };
    // No point in doing state checking here. If the waiter got here
    // while the task was in exec()->exec_futex_release() then it can
    // have any FUTEX_STATE_* value when the waiter has acquired the
    // mutex. OK, if running, EXITING or DEAD if it reached exit()
    // already. Highly unlikely and not a problem. Just one more round
    // through the futex maze.
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*exiting).futex.exit_mutex)) };
    put_task_struct(exiting);
}

/// __futex_unqueue() - Remove the futex_q from its futex_hash_bucket
/// @q:	The futex_q to unqueue
///
/// The q->lock_ptr must not be NULL and must be held by the caller.
#[unsafe(no_mangle)]
extern "C" fn __futex_unqueue(q: *mut futex_q) {
    let mut hb: *mut futex_hash_bucket = core::ptr::null_mut();
    let mut __v0: i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(unsafe { (*q).lock_ptr })
        as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "607: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 607b - ., 3; .popsection\n# {0}",
                const 607i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___futex_unqueue_1,
                sym __slate_asm_string___futex_unqueue_2,
                const 814i32,
                const 2305i32,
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
    let __v3: bool = if __v0 != 0 {
        true
    } else {
        let mut __v4: i64;
        let __ret_warn_on: i32 = (plist_node_empty(
            unsafe { core::ptr::addr_of_mut!((*q).list) as *const plist_node },
        ) != 0) as i32;
        if unlikely!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
            unsafe {
                core::arch::asm!(
                    "609: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 609b - ., 3; .popsection\n# {0}",
                    const 609i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string___futex_unqueue_5,
                    sym __slate_asm_string___futex_unqueue_6,
                    const 814i32,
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
        __v4 = (__ret_warn_on != 0) as i64;
        __v4 != 0
    };
    if __v3 {
        return;
    }
    unsafe {
        lockdep_assert_held__3!((*q).lock_ptr);
    }
    hb = unsafe { container_of__107!((*q).lock_ptr, futex_hash_bucket) };
    unsafe {
        plist_del(
            core::ptr::addr_of_mut!((*q).list),
            core::ptr::addr_of_mut!((*hb).chain),
        )
    };
    futex_hb_waiters_dec(hb);
}

/// The key must be already stored in q->key.
#[unsafe(no_mangle)]
extern "C" fn futex_q_lock(q: *mut futex_q, hb: *mut futex_hash_bucket) {
    // Increment the counter before taking the lock so that
    // a potential waker won't miss a to-be-slept task that is
    // waiting for the spinlock. This is safe as all futex_q_lock()
    // users end up calling futex_queue(). Similarly, for housekeeping,
    // decrement the counter at futex_q_unlock() when some error has
    // occurred and we don't end up adding the task to the list.
    futex_hb_waiters_inc(hb); // implies smp_mb(); (A)
    unsafe {
        (*q).lock_ptr = core::ptr::addr_of_mut!((*hb).lock);
    }
    spin_lock(unsafe { core::ptr::addr_of_mut!((*hb).lock) });
    unsafe {
        __acquire__3!((*q).lock_ptr);
    }
}

#[unsafe(no_mangle)]
extern "C" fn futex_q_unlock(hb: *mut futex_hash_bucket) {
    futex_hb_waiters_dec(hb);
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*hb).lock) });
}

// futex_unqueue() - Remove the futex_q from its futex_hash_bucket
// @q:	The futex_q to unqueue
//
// The q->lock_ptr must not be held by the caller. A call to futex_unqueue() must
// be paired with exactly one earlier call to futex_queue().
//
// Return:
//  - 1 - if the futex_q was still queued (and we removed unqueued it);
//  - 0 - if the futex_q was already removed by the waking thread
/// PI futexes can not be requeued and must remove themselves from the hash
/// bucket. The hash bucket lock (i.e. lock_ptr) is held.
#[unsafe(no_mangle)]
extern "C" fn futex_unqueue_pi(q: *mut futex_q) {
    // If the lock was not acquired (due to timeout or signal) then the
    // rt_waiter is removed before futex_q is. If this is observed by
    // an unlocker after dropping the rtmutex wait lock and before
    // acquiring the hash bucket lock, then the unlocker dequeues the
    // futex_q from the hash bucket list to guarantee consistent state
    // vs. userspace. Therefore the dequeue here must be conditional.
    if plist_node_empty(
        unsafe { core::ptr::addr_of_mut!((*q).list) as *const plist_node },
    ) == 0 {
        __futex_unqueue(q);
    }
    if (unsafe { unlikely__2!((*q).pi_state.is_null()) }) != 0 {
        unsafe {
            core::arch::asm!(
                "619: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 619b - ., 3; .popsection\n# {0}",
                const 619i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_futex_unqueue_pi_0,
                sym __slate_asm_string_futex_unqueue_pi_1,
                const 959i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe { put_pi_state((*q).pi_state) };
    unsafe {
        (*q).pi_state = core::ptr::null_mut::<futex_pi_state>();
    }
}

/// Process a futex-list entry, check whether it's owned by the
/// dying task, and do notification if so:
fn handle_futex_death(
    uaddr: *mut u32,
    curr: *mut task_struct,
    r#mod: u32,
    pending_op: bool,
) -> i32 {
    let pi: bool = (r#mod as u64) & FUTEX_ROBUST_MOD_PI != 0;
    let mut uval: u32 = 0;
    let mut nval: u32 = 0;
    let mut mval: u32 = 0;
    let mut owner: i32 = 0;
    let mut err: i32 = 0;
    // Futex address must be 32bit aligned
    if (uaddr as u64) % (core::mem::size_of::<u32>() as u64) != 0 {
        return -1;
    }
    loop {
        let mut __v0: i64;
        might_fault();
        let mut __v1: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t0: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") uaddr as u64 => __t0,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t0 as i32;
        }
        instrument_get_user!(__val_gu);
        uval = __val_gu as u32;
        __v1 = __ret_gu as i64;
        __v0 = __v1;
        if __v0 != 0 {
            return -1;
        }
        // Special case for regular (non PI) futexes. Ordinarily, we do
        // not perform any processing here unless the current thread was
        // the owner of the futex (by the TID check below).
        //
        // However, the unlock path has three race scenarios:
        //
        // 1. The unlock path releases the user space futex value and
        //    before it can execute the futex() syscall to wake up
        //    waiters it is killed.
        //
        // 2. A woken up waiter is killed before it can acquire the
        //    futex in user space.
        //
        // 3. A woken up waiter is killed in user space after another
        //    thread has acquired the futex, but before it can set
        //    FUTEX_WAITERS.
        //
        // Note that, if userspace uses the FUTEX_ROBUST_UNLOCK flag, we
        // will not see case 1 here.
        //
        // In the second and third case, the wake up notification could
        // be generated from any of:
        //
        //    i.   An ordinary futex wakeup after unlock (with or
        //         without FUTEX_ROBUST_UNLOCK)
        //    ii.  A robust wakeup from another thread's death
        //    iii. A previous round through this special case
        //
        // As a result, the futex world will be in one of four states:
        //
        //    A. The futex word is 0 (unlocked)
        //    B. The futex word is owned by another thread
        //       (FUTEX_WAITERS is not set)
        //    C. The futex word is owned by another thread
        //       (FUTEX_WAITERS set)
        //    D. The futex's owner died and OWNER_DIED is set
        //       (the owner part of the word is 0)
        //
        // The key issue is that the kernel usually (at least from
        // sources ii. and iii. or when so requested by userspace from
        // source i.) only ever wakes *one* waiter at a time. If this
        // waiter dies before acquiring the futex (or setting the
        // FUTEX_WAITERS bit), the kernel *must* still wake the next
        // waiter down the line to uphold the futex invariants and
        // avoid lost wakeups. Note we do not need to handle state C,
        // as it does not matter to us whether *we* successfully set
        // the bit or a third thread did so in the meantime.
        //
        // Therefore, in these cases we must issue an additional
        // futex_wake(). Note however that we *must not* set OWNER_DIED
        // here. Our thread is *not* the owner of the futex.
        //
        // Thus to summarize, the conditions for needing the additional
        // futex_wake() are:
        //
        // 	1) @pending_op == true (the thread has not finished the
        // 	   mutex operation)
        // 	2) The futex word is in one of the states A, B or D
        // 	3) Regular futex: @pi == false
        //
        // Note in particular that in all of the states A-D the owner
        // portion of the futex word differs from our thread's TID
        // (unless the actual owner has the same TID in another PID
        // namespace, but we cannot currently distinguish that
        // scenario), so this can be a special-case wakeup in the bail
        // path of the ordinary TID check.
        owner = (uval & (FUTEX_TID_MASK as u32)) as i32;
        if owner != task_pid_vnr(curr) {
            if pending_op && !pi && (owner == 0 || uval & FUTEX_WAITERS == 0) {
                unsafe {
                    futex_wake(
                        uaddr,
                        (FLAGS_SIZE_32 | FLAGS_SHARED) as u32,
                        core::ptr::null_mut::<()>(),
                        1i32,
                        FUTEX_BITSET_MATCH_ANY,
                    )
                };
            }
            return 0;
        }
        // Ok, this dying thread is truly holding a futex
        // of interest. Set the OWNER_DIED bit atomically
        // via cmpxchg, and if the value had FUTEX_WAITERS
        // set, wake up a waiter (if any). (We have to do a
        // futex_wake() even if OWNER_DIED is already set -
        // to handle the rare but possible case of recursive
        // thread-death.) The rest of the cleanup is done in
        // userspace.
        mval = uval & FUTEX_WAITERS | (FUTEX_OWNER_DIED as u32);
        // We are not holding a lock here, but we want to have
        // the pagefault_disable/enable() protection because
        // we want to handle the fault gracefully. If the
        // access fails we try to fault in the futex with R/W
        // verification via get_user_pages. get_user() above
        // does not guarantee R/W access. If that fails we
        // give up and leave the futex locked.
        let __v4: i32 = futex_cmpxchg_value_locked(&mut nval, uaddr, uval, mval);
        err = __v4;
        if __v4 != 0 {
            match err {
                -14 => {
                    if fault_in_user_writeable(uaddr) != 0 {
                        return -1;
                    }
                    continue;
                }
                -11 => {
                    cond_resched__10!();
                    continue;
                }
                _ => {
                    let __ret_warn_on: i32 = true as i32;
                    if unlikely!(__ret_warn_on) != 0 {
                        let __flags: i32 = 1i32 << 0i32
                            | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                        unsafe {
                            core::arch::asm!(
                                "620: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 620b - ., 3; .popsection\n# {0}",
                                const 620i32,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                sym __slate_asm_string_handle_futex_death_7,
                                sym __slate_asm_string_handle_futex_death_8,
                                const 1099i32,
                                const 2307i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "621: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 621b - ., 4; .popsection\n# {0}",
                                const 621i32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                    (__ret_warn_on != 0) as i64;
                    return err;
                }
            }
        }
        if nval != uval {
            continue;
        }
        break;
    }
    // Wake robust non-PI futexes here. The wakeup of
    // PI futexes happens in exit_pi_state():
    if !pi && uval & FUTEX_WAITERS != 0 {
        unsafe {
            futex_wake(
                uaddr,
                (FLAGS_SIZE_32 | FLAGS_SHARED) as u32,
                core::ptr::null_mut::<()>(),
                1i32,
                FUTEX_BITSET_MATCH_ANY,
            )
        };
    }
    0
}

/// Fetch a robust-list pointer. Bit 0 signals PI futexes:
fn fetch_robust_entry(
    entry: &mut *mut robust_list,
    head: *mut *mut robust_list,
    r#mod: &mut u32,
) -> i32 {
    let mut uentry: u64 = 0;
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u64 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 8u64,
                inlateout("ax") (head as *mut u64) as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user__2!(__val_gu);
    uentry = __val_gu as u64;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    *entry = ((uentry & !FUTEX_ROBUST_MOD_MASK) as *mut ()) as *mut robust_list;
    *r#mod = (uentry & FUTEX_ROBUST_MOD_MASK) as u32;
    0
}

/// Walk curr->futex.robust_list (very carefully, it's a userspace list!)
/// and mark any locks found there dead, and notify any waiters.
///
/// We silently return on any sign of list-walking problem.
fn exit_robust_list(curr: *mut task_struct) {
    let head: *mut robust_list_head = unsafe { (*curr).futex.robust_list };
    let mut limit: u32 = ROBUST_LIST_LIMIT as u32;
    let mut cur_mod: u32 = 0;
    let mut next_mod: u32 = 0;
    let mut pend_mod: u32 = 0;
    let mut entry: *mut robust_list = core::ptr::null_mut();
    let mut next_entry: *mut robust_list = core::ptr::null_mut();
    let mut pending: *mut robust_list = core::ptr::null_mut();
    let mut futex_offset: u64 = 0;
    let mut rc: i32 = 0;
    // Fetch the list head (which was registered earlier, via
    // sys_set_robust_list()):
    if ({
        let __t0 = unsafe { core::ptr::addr_of_mut!((*head).list.next) };
        fetch_robust_entry(&mut entry, __t0, &mut cur_mod)
    }) != 0 {
        return;
    }
    // Fetch the relative futex offset:
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u64 = 0;
    __chk_user_ptr!();
    {
        let __t1: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 8u64,
                inlateout("ax") core::ptr::addr_of_mut!((*head).futex_offset)
                    as u64 => __t1,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t1 as i32;
    }
    instrument_get_user__2!(__val_gu);
    futex_offset = (__val_gu as i64) as u64;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return;
    }
    // Fetch any possibly pending lock-add first, and handle it
    // if it exists:
    if ({
        let __t2 = unsafe { core::ptr::addr_of_mut!((*head).list_op_pending) };
        fetch_robust_entry(&mut pending, __t2, &mut pend_mod)
    }) != 0 {
        return;
    }
    next_entry = core::ptr::null_mut::<robust_list>(); // avoid warning with gcc
    while entry != unsafe { core::ptr::addr_of_mut!((*head).list) } {
        // Fetch the next entry in the list before calling
        // handle_futex_death:
        rc = {
            let __t3 = unsafe { core::ptr::addr_of_mut!((*entry).next) };
            fetch_robust_entry(&mut next_entry, __t3, &mut next_mod)
        };
        // A pending lock might already be on the list, so
        // don't process it twice:
        if entry != pending {
            if handle_futex_death(
                unsafe {
                    (((entry as *mut ()) as *const u8)
                        .wrapping_offset(futex_offset as isize) as *mut ()) as *mut u32
                },
                curr,
                cur_mod,
                HANDLE_DEATH_LIST != 0,
            ) != 0 {
                return;
            }
        }
        if rc != 0 {
            return;
        }
        entry = next_entry;
        cur_mod = next_mod;
        // Avoid excessively long or circular lists:
        let __v4: u32 = limit.wrapping_sub(1);
        limit = __v4;
        if __v4 == 0 {
            break;
        }
        cond_resched__16!();
    }
    if !::slate_support::opaque_is_null(pending) {
        handle_futex_death(
            unsafe {
                (((pending as *mut ()) as *const u8)
                    .wrapping_offset(futex_offset as isize) as *mut ()) as *mut u32
            },
            curr,
            pend_mod,
            HANDLE_DEATH_PENDING != 0,
        );
    }
}

fn robust_list_clear_pending(pop: *mut u64) -> bool {
    let head: *mut robust_list_head = unsafe { (*get_current()).futex.robust_list };
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: u64 = 0;
    let mut __x: u64 = 0;
    let __ptr: *mut u64 = pop;
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 8u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t0,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t0 as i32;
    }
    instrument_put_user__4!(__x, __ptr);
    __v1 = __ret_pu as i64;
    __v0 = __v1;
    if __v0 == 0 {
        return true;
    }
    // Just give up. The robust list head is usually part of TLS, so the
    // chance that this gets resolved is close to zero.
    //
    // If @pop_addr is the robust_list_head::list_op_pending pointer then
    // clear the robust list head pointer to prevent further damage when the
    // task exits.  Better a few stale futexes than corrupted memory. But
    // that's mostly an academic exercise.
    if pop == unsafe { core::ptr::addr_of_mut!((*head).list_op_pending) as *mut u64 } {
        unsafe {
            (*get_current()).futex.robust_list = core::ptr::null_mut::<robust_list_head>();
        }
    }
    false
}

fn futex_uaddr(entry: *mut robust_list, futex_offset: i32) -> *mut () {
    let base: u32 = ptr_to_compat(entry as *mut ());
    let uaddr: *mut () = compat_ptr(base.wrapping_add(futex_offset as u32));
    uaddr
}

/// Fetch a robust-list pointer. Bit 0 signals PI futexes:
fn compat_fetch_robust_entry(
    uentry: &mut u32,
    entry: &mut *mut robust_list,
    head: *mut u32,
    pflags: &mut u32,
) -> i32 {
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u32 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 4u64,
                inlateout("ax") head as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user!(__val_gu);
    *uentry = __val_gu as u32;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    *entry = compat_ptr(((*uentry as u64) & !FUTEX_ROBUST_MOD_MASK) as u32)
        as *mut robust_list;
    *pflags = (((*uentry as u32) as u64) & FUTEX_ROBUST_MOD_MASK) as u32;
    0
}

/// Walk curr->futex.robust_list (very carefully, it's a userspace list!)
/// and mark any locks found there dead, and notify any waiters.
///
/// We silently return on any sign of list-walking problem.
fn compat_exit_robust_list(curr: *mut task_struct) {
    let head: *mut compat_robust_list_head = unsafe {
        (*get_current()).futex.compat_robust_list
    };
    let mut limit: u32 = ROBUST_LIST_LIMIT as u32;
    let mut cur_mod: u32 = 0;
    let mut next_mod: u32 = 0;
    let mut pend_mod: u32 = 0;
    let mut entry: *mut robust_list = core::ptr::null_mut();
    let mut next_entry: *mut robust_list = core::ptr::null_mut();
    let mut pending: *mut robust_list = core::ptr::null_mut();
    let mut uentry: u32 = 0;
    let mut next_uentry: u32 = 0;
    let mut upending: u32 = 0;
    let mut futex_offset: i32 = 0;
    let mut rc: i32 = 0;
    // Fetch the list head (which was registered earlier, via
    // sys_set_robust_list()):
    if ({
        let __t0 = unsafe { core::ptr::addr_of_mut!((*head).list.next) };
        compat_fetch_robust_entry(&mut uentry, &mut entry, __t0, &mut cur_mod)
    }) != 0 {
        return;
    }
    // Fetch the relative futex offset:
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u32 = 0;
    __chk_user_ptr!();
    {
        let __t1: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 4u64,
                inlateout("ax") core::ptr::addr_of_mut!((*head).futex_offset)
                    as u64 => __t1,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t1 as i32;
    }
    instrument_get_user!(__val_gu);
    futex_offset = __val_gu as i32;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return;
    }
    // Fetch any possibly pending lock-add first, and handle it
    // if it exists:
    if ({
        let __t2 = unsafe { core::ptr::addr_of_mut!((*head).list_op_pending) };
        compat_fetch_robust_entry(&mut upending, &mut pending, __t2, &mut pend_mod)
    }) != 0 {
        return;
    }
    next_entry = core::ptr::null_mut::<robust_list>(); // avoid warning with gcc
    while entry != unsafe { core::ptr::addr_of_mut!((*head).list) as *mut robust_list } {
        // Fetch the next entry in the list before calling
        // handle_futex_death:
        rc = {
            let __t3 = unsafe { core::ptr::addr_of_mut!((*entry).next) as *mut u32 };
            compat_fetch_robust_entry(
                &mut next_uentry,
                &mut next_entry,
                __t3,
                &mut next_mod,
            )
        };
        // A pending lock might already be on the list, so
        // dont process it twice:
        if entry != pending {
            let uaddr: *mut () = futex_uaddr(entry, futex_offset);
            if handle_futex_death(
                uaddr as *mut u32,
                curr,
                cur_mod,
                HANDLE_DEATH_LIST != 0,
            ) != 0 {
                return;
            }
        }
        if rc != 0 {
            return;
        }
        uentry = next_uentry;
        entry = next_entry;
        cur_mod = next_mod;
        // Avoid excessively long or circular lists:
        let __v4: u32 = limit.wrapping_sub(1);
        limit = __v4;
        if __v4 == 0 {
            break;
        }
        cond_resched__12!();
    }
    if !::slate_support::opaque_is_null(pending) {
        let uaddr: *mut () = futex_uaddr(pending, futex_offset);
        handle_futex_death(uaddr as *mut u32, curr, pend_mod, HANDLE_DEATH_PENDING != 0);
    }
}

fn compat_robust_list_clear_pending(pop: *mut u32) -> bool {
    let head: *mut compat_robust_list_head = unsafe {
        (*get_current()).futex.compat_robust_list
    };
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: u32 = 0;
    let mut __x: u32 = 0;
    let __ptr: *mut u32 = pop;
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 4u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t0,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t0 as i32;
    }
    instrument_put_user!(__x, __ptr);
    __v1 = __ret_pu as i64;
    __v0 = __v1;
    if __v0 == 0 {
        return true;
    }
    // See comment in robust_list_clear_pending().
    if pop == unsafe { core::ptr::addr_of_mut!((*head).list_op_pending) } {
        unsafe {
            (*get_current()).futex.compat_robust_list = core::ptr::null_mut::<compat_robust_list_head>();
        }
    }
    false
}

/// This task is holding PI mutexes at exit time => bad.
/// Kernel cleans up PI-state, but userspace is likely hosed.
/// (Robust-futex cleanup is separate and might save the day for userspace.)
fn exit_pi_state_list(curr: *mut task_struct) {
    let mut __slate_compound_0: futex_key = unsafe { core::mem::zeroed() };
    let mut next: *mut list_head = core::ptr::null_mut();
    let head: *mut list_head = unsafe {
        core::ptr::addr_of_mut!((*curr).futex.pi_state_list)
    };
    let mut pi_state: *mut futex_pi_state = core::ptr::null_mut();
    let mut key: futex_key = unsafe {
        *{
            __slate_compound_0 = {
                let mut __t0: futex_key = core::mem::zeroed();
                __t0.both = __SlateRecord_futex_h_48 {
                    ptr: 0,
                    ..__SlateRecord_futex_h_48::ZERO
                };
                __t0
            };
            core::ptr::addr_of_mut!(__slate_compound_0)
        }
    };
    // The mutex mm_struct::futex_hash_lock might be acquired.
    might_sleep!();
    // Ensure the hash remains stable (no resize) during the while loop
    // below. The hb pointer is acquired under the pi_lock so we can't block
    // on the mutex.
    let __ret_warn_on: i32 = (curr != get_current()) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "622: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 622b - ., 3; .popsection\n# {0}",
                const 622i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_exit_pi_state_list_1,
                sym __slate_asm_string_exit_pi_state_list_2,
                const 1360i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "623: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 623b - ., 4; .popsection\n# {0}",
                const 623i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let mut __UNIQUE_ID_guard_624: *mut futex_private_hash = class_private_hash_constructor(
        unsafe { (*get_current()).mm },
    );
    let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_624) as *mut _;
    let __slate_cleanup_3 = ::slate_support::Guard(
        &mut || class_private_hash_destructor(__slate_cleanup_ptr_3 as *mut _),
    );
    // We are a ZOMBIE and nobody can enqueue itself on
    // pi_state_list anymore, but we have to be careful
    // versus waiters unqueueing themselves:
    unsafe {
        raw_spin_lock_irq!(core::ptr::addr_of_mut!((*curr).pi_lock));
    }
    while list_empty(head as *const list_head) == 0 {
        next = unsafe { (*head).next };
        pi_state = list_entry!(next, futex_pi_state);
        key = unsafe { (*pi_state).key };
        if true {
            let mut hbr: futex_bucket_ref = class_hbr_constructor(
                core::ptr::addr_of_mut!(key),
            );
            let __slate_cleanup_ptr_5 = core::ptr::addr_of_mut!(hbr) as *mut _;
            let __slate_cleanup_5 = ::slate_support::Guard(
                &mut || class_hbr_destructor(__slate_cleanup_ptr_5 as *mut _),
            );
            let hb: *mut futex_hash_bucket = hbr.hb;
            // We can race against put_pi_state() removing itself from the
            // list (a waiter going away). put_pi_state() will first
            // decrement the reference count and then modify the list, so
            // its possible to see the list entry but fail this reference
            // acquire.
            //
            // In that case; drop the locks to let put_pi_state() make
            // progress and retry the loop.
            if !refcount_inc_not_zero(
                unsafe { core::ptr::addr_of_mut!((*pi_state).refcount) },
            ) {
                unsafe {
                    raw_spin_unlock_irq!(core::ptr::addr_of_mut!((*curr).pi_lock));
                }
                cpu_relax();
                unsafe {
                    raw_spin_lock_irq!(core::ptr::addr_of_mut!((*curr).pi_lock));
                }
                continue;
            }
            unsafe {
                raw_spin_unlock_irq!(core::ptr::addr_of_mut!((*curr).pi_lock));
            }
            spin_lock(unsafe { core::ptr::addr_of_mut!((*hb).lock) });
            unsafe {
                raw_spin_lock_irq!(
                    core::ptr::addr_of_mut!((*pi_state).pi_mutex.wait_lock)
                );
                raw_spin_lock!(core::ptr::addr_of_mut!((*curr).pi_lock));
            }
            // We dropped the pi-lock, so re-check whether this
            // task still owns the PI-state:
            if (unsafe { (*head).next }) != next {
                // retain curr->pi_lock for the loop invariant
                unsafe {
                    raw_spin_unlock!(
                        core::ptr::addr_of_mut!((*pi_state).pi_mutex.wait_lock)
                    );
                }
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*hb).lock) });
                unsafe { put_pi_state(pi_state) };
                continue;
            }
            let __ret_warn_on: i32 = ((unsafe { (*pi_state).owner }) != curr) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                unsafe {
                    core::arch::asm!(
                        "625: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 625b - ., 3; .popsection\n# {0}",
                        const 625i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_exit_pi_state_list_7,
                        sym __slate_asm_string_exit_pi_state_list_8,
                        const 1409i32,
                        const 2305i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "626: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 626b - ., 4; .popsection\n# {0}",
                        const 626i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            (__ret_warn_on != 0) as i64;
            let __ret_warn_on: i32 = (list_empty(
                unsafe { core::ptr::addr_of_mut!((*pi_state).list) as *const list_head },
            ) != 0) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                unsafe {
                    core::arch::asm!(
                        "627: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 627b - ., 3; .popsection\n# {0}",
                        const 627i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_exit_pi_state_list_9,
                        sym __slate_asm_string_exit_pi_state_list_10,
                        const 1410i32,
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
            (__ret_warn_on != 0) as i64;
            list_del_init(unsafe { core::ptr::addr_of_mut!((*pi_state).list) });
            unsafe {
                (*pi_state).owner = core::ptr::null_mut::<task_struct>();
                raw_spin_unlock!(core::ptr::addr_of_mut!((*curr).pi_lock));
                raw_spin_unlock_irq!(
                    core::ptr::addr_of_mut!((*pi_state).pi_mutex.wait_lock)
                );
            }
            spin_unlock(unsafe { core::ptr::addr_of_mut!((*hb).lock) });
        }
        unsafe { rt_mutex_futex_unlock(core::ptr::addr_of_mut!((*pi_state).pi_mutex)) };
        unsafe { put_pi_state(pi_state) };
        unsafe {
            raw_spin_lock_irq!(core::ptr::addr_of_mut!((*curr).pi_lock));
        }
    }
    unsafe {
        raw_spin_unlock_irq!(core::ptr::addr_of_mut!((*curr).pi_lock));
    }
}

#[unsafe(no_mangle)]
extern "C" fn futex_robust_list_clear_pending(pop: *mut (), flags: u32) -> bool {
    let size32bit: bool = flags & (FLAGS_ROBUST_LIST32 as u32) != 0;
    if IS_ENABLED__2!() == 0 && !size32bit {
        return false;
    }
    if IS_ENABLED__2!() != 0 && size32bit {
        return compat_robust_list_clear_pending(pop as *mut u32);
    }
    robust_list_clear_pending(pop as *mut u64)
}

#[unsafe(no_mangle)]
extern "C" fn __futex_fixup_robust_unlock(
    regs: *mut pt_regs,
    csr: *mut futex_unlock_cs_range,
) {
    // arch_futex_robust_unlock_get_pop() returns the list pending op pointer from
    // @regs if the try_cmpxchg() succeeded.
    let pop: *mut () = arch_futex_robust_unlock_get_pop!(regs);
    if ::slate_support::opaque_is_null(pop) {
        return;
    }
    futex_robust_list_clear_pending(
        pop,
        (if (unsafe { (*csr).pop_size32 }) != 0 { FLAGS_ROBUST_LIST32 } else { 0i32 })
            as u32,
    );
}

fn futex_cleanup(tsk: *mut task_struct) {
    if (unsafe { unlikely__3!((*tsk).futex.robust_list) }) != 0 {
        exit_robust_list(tsk);
        unsafe {
            (*tsk).futex.robust_list = core::ptr::null_mut::<robust_list_head>();
        }
    }
    if (unsafe { unlikely__3!((*tsk).futex.compat_robust_list) }) != 0 {
        compat_exit_robust_list(tsk);
        unsafe {
            (*tsk).futex.compat_robust_list = core::ptr::null_mut::<compat_robust_list_head>();
        }
    }
    if unlikely__2!(
        !(list_empty(
            unsafe {
                core::ptr::addr_of_mut!((*tsk).futex.pi_state_list) as *const list_head
            },
        ) != 0)
    ) != 0 {
        exit_pi_state_list(tsk);
    }
}

/// futex_exit_recursive - Set the tasks futex state to FUTEX_STATE_DEAD
/// @tsk:	task to set the state on
///
/// Set the futex exit state of the task lockless. The futex waiter code
/// observes that state when a task is exiting and loops until the task has
/// actually finished the futex cleanup. The worst case for this is that the
/// waiter runs through the wait loop until the state becomes visible.
///
/// This is called from the recursive fault handling path in make_task_dead().
///
/// This is best effort. Either the futex exit code has run already or
/// not. If the OWNER_DIED bit has been set on the futex then the waiter can
/// take it over. If not, the problem is pushed back to user space. If the
/// futex exit code did not run yet, then an already queued waiter might
/// block forever, but there is nothing which can be done about that.
#[unsafe(no_mangle)]
extern "C" fn futex_exit_recursive(tsk: *mut task_struct) {
    // If the state is FUTEX_STATE_EXITING then futex_exit_mutex is held
    if (unsafe { (*tsk).futex.state }) == FUTEX_STATE_EXITING {
        __assume_ctx_lock__4(
            unsafe { core::ptr::addr_of_mut!((*tsk).futex.exit_mutex) as *const mutex },
        );
        unsafe { mutex_unlock(core::ptr::addr_of_mut!((*tsk).futex.exit_mutex)) };
    }
    unsafe {
        (*tsk).futex.state = FUTEX_STATE_DEAD;
    }
}

fn futex_cleanup_begin(tsk: *mut task_struct) {
    // Prevent various race issues against a concurrent incoming waiter
    // including live locks by forcing the waiter to block on
    // tsk->futex.exit_mutex when it observes FUTEX_STATE_EXITING in
    // attach_to_pi_owner().
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*tsk).futex.exit_mutex)) };
    // Switch the state to FUTEX_STATE_EXITING under tsk->pi_lock.
    //
    // This ensures that all subsequent checks of tsk->futex_state in
    // attach_to_pi_owner() must observe FUTEX_STATE_EXITING with
    // tsk->pi_lock held.
    //
    // It guarantees also that a pi_state which was queued right before
    // the state change under tsk->pi_lock by a concurrent waiter must
    // be observed in exit_pi_state_list().
    unsafe {
        raw_spin_lock_irq!(core::ptr::addr_of_mut!((*tsk).pi_lock));
        (*tsk).futex.state = FUTEX_STATE_EXITING;
        raw_spin_unlock_irq!(core::ptr::addr_of_mut!((*tsk).pi_lock));
    }
}

fn futex_cleanup_end(tsk: *mut task_struct) {
    {
        let mut scope: __SlateRecord_spinlock_h_574 = class_raw_spinlock_irq_constructor(
            unsafe { core::ptr::addr_of_mut!((*tsk).pi_lock) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_raw_spinlock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_630: *mut __SlateRecord_spinlock_h_574 = unsafe {
            ((core::ptr::addr_of_mut!((*tsk).pi_lock) as u64) as *mut ())
                as *mut __SlateRecord_spinlock_h_574
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_630)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_raw_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_raw_spinlock_irq_lock_ptr(&scope))
            || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                unsafe {
                    (*tsk).futex.state = FUTEX_STATE_DEAD;
                }
            }
            break;
        }
    }
    // Drop the exit protection. This unblocks waiters which observed
    // FUTEX_STATE_EXITING to reevaluate the state.
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*tsk).futex.exit_mutex)) };
}

/// Invoked from mm_exit_exec_release() to cleanup the robust lists and pi state
/// of the outgoing task.
///
/// exec() makes it interesting for futexes because the TID of the task stays the
/// same, but from a futex perspective the task has to be treated like an exiting
/// task. This is especially important for the sanity check for private futexes
/// in attach_to_pi_owner() which compares the owner's mm with the waiter's mm.
///
/// That check would give the wrong answer if futex_cleanup_end() would
/// set the state to FUTEX_STATE_OK as long as the task still has the old
/// mm.
///
/// After the task has switched to the new mm it sets it to
/// FUTEX_STATE_OK again in futex_exec_done().
#[unsafe(no_mangle)]
extern "C" fn futex_exit_exec_release(tsk: *mut task_struct) {
    futex_cleanup_begin(tsk);
    futex_cleanup(tsk);
    futex_cleanup_end(tsk);
}

/// exec() has switched to the new mm. Futex operations are safe again.
#[unsafe(no_mangle)]
extern "C" fn futex_exec_done(tsk: *mut task_struct) {
    // This store does not have to take tsk::futex::exit_mutex because the
    // phase where waiters block on it during state FUTEX_STATE_EXITING has
    // been finished when futex_cleanup_end() set the state to
    // FUTEX_STATE_DEAD.
    //
    // This transitions back from FUTEX_STATE_DEAD to FUTEX_STATE_OK. The
    // ordering guarantee required here is that the previous store to
    // tsk::mm in the calling code cannot be reordered against this store.
    let mut __UNIQUE_ID_guard_631: __SlateRecord_spinlock_h_574 = class_raw_spinlock_irq_constructor(
        unsafe { core::ptr::addr_of_mut!((*tsk).pi_lock) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_631) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_raw_spinlock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_632: *mut __SlateRecord_spinlock_h_574 = unsafe {
        ((core::ptr::addr_of_mut!((*tsk).pi_lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_574
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_632)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_raw_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    unsafe {
        (*tsk).futex.state = FUTEX_STATE_OK;
    }
}

fn futex_hash_bucket_init(fhb: *mut futex_hash_bucket) {
    let mut __slate_compound_0: spinlock = unsafe { core::mem::zeroed() };
    atomic_set(unsafe { core::ptr::addr_of_mut!((*fhb).waiters) }, 0i32);
    plist_head_init(unsafe { core::ptr::addr_of_mut!((*fhb).chain) });
    spinlock_check(unsafe { core::ptr::addr_of_mut!((*fhb).lock) });
    unsafe {
        *core::ptr::addr_of_mut!((*fhb).lock) = *{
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
}

// futex-ref
//
// Heavily inspired by percpu-rwsem/percpu-refcount; not reusing any of that
// code because it just doesn't fit right.
//
// Dual counter, per-cpu / atomic approach like percpu-refcount, except it
// re-initializes the state automatically, such that the fph swizzle is also a
// transition back to per-cpu.
#[unsafe(link_section = ".text.slate_distinct.futex_core.futex_ref_rcu")]
extern "C" fn futex_ref_rcu(head: *mut callback_head) {
    let mut __v0: *mut mm_struct;
    __v0 = unsafe {
        (((head as *mut ()) as *const u8).wrapping_offset(-(offsetof__185!() as isize))
            as *mut ()) as *mut mm_struct
    };
    let mm: *mut mm_struct = __v0;
    let mut __v1: *mut futex_private_hash;
    let mut __v2: *mut futex_private_hash;
    if !(__native_word__26!()
        || ((const { core::mem::size_of::<*mut futex_private_hash>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_642() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v2 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.hash)
                as *const *mut futex_private_hash,
        )
    };
    let __UNIQUE_ID_rcu_641: *mut futex_private_hash = __v2;
    __v1 = __UNIQUE_ID_rcu_641;
    let fph: *mut futex_private_hash = __v1;
    if (unsafe { (*fph).state }) == (FR_PERCPU as i32) {
        // Per this extra grace-period, everybody must now observe
        // fph as the current fph and no previously observed fph's
        // are in-flight.
        //
        // Notably, nobody will now rely on the atomic
        // futex_ref_is_dead() state anymore so we can begin the
        // migration of the per-cpu counter into the atomic.
        __futex_ref_atomic_begin(fph);
        return;
    }
    __futex_ref_atomic_end(fph);
}

fn __futex_ref_atomic_begin(fph: *mut futex_private_hash) {
    let mm: *mut mm_struct = unsafe { (*fph).mm as *mut mm_struct };
    // The counter we're about to switch to must have fully switched;
    // otherwise it would be impossible for it to have reported success
    // from futex_ref_is_dead().
    let __ret_warn_on: i32 = (atomic_long_read(
        unsafe {
            core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.atomic)
                as *const __SlateRecord_types_h_195
        },
    ) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "633: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 633b - ., 3; .popsection\n# {0}",
                const 633i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___futex_ref_atomic_begin_0,
                sym __slate_asm_string___futex_ref_atomic_begin_1,
                const 1619i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "634: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 634b - ., 4; .popsection\n# {0}",
                const 634i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // Set the atomic to the bias value such that futex_ref_{get,put}()
    // will never observe 0. Will be fixed up in __futex_ref_atomic_end()
    // when folding in the percpu count.
    atomic_long_set(
        unsafe { core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.atomic) },
        LONG_MAX,
    );
    kcsan_release!();
    if !__native_word__4!() {
        unsafe { __compiletime_assert_635() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if !(__native_word__4!()
        || ((const { core::mem::size_of::<i32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_636() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__3!(*core::ptr::addr_of_mut!((*fph).state), FR_ATOMIC as i32);
    }
    call_rcu_hurry(
        unsafe { core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.rcu) },
        Some(futex_ref_rcu),
    );
}

fn __futex_ref_atomic_end(fph: *mut futex_private_hash) {
    let mm: *mut mm_struct = unsafe { (*fph).mm as *mut mm_struct };
    let mut count: u32 = 0;
    let mut ret: i64 = 0;
    let mut cpu: i32 = 0;
    // Per __futex_ref_atomic_begin() the state of the fph must be ATOMIC
    // and per this RCU callback, everybody must now observe this state and
    // use the atomic variable.
    let __ret_warn_on: i32 = ((unsafe { (*fph).state }) != (FR_ATOMIC as i32)) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "637: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 637b - ., 3; .popsection\n# {0}",
                const 637i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___futex_ref_atomic_end_0,
                sym __slate_asm_string___futex_ref_atomic_end_1,
                const 1644i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "638: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 638b - ., 4; .popsection\n# {0}",
                const 638i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // Therefore the per-cpu counter is now stable, sum and reset.
    cpu = 0;
    loop {
        cpu = find_next_bit(
            cpumask_bits!(
                core::ptr::addr_of_mut!(__cpu_possible_mask) as *const cpumask
            ),
            (64i32 as u32) as u64,
            cpu as u64,
        ) as i32;
        if (cpu as u32) >= (64i32 as u32) {
            break;
        }
        let mut __v2: *mut u32;
        __verify_pcpu_ptr__9!();
        __v2 = unsafe {
            ((((*mm).__slate_anon_0.futex.phash.r#ref as u64) as *mut u32) as u64)
                .wrapping_add(per_cpu_offset!(cpu)) as *mut u32
        };
        let ptr: *mut u32 = __v2;
        count = count.wrapping_add(unsafe { *ptr });
        unsafe {
            *ptr = 0;
        }
        cpu = cpu.wrapping_add(1);
    }
    // Re-init for the next cycle.
    __verify_pcpu_ptr__9!();
    match (const { core::mem::size_of::<u32>() }) as u64 {
        1 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: u32 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incb %gs:({0:r})",
                        in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                            as *mut u32,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decb %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u8 = ((1i32 as u64) & 0xff) as u8;
                    if false {
                        let mut pto_tmp__: u32 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addb {1:l}, %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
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
                let mut pao_tmp__: u32 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incw %gs:({0:r})",
                        in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                            as *mut u32,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decw %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u16 = ((1i32 as u64) & 0xffff) as u16;
                    if false {
                        let mut pto_tmp__: u32 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addw {1:x}, %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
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
                let mut pao_tmp__: u32 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incl %gs:({0:r})",
                        in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                            as *mut u32,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decl %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u32 = ((1i32 as u64) & 0xffffffff) as u32;
                    if false {
                        let mut pto_tmp__: u32 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addl {1:e}, %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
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
                let mut pao_tmp__: u32 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incq %gs:({0:r})",
                        in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                            as *mut u32,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decq %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u64 = 1i32 as u64;
                    if false {
                        let mut pto_tmp__: u32 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addq {1:r}, %gs:({0:r})",
                            in(reg) ((*mm).__slate_anon_0.futex.phash.r#ref as u64)
                                as *mut u32,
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
    } // 0 -> 1
    // Add actual count, subtract bias and initial refcount.
    //
    // The moment this atomic operation happens, futex_ref_is_dead() can
    // become true.
    ret = atomic_long_add_return(
        (count as i64).wrapping_sub(LONG_MAX).wrapping_sub(1),
        unsafe { core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.atomic) },
    );
    if ret == 0 {
        unsafe { wake_up_var(mm as *mut ()) };
    }
    let __ret_warn_on: i32 = (ret < 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "639: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 639b - ., 3; .popsection\n# {0}",
                const 639i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___futex_ref_atomic_end_5,
                sym __slate_asm_string___futex_ref_atomic_end_6,
                const 1670i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "640: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 640b - ., 4; .popsection\n# {0}",
                const 640i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe { mmput_async(mm) };
}

// Drop the initial refcount and transition to atomics.
fn futex_ref_drop(fph: *mut futex_private_hash) {
    let mm: *mut mm_struct = unsafe { (*fph).mm as *mut mm_struct };
    // Can only transition the current fph;
    let mut __v0: *mut futex_private_hash;
    let mut __v1: *mut futex_private_hash;
    if !(__native_word__26!()
        || ((const { core::mem::size_of::<*mut futex_private_hash>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_644() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.hash)
                as *const *mut futex_private_hash,
        )
    };
    let __UNIQUE_ID_rcu_643: *mut futex_private_hash = __v1;
    __v0 = __UNIQUE_ID_rcu_643;
    let __ret_warn_on: i32 = (__v0 != fph) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "645: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 645b - ., 3; .popsection\n# {0}",
                const 645i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_futex_ref_drop_2,
                sym __slate_asm_string_futex_ref_drop_3,
                const 1706i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "646: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 646b - ., 4; .popsection\n# {0}",
                const 646i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // We enqueue at least one RCU callback. Ensure mm stays if the task
    // exits before the transition is completed.
    mmget(mm);
    // In order to avoid the following scenario:
    //
    // futex_hash()			__futex_pivot_hash()
    //   guard(rcu);		  guard(mm->futex.phash.lock);
    //   fph = mm->futex.phash.hash;
    // 				  rcu_assign_pointer(&mm->futex.phash.hash, new);
    // 				futex_hash_allocate()
    // 				  futex_ref_drop()
    // 				    fph->state = FR_ATOMIC;
    // 				    atomic_set(, BIAS);
    //
    //   futex_private_hash_get(fph); // OOPS
    //
    // Where an old fph (which is FR_ATOMIC) and should fail on
    // inc_not_zero, will succeed because a new transition is started and
    // the atomic is bias'ed away from 0.
    //
    // There must be at least one full grace-period between publishing a
    // new fph and trying to replace it.
    if unsafe { poll_state_synchronize_rcu((*mm).__slate_anon_0.futex.phash.batches) } {
        // There was a grace-period, we can begin now.
        __futex_ref_atomic_begin(fph);
        return;
    }
    call_rcu_hurry(
        unsafe { core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.rcu) },
        Some(futex_ref_rcu),
    );
}

fn futex_hash_init_mm(fd: *mut futex_mm_data) {
    unsafe {
        memset(
            core::ptr::addr_of_mut!((*fd).phash) as *mut (),
            0i32,
            core::mem::size_of::<futex_mm_phash>() as u64,
        )
    };
    __mutex_init(
        unsafe { core::ptr::addr_of_mut!((*fd).phash.lock) },
        c"&fd->phash.lock".as_ptr() as *const u8,
        core::ptr::addr_of_mut!(__key),
    );
    unsafe {
        (*fd).phash.batches = get_state_synchronize_rcu();
    }
}

static mut __key: lock_class_key = lock_class_key::ZERO;

fn futex_pivot_pending(mm: *mut mm_struct) -> bool {
    let mmph: *mut futex_mm_phash = unsafe {
        core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash)
    };
    let mut fph: *mut futex_private_hash = core::ptr::null_mut();
    let mut __UNIQUE_ID_guard_656: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*mmph).lock) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_656) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_657: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*mmph).lock) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_657)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    if ::slate_support::opaque_is_null(unsafe { (*mmph).hash_new }) {
        return true;
    }
    let mut __v2: *mut futex_private_hash;
    let mut __v3: *mut futex_private_hash;
    if !(__native_word__26!()
        || ((const { core::mem::size_of::<*mut futex_private_hash>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_659() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v3 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*mmph).hash) as *const *mut futex_private_hash,
        )
    };
    let __UNIQUE_ID_rcu_658: *mut futex_private_hash = __v3;
    __v2 = __UNIQUE_ID_rcu_658;
    fph = __v2;
    futex_ref_is_dead(fph)
}

fn futex_hash_less(a: *mut futex_private_hash, b: *mut futex_private_hash) -> bool {
    // user provided always wins
    if !unsafe { (*a).custom } && unsafe { (*b).custom } {
        return true;
    }
    if (unsafe { (*a).custom }) && !unsafe { (*b).custom } {
        return false;
    }
    // zero-sized hash wins
    if (unsafe { (*b).hash_mask }) == 0 {
        return true;
    }
    if (unsafe { (*a).hash_mask }) == 0 {
        return false;
    }
    // keep the biggest
    if unsafe { (*a).hash_mask < (*b).hash_mask } {
        return true;
    }
    if unsafe { (*a).hash_mask > (*b).hash_mask } {
        return false;
    }
    return false; // equal
}

fn futex_hash_allocate(hash_slots: u32, flags: u32) -> i32 {
    let mut __slate_compound_15: u64 = unsafe { core::mem::zeroed() };
    let mm: *mut mm_struct = unsafe { (*get_current()).mm };
    let mut fph: *mut futex_private_hash = core::ptr::null_mut();
    let custom: bool = flags & (FH_CUSTOM as u32) != 0;
    let mut i: i32 = 0;
    if hash_slots != 0 && (hash_slots == 1 || !is_power_of_2(hash_slots as u64)) {
        return EINVAL.wrapping_neg();
    }
    // Once we've disabled the global hash there is no way back.
    {
        let mut scope: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_rcu_lock_ptr(&scope))
            || !__is_cond_ptr__2!() {
            if false {
                break;
            } else {
                let mut __v2: *mut futex_private_hash;
                let mut __v3: *mut futex_private_hash;
                if !(__native_word__26!()
                    || ((const { core::mem::size_of::<*mut futex_private_hash>() })
                        as u64) == ((const { core::mem::size_of::<i64>() }) as u64)) {
                    unsafe { __compiletime_assert_662() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v3 = unsafe {
                    core::ptr::read_volatile(
                        core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.hash)
                            as *const *mut futex_private_hash,
                    )
                };
                let __UNIQUE_ID_rcu_661: *mut futex_private_hash = __v3;
                RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
                __v2 = __UNIQUE_ID_rcu_661;
                fph = __v2;
                if !::slate_support::opaque_is_null(fph)
                    && (unsafe { (*fph).hash_mask }) == 0 {
                    if custom {
                        return EBUSY.wrapping_neg();
                    }
                    return 0;
                }
            }
            break;
        }
    }
    if ::slate_support::opaque_is_null(
        unsafe { (*mm).__slate_anon_0.futex.phash.r#ref },
    ) {
        let mut __v6: *mut ();
        let mut __v7: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = unsafe {
                pcpu_alloc_noprof(
                    core::mem::size_of::<u32>() as u64,
                    core::mem::align_of::<u32>() as u64,
                    false,
                    ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                        | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                )
            };
            alloc_tag_restore!();
        } else {
            _res = unsafe {
                pcpu_alloc_noprof(
                    core::mem::size_of::<u32>() as u64,
                    core::mem::align_of::<u32>() as u64,
                    false,
                    ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                        | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                )
            };
        }
        __v7 = _res;
        __v6 = __v7;
        let r#ref: *mut u32 = __v6 as *mut u32;
        if ::slate_support::opaque_is_null(r#ref) {
            return ENOMEM.wrapping_neg();
        }
        // Tasks sharing the mm can run this concurrently, so take the
        // initial reference before publishing the counter.
        __verify_pcpu_ptr__9!();
        match (const { core::mem::size_of::<u32>() }) as u64 {
            1 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:({0:r})",
                            in(reg) (r#ref as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:({0:r})",
                                in(reg) (r#ref as u64) as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = ((1i32 as u64) & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:({0:r})",
                                in(reg) (r#ref as u64) as *mut u32,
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
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:({0:r})",
                            in(reg) (r#ref as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:({0:r})",
                                in(reg) (r#ref as u64) as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = ((1i32 as u64) & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:({0:r})",
                                in(reg) (r#ref as u64) as *mut u32,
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
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:({0:r})",
                            in(reg) (r#ref as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:({0:r})",
                                in(reg) (r#ref as u64) as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = ((1i32 as u64) & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:({0:r})",
                                in(reg) (r#ref as u64) as *mut u32,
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
                    let mut pao_tmp__: u32 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:({0:r})",
                            in(reg) (r#ref as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:({0:r})",
                                in(reg) (r#ref as u64) as *mut u32,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = 1i32 as u64;
                        if false {
                            let mut pto_tmp__: u32 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:({0:r})",
                                in(reg) (r#ref as u64) as *mut u32,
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
        } // 0 -> 1
        let mut __v9: *mut u32;
        let __ai_ptr: *mut *mut u32 = unsafe {
            core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.r#ref)
        };
        kcsan_mb!();
        instrument_atomic_read_write(
            __ai_ptr as *const (),
            core::mem::size_of::<*mut u32>() as u64,
        );
        let mut __v10: *mut u32;
        let mut __ret: *mut u32 = core::ptr::null_mut();
        let __old: *mut u32 = core::ptr::null_mut::<u32>();
        let __new: *mut u32 = r#ref;
        match (const { core::mem::size_of::<*mut u32>() }) as u64 {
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
        __v10 = __ret;
        __v9 = __v10;
        if !::slate_support::opaque_is_null(__v9) {
            unsafe { free_percpu(r#ref as *mut ()) };
        }
    }
    let mut __v12: *mut futex_private_hash;
    let __count: u64 = hash_slots as u64;
    let __obj_size: u64 = struct_size_t__6!(__count);
    let mut __v13: *mut ();
    let mut __v14: *mut ();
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
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_ACCOUNT_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_NOWARN_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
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
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_ACCOUNT_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_NOWARN_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
                -1i32,
            )
        };
    }
    __v14 = _res;
    __v13 = __v14;
    let __obj_ptr: *mut futex_private_hash = __v13 as *mut futex_private_hash;
    if !::slate_support::opaque_is_null(__obj_ptr) {
        unsafe {
            *core::ptr::addr_of_mut!(*{
                __slate_compound_15 = 0u64;
                core::ptr::addr_of_mut!(__slate_compound_15)
            }) = __count;
        }
        __count;
    }
    __v12 = __obj_ptr;
    fph = __v12;
    if ::slate_support::opaque_is_null(fph) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*fph).hash_mask = if hash_slots != 0 { hash_slots.wrapping_sub(1) } else { 0 };
        (*fph).custom = custom;
        (*fph).mm = mm as *mut ();
    }
    i = 0;
    while (i as u32) < hash_slots {
        futex_hash_bucket_init(
            unsafe {
                (core::ptr::addr_of_mut!((*fph).queues) as *mut futex_hash_bucket)
                    .wrapping_offset(i as isize)
            },
        );
        i = i.wrapping_add(1);
    }
    let mut new: *mut futex_private_hash = core::ptr::null_mut();
    let mut cur: *mut futex_private_hash = core::ptr::null_mut();
    let mut free: core::mem::MaybeUninit<*mut futex_private_hash> = core::mem::MaybeUninit::uninit();
    let __slate_slot_18: *mut *mut futex_private_hash = core::ptr::addr_of_mut!(free)
        as *mut *mut futex_private_hash;
    let mut __UNIQUE_ID_unlock_664: core::mem::MaybeUninit<*mut __SlateRecord_mutex_h_253> = core::mem::MaybeUninit::uninit();
    let __slate_slot_19: *mut *mut __SlateRecord_mutex_h_253 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_664)
        as *mut *mut __SlateRecord_mutex_h_253;
    let mut scope: core::mem::MaybeUninit<__SlateRecord_mutex_h_253> = core::mem::MaybeUninit::uninit();
    let __slate_slot_20: *mut __SlateRecord_mutex_h_253 = core::ptr::addr_of_mut!(scope)
        as *mut __SlateRecord_mutex_h_253;
    let mut __wq_head: *mut wait_queue_head = core::ptr::null_mut();
    let mut __wbq_entry: core::mem::MaybeUninit<wait_bit_queue_entry> = core::mem::MaybeUninit::uninit();
    let __slate_slot_21: *mut wait_bit_queue_entry = core::ptr::addr_of_mut!(__wbq_entry)
        as *mut wait_bit_queue_entry;
    let __slate_cleanup_ptr_20 = __slate_slot_20;
    let __slate_cleanup_armed_20 = core::cell::Cell::new(false);
    let __slate_cleanup_20 = ::slate_support::Guard(
        &mut || {
            if __slate_cleanup_armed_20.get() {
                unsafe { class_mutex_destructor(__slate_cleanup_ptr_20 as *mut _) };
            }
        },
    );
    let __slate_cleanup_ptr_19 = __slate_slot_19;
    let __slate_cleanup_armed_19 = core::cell::Cell::new(false);
    let __slate_cleanup_19 = ::slate_support::Guard(
        &mut || {
            if __slate_cleanup_armed_19.get() {
                unsafe { __class_mutex_cleanup_ctx(__slate_cleanup_ptr_19 as *mut _) };
            }
        },
    );
    let __slate_cleanup_ptr_18 = __slate_slot_18;
    let __slate_cleanup_armed_18 = core::cell::Cell::new(false);
    let __slate_cleanup_18 = ::slate_support::Guard(
        &mut || {
            if __slate_cleanup_armed_18.get() {
                unsafe { __free_kvfree(__slate_cleanup_ptr_18 as *mut _) };
            }
        },
    );
    let mut __slate_state: usize = 23usize;
    if custom {
        let __slate_auto_bytes = __slate_slot_21 as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(__wq_head)
            as *mut *mut wait_queue_head) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize) };
        // Only let prctl() wait / retry; don't unduly delay clone().
        __slate_state = 21;
    } else {
        __slate_state = 17;
    }
    '__join_0: {
        loop {
            match __slate_state {
                17 => {
                    unsafe {
                        core::ptr::write(
                            __slate_slot_20,
                            class_mutex_constructor(
                                core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.lock),
                            ),
                        )
                    };
                    __slate_cleanup_armed_20.set(true);
                    unsafe {
                        core::ptr::write(
                            __slate_slot_19,
                            ((core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.lock)
                                as u64) as *mut ()) as *mut __SlateRecord_mutex_h_253,
                        )
                    };
                    __slate_cleanup_armed_19.set(true);
                    if !::slate_support::opaque_is_null(
                        class_mutex_lock_ptr(unsafe { &(*__slate_slot_20) }),
                    ) || !__is_cond_ptr__6!() {
                        if false {
                            break '__join_0;
                        } else {
                            unsafe {
                                core::ptr::write(
                                    __slate_slot_18,
                                    core::ptr::null_mut::<futex_private_hash>(),
                                )
                            };
                            __slate_cleanup_armed_18.set(true);
                            let __slate_auto_bytes = (core::ptr::addr_of_mut!(cur)
                                as *mut *mut futex_private_hash) as *mut u8;
                            unsafe {
                                core::ptr::write_bytes(
                                    __slate_auto_bytes.add(0usize),
                                    0u8,
                                    8usize,
                                )
                            };
                            let __slate_auto_bytes = (core::ptr::addr_of_mut!(new)
                                as *mut *mut futex_private_hash) as *mut u8;
                            unsafe {
                                core::ptr::write_bytes(
                                    __slate_auto_bytes.add(0usize),
                                    0u8,
                                    8usize,
                                )
                            };
                            RCU_LOCKDEP_WARN!(
                                !((unsafe {
                                    lockdep_is_held(
                                        core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex.phash.lock)
                                            as *const (),
                                    )
                                }) != 0)
                            );
                            let __v17: *mut futex_private_hash = unsafe {
                                (*mm).__slate_anon_0.futex.phash.hash
                            };
                            cur = __v17;
                            new = unsafe { (*mm).__slate_anon_0.futex.phash.hash_new };
                            unsafe {
                                (*mm).__slate_anon_0.futex.phash.hash_new = core::ptr::null_mut::<futex_private_hash>();
                            }
                            if !::slate_support::opaque_is_null(fph) {
                                if !::slate_support::opaque_is_null(cur)
                                    && (unsafe { (*cur).hash_mask }) == 0 {
                                    // If two threads simultaneously request the global
                                    // hash then the first one performs the switch,
                                    // the second one returns here.
                                    unsafe {
                                        *__slate_slot_18 = fph;
                                        (*mm).__slate_anon_0.futex.phash.hash_new = new;
                                    }
                                    return EBUSY.wrapping_neg();
                                } else {
                                    if !::slate_support::opaque_is_null(cur)
                                        && ::slate_support::opaque_is_null(new) {
                                        // If we have an existing hash, but do not yet have
                                        // allocated a replacement hash, drop the initial
                                        // reference on the existing hash.
                                        futex_ref_drop(cur);
                                    }
                                    if !::slate_support::opaque_is_null(new) {
                                        // Two updates raced; throw out the lesser one.
                                        if futex_hash_less(new, fph) {
                                            unsafe {
                                                *__slate_slot_18 = new;
                                            }
                                            new = fph;
                                        } else {
                                            unsafe {
                                                *__slate_slot_18 = fph;
                                            }
                                        }
                                    } else {
                                        new = fph;
                                    }
                                    fph = core::ptr::null_mut::<futex_private_hash>();
                                }
                            }
                            if !::slate_support::opaque_is_null(new) {
                                // Will set mm->futex.phash.new_hash on failure;
                                // futex_private_hash_get() will try again.
                                if !__futex_pivot_hash(mm, new) && custom {
                                    __slate_cleanup_armed_18.set(false);
                                    __free_kvfree(__slate_slot_18 as *mut _);
                                    __slate_cleanup_armed_19.set(false);
                                    __class_mutex_cleanup_ctx(__slate_slot_19 as *mut _);
                                    __slate_cleanup_armed_20.set(false);
                                    class_mutex_destructor(__slate_slot_20 as *mut _);
                                    __slate_state = 21;
                                } else {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    } else {
                        break '__join_0;
                    }
                }
                _ => {
                    __wq_head = unsafe { __var_waitqueue(mm as *mut ()) };
                    unsafe {
                        init_wait_var_entry(
                            core::ptr::addr_of_mut!(*__slate_slot_21),
                            mm as *mut (),
                            0i32,
                        )
                    };
                    unsafe {
                        (*__slate_slot_21).wq_entry.func = core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut wait_queue_entry, u32, i32, *mut ()) -> i32>>(
                            woken_wake_bit_function as *const (),
                        );
                    }
                    unsafe {
                        add_wait_queue(
                            __wq_head,
                            core::ptr::addr_of_mut!((*__slate_slot_21).wq_entry),
                        )
                    };
                    // add_wait_queue()		futex_ref_put()
                    // MB (this)			MB (implied)
                    // futex_pivot_pending()	wake_up_var()
                    //                                waitqueue_active()
                    //
                    // Notably, it must not be possible to see
                    // !futex_pivot_pending() && !waitqueue_active().
                    kcsan_mb!();
                    unsafe {
                        core::arch::asm!(
                            "lock addl $0,-4(%rsp)",
                            options(nostack, att_syntax),
                        );
                    }
                    while !futex_pivot_pending(mm)
                        && (unsafe {
                            wait_woken(
                                core::ptr::addr_of_mut!((*__slate_slot_21).wq_entry),
                                TASK_UNINTERRUPTIBLE as u32,
                                MAX_SCHEDULE_TIMEOUT,
                            )
                        }) != 0 {} // empty
                    unsafe {
                        remove_wait_queue(
                            __wq_head,
                            core::ptr::addr_of_mut!((*__slate_slot_21).wq_entry),
                        )
                    };
                    __slate_state = 17;
                }
            }
        }
        __slate_cleanup_armed_18.set(false);
        __free_kvfree(__slate_slot_18 as *mut _);
    }
    __slate_cleanup_armed_19.set(false);
    __class_mutex_cleanup_ctx(__slate_slot_19 as *mut _);
    __slate_cleanup_armed_20.set(false);
    class_mutex_destructor(__slate_slot_20 as *mut _);
    0
}

fn futex_hash_get_slots() -> i32 {
    let mut fph: *mut futex_private_hash = core::ptr::null_mut();
    let mut __UNIQUE_ID_guard_675: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_675) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __v1: *mut futex_private_hash;
    let mut __v2: *mut futex_private_hash;
    if !(__native_word__26!()
        || ((const { core::mem::size_of::<*mut futex_private_hash>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_677() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v2 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*(*get_current()).mm).__slate_anon_0.futex.phash.hash)
                as *const *mut futex_private_hash,
        )
    };
    let __UNIQUE_ID_rcu_676: *mut futex_private_hash = __v2;
    RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
    __v1 = __UNIQUE_ID_rcu_676;
    fph = __v1;
    if !::slate_support::opaque_is_null(fph) && (unsafe { (*fph).hash_mask }) != 0 {
        return unsafe { (*fph).hash_mask.wrapping_add(1) as i32 };
    }
    0
}

fn futex_invalidate_cs_ranges(fd: *mut futex_mm_data) {
    // Invalidate start_ip so that the quick check fails for ip >= start_ip
    // if VDSO is not mapped or the second slot is not available for compat
    // tasks as they use VDSO32 which does not provide the 64-bit pointer
    // variant.
    for i in 0..FUTEX_ROBUST_MAX_CS_RANGES!() {
        unsafe {
            (*(*fd).unlock.cs_ranges
                .as_mut_ptr()
                .wrapping_offset(i as isize)).start_ip = !0;
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn futex_reset_cs_ranges(fd: *mut futex_mm_data) {
    unsafe {
        memset(
            (*fd).unlock.cs_ranges.as_mut_ptr() as *mut (),
            0i32,
            core::mem::size_of::<[futex_unlock_cs_range; 2]>() as u64,
        )
    };
    futex_invalidate_cs_ranges(fd);
}

fn futex_robust_unlock_init_mm(fd: *mut futex_mm_data) {
    // mm_dup() preserves the range, mm_alloc() clears it
    if (unsafe {
        (*(*fd).unlock.cs_ranges.as_mut_ptr().wrapping_offset(0 as isize)).start_ip
    }) == 0 {
        futex_invalidate_cs_ranges(fd);
    }
}

#[unsafe(no_mangle)]
extern "C" fn futex_mm_init(mm: *mut mm_struct) {
    futex_hash_init_mm(unsafe { core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex) });
    futex_robust_unlock_init_mm(
        unsafe { core::ptr::addr_of_mut!((*mm).__slate_anon_0.futex) },
    );
}

#[unsafe(no_mangle)]
extern "C" fn futex_hash_prctl(arg2: u64, arg3: u64, arg4: u64) -> i32 {
    let flags: u32 = FH_CUSTOM as u32;
    let mut ret: i32 = 0;
    match arg2 {
        1 => {
            if arg4 != 0 {
                return EINVAL.wrapping_neg();
            }
            ret = futex_hash_allocate(arg3 as u32, flags);
        }
        2 => {
            ret = futex_hash_get_slots();
        }
        _ => {
            ret = EINVAL.wrapping_neg();
        }
    }
    ret
}

#[unsafe(link_section = ".init.text")]
extern "C" fn futex_init() -> i32 {
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut hashsize: u64 = 0;
    let mut order: u32 = 0;
    let mut n: u32 = 0;
    let mut size: u64 = 0;
    hashsize = 256u32.wrapping_mul(num_possible_cpus()) as u64;
    hashsize /= num_possible_nodes!() as u64;
    let mut __v0: u64;
    let __UNIQUE_ID_x__678: i32 = 4;
    let __UNIQUE_ID_y__679: u64 = hashsize;
    if __types_ok__5!(__UNIQUE_ID_x__678, __UNIQUE_ID_y__679) == 0 {
        unsafe { __compiletime_assert_680() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if (__UNIQUE_ID_x__678 as u64) > __UNIQUE_ID_y__679 {
        __UNIQUE_ID_x__678 as u64
    } else {
        __UNIQUE_ID_y__679
    };
    hashsize = __v0;
    hashsize = roundup_pow_of_two!(hashsize);
    unsafe {
        __futex_mask = hashsize.wrapping_sub(1) as u32;
        __futex_shift = ilog2!(hashsize) as u32;
    }
    size = (core::mem::size_of::<futex_hash_bucket>() as u64).wrapping_mul(hashsize);
    order = get_order(size) as u32;
    let mut __v1: *mut *mut futex_hash_bucket;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<*mut futex_hash_bucket>() as u64,
        unsafe { nr_node_ids as u64 },
    );
    let mut __v2: *mut ();
    let mut __v3: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = _kzalloc_noprof(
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
        alloc_tag_restore!();
    } else {
        _res = _kzalloc_noprof(
            __obj_size,
            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_5 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_5)
                }
            },
        );
    }
    __v3 = _res;
    __v2 = __v3;
    __v1 = __v2 as *mut *mut futex_hash_bucket;
    unsafe {
        __futex_queues = __v1;
    }
    kmemleak_not_leak(unsafe { __futex_queues as *const () });
    runtime_const_fixup(
        Some(__runtime_fixup_shift),
        unsafe { __futex_shift as u64 },
        core::ptr::addr_of_mut!(__start_runtime_shift___futex_shift) as *mut i32,
        core::ptr::addr_of_mut!(__stop_runtime_shift___futex_shift) as *mut i32,
    );
    runtime_const_fixup(
        Some(__runtime_fixup_mask),
        unsafe { __futex_mask as u64 },
        core::ptr::addr_of_mut!(__start_runtime_mask___futex_mask) as *mut i32,
        core::ptr::addr_of_mut!(__stop_runtime_mask___futex_mask) as *mut i32,
    );
    runtime_const_fixup(
        Some(__runtime_fixup_ptr),
        unsafe { __futex_queues as u64 },
        core::ptr::addr_of_mut!(__start_runtime_ptr___futex_queues) as *mut i32,
        core::ptr::addr_of_mut!(__stop_runtime_ptr___futex_queues) as *mut i32,
    );
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if unlikely__2!(futex_queues().is_null()) != 0 {
        unsafe {
            core::arch::asm!(
                "681: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 681b - ., 3; .popsection\n# {0}",
                const 681i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_futex_init_6,
                sym __slate_asm_string_futex_init_7,
                const 2115i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    n = unsafe { first_node!(node_states[0]) };
    while n < ((1i32 << 6i32) as u32) {
        let table: *mut futex_hash_bucket = if order > (MAX_PAGE_ORDER as u32) {
            let mut __v8: *mut ();
            let mut __v9: *mut ();
            let mut _res: *mut () = core::ptr::null_mut();
            if mem_alloc_profiling_enabled() {
                let mut _old: *mut alloc_tag = core::ptr::null_mut();
                _old = core::ptr::null_mut::<alloc_tag>();
                _res = unsafe {
                    vmalloc_huge_node_noprof(
                        size,
                        ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                            | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                        n as i32,
                    )
                };
                alloc_tag_restore!();
            } else {
                _res = unsafe {
                    vmalloc_huge_node_noprof(
                        size,
                        ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                            | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                        n as i32,
                    )
                };
            }
            __v9 = _res;
            __v8 = __v9;
            __v8 as *mut futex_hash_bucket
        } else {
            let mut __v10: *mut ();
            let mut __v11: *mut ();
            let mut _res: *mut () = core::ptr::null_mut();
            if mem_alloc_profiling_enabled() {
                let mut _old: *mut alloc_tag = core::ptr::null_mut();
                _old = core::ptr::null_mut::<alloc_tag>();
                _res = unsafe {
                    alloc_pages_exact_nid_noprof(
                        n as i32,
                        size,
                        ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                            | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                    )
                };
                alloc_tag_restore!();
            } else {
                _res = unsafe {
                    alloc_pages_exact_nid_noprof(
                        n as i32,
                        size,
                        ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                            | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                    )
                };
            }
            __v11 = _res;
            __v10 = __v11;
            __v10 as *mut futex_hash_bucket
        };
        if unlikely__2!(table.is_null()) != 0 {
            unsafe {
                core::arch::asm!(
                    "682: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 682b - ., 3; .popsection\n# {0}",
                    const 682i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                    sym __slate_asm_string_futex_init_12,
                    sym __slate_asm_string_futex_init_13,
                    const 2125i32,
                    const 0i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            unsafe { core::hint::unreachable_unchecked() };
        }
        for i in 0..hashsize {
            futex_hash_bucket_init(table.wrapping_offset(i as isize));
        }
        unsafe {
            *futex_queues().wrapping_offset(n as isize) = table;
        }
        n = unsafe { next_node__2!(n, node_states[0]) };
    }
    printk__6!(
        c"\x016futex hash table entries: %lu (%lu bytes on %d NUMA nodes, total %lu KiB, %s).\n"
            .as_ptr() as *mut u8,
        hashsize,
        size,
        num_possible_nodes!(),
        size.wrapping_mul(num_possible_nodes!() as u64) / 1024,
        if order > (MAX_PAGE_ORDER as u32) {
            c"vmalloc".as_ptr() as *mut u8
        } else {
            c"linear".as_ptr() as *mut u8
        }
    );
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_futex_init_684: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(futex_init),
    )
};

static __slate_asm_string___futex_pivot_hash_0: [u8; 1] = *b"\0";

static __slate_asm_string___futex_pivot_hash_1: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string___futex_ref_atomic_begin_0: [u8; 1] = *b"\0";

static __slate_asm_string___futex_ref_atomic_begin_1: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string___futex_ref_atomic_end_0: [u8; 1] = *b"\0";

static __slate_asm_string___futex_ref_atomic_end_1: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string___futex_ref_atomic_end_5: [u8; 1] = *b"\0";

static __slate_asm_string___futex_ref_atomic_end_6: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string___futex_unqueue_1: [u8; 1] = *b"\0";

static __slate_asm_string___futex_unqueue_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string___futex_unqueue_5: [u8; 1] = *b"\0";

static __slate_asm_string___futex_unqueue_6: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_exit_pi_state_list_1: [u8; 1] = *b"\0";

static __slate_asm_string_exit_pi_state_list_10: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_exit_pi_state_list_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_exit_pi_state_list_7: [u8; 1] = *b"\0";

static __slate_asm_string_exit_pi_state_list_8: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_exit_pi_state_list_9: [u8; 1] = *b"\0";

static __slate_asm_string_futex_init_12: [u8; 1] = *b"\0";

static __slate_asm_string_futex_init_13: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_futex_init_6: [u8; 1] = *b"\0";

static __slate_asm_string_futex_init_7: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_futex_ref_drop_2: [u8; 1] = *b"\0";

static __slate_asm_string_futex_ref_drop_3: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_futex_rehash_private_2: [u8; 1] = *b"\0";

static __slate_asm_string_futex_rehash_private_3: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_futex_unqueue_3: [u8; 1] = *b"\0";

static __slate_asm_string_futex_unqueue_4: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_futex_unqueue_pi_0: [u8; 1] = *b"\0";

static __slate_asm_string_futex_unqueue_pi_1: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_get_inode_sequence_number_1: [u8; 1] = *b"\0";

static __slate_asm_string_get_inode_sequence_number_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_handle_futex_death_7: [u8; 1] = *b"\0";

static __slate_asm_string_handle_futex_death_8: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_wait_for_owner_exiting_0: [u8; 1] = *b"\0";

static __slate_asm_string_wait_for_owner_exiting_1: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";

static __slate_asm_string_wait_for_owner_exiting_3: [u8; 1] = *b"\0";

static __slate_asm_string_wait_for_owner_exiting_4: [u8; 49] = *b"/home/takashi/c-corpus/linux/kernel/futex/core.c\0";
