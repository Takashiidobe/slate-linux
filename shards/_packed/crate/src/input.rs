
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
//! The input core
//!
//! Copyright (c) 1999-2002 Vojtech Pavlik
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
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
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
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
//! Prevent speculative execution past this barrier.
//! This counts to 15. Any more, it will return 16th argument.
//! We do the locked ops that don't return the old value as
//! a mask operation on a byte.
//! Defines x86 CPU feature bits
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! LIST_HEAD_INIT - initialize a &struct list_head's links to point to itself
//! @name: name of the list_head
//! Operation not permitted
//! Value too large for defined data type
//! restart by calling sys_restart_syscall
//! @a is a power of 2 value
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
//! Maximum supported processors.  Setting this smaller saves quite a
//! bit of memory.  Use nr_cpu_ids instead of this except for static bitmaps.
//!
//! Places which use this should consider cpumask_var_t.
//! ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
//! @n: parameter
//!
//! constant-capable log of base 2 calculation
//! - this can be used to initialise global variables from constant data, hence
//! the massive ternary operator construction
//!
//! selects the appropriately-sized optimised version depending on sizeof(n)
//! This looks more complex than it should be. But we need to
//! get the type for the ~ right in round_down (it needs to be
//! as wide as the result!), and we want to evaluate the macro
//! arguments just once each.
//! PTR_IF - evaluate to @ptr if @cond is true, or to NULL otherwise.
//! @cond: A conditional, usually in a form of IS_ENABLED(CONFIG_FOO)
//! @ptr: A pointer to assign if @cond is true.
//!
//! PTR_IF(IS_ENABLED(CONFIG_FOO), ptr) evaluates to @ptr if CONFIG_FOO is set
//! to 'y' or 'm', or to NULL otherwise. The @ptr argument must be a pointer.
//!
//! The macro can be very useful to help compiler dropping dead code.
//!
//! For instance, consider the following::
//!
//!     #ifdef CONFIG_FOO_SUSPEND
//!     static int foo_suspend(struct device *dev)
//!     {
//!        ...
//!     }
//!     #endif
//!
//!     static struct pm_ops foo_ops = {
//!     #ifdef CONFIG_FOO_SUSPEND
//!         .suspend = foo_suspend,
//!     #endif
//!     };
//!
//! While this works, the foo_suspend() macro is compiled conditionally,
//! only when CONFIG_FOO_SUSPEND is set. This is problematic, as there could
//! be a build bug in this function, we wouldn't have a way to know unless
//! the configuration option is set.
//!
//! An alternative is to declare foo_suspend() always, but mark it
//! as __maybe_unused. This works, but the __maybe_unused attribute
//! is required to instruct the compiler that the function may not
//! be referenced anywhere, and is safe to remove without making
//! a fuss about it. This makes the programmer responsible for tagging
//! the functions that can be garbage-collected.
//!
//! With the macro it is possible to write the following::
//!
//!     static int foo_suspend(struct device *dev)
//!     {
//!        ...
//!     }
//!
//!     static struct pm_ops foo_ops = {
//!         .suspend = PTR_IF(IS_ENABLED(CONFIG_FOO_SUSPEND), foo_suspend),
//!     };
//!
//! The foo_suspend() function will now be automatically dropped by the
//! compiler, and it does not require any specific attribute.
//! used to decode ioctl numbers..
//! The inline keyword gives the compiler room to decide to inline, or
//! not inline a function as it sees best.  However, as these functions
//! are called in both __init and non-__init functions, if they are not
//! inlined we will end up with a section mismatch error (of the type of
//! freeable items not being freed).  So we must use __always_inline here
//! to fix the problem.  If other functions in the future also end up in
//! this situation they will also need to be annotated as __always_inline
//! PAGE_SHIFT determines the page size.
//!
//! Note: This definition is required because PAGE_SHIFT is used
//! in several places throughout the codebase.
//! for_each_cpu - iterate over every cpu in a mask
//! @cpu: the (optionally unsigned) integer iterator
//! @mask: the cpumask pointer
//!
//! After the loop, cpu is >= nr_cpu_ids.
//! The generic per-CPU infrastrucutre is not suitable for
//! reading const-qualified variables.
//! Base implementations of per-CPU variable declarations and definitions, where
//! the section in which the variable is to be placed is provided by the
//! 'sec' argument.  This may be used to affect the parameters governing the
//! variable's storage.
//!
//! NOTE!  The sections for the DECLARE and for the DEFINE must match, lest
//! linkage errors occur due the compiler generating the wrong code to access
//! that section.
//! We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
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
//! Ensure that leaf 0x2 cache and TLB type values do not intersect,
//! since they share the same type field at struct cpuid_0x2_table.
//! writeable
//! 4th level page in 5-level paging case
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
//! Instruction opcode for WRMSRNS supported in binutils >= 2.40
//! Values for SRCU Tree srcu_data ->srcu_reader_flavor, but also used by rcutorture.
//! Suits me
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
//! Helper macro to avoid gfp flags if they are the default one
//! Keep unconverted code working
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
//! number of env pointers
//! Generate SD flag indexes
//! Resource type
//! Desired design of maximum size and alignment (see RFC2553)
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
//! used to be O_SYNC, see below
//! Valid hint values for F_{GET,SET}_RW_HINT. 0 is "not set", or can be
//! used to clear any hints previously set.
//! Gives us 8 prio classes with 13-bits of data for each class
//! per-IO O_SYNC
//! File supports atomic writes
//! override the generic impl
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
//! Generic info of form tag = "info"
//! Input
//! These are specified by iBCS2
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
// Atomic operations are already serializing on x86
// Concatenate two parameters, but allow them to be expanded beforehand.
// N 32-bit words worth of info
// N 32-bit bug flags
// "tsc" Time Stamp Counter
// "sse"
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
// "rdpid" RDPID instruction
// "fsrm" Fast Short Rep Mov
// "serialize" SERIALIZE instruction
// LFENCE always serializing / synchronizes RDTSC
// BUG word(s)
// "l1tf" CPU is affected by L1 Terminal Fault
// "div0" AMD DIV0 speculation bug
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
// No such file or directory
// Argument list too long
// Try again
// Bad address
// Text file busy
// Operation not supported on transport endpoint
// Operation is not supported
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
// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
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
// No static inline type checking - see Subtlety (1) above.
// to_cpumask - convert a NR_CPUS bitmap to a struct cpumask *
// @bitmap: the bitmap
//
// There are a few places where cpumask_var_t isn't appropriate and
// static cpumasks must be used (eg. very early boot), yet we don't
// expose the definition of 'struct cpumask'.
//
// This does the conversion, and can be used as a constant initializer.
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
// entries per page directory level
// We borrow bit 3 to remember PG_anon_exclusive.
// N 32-bit words worth of info
// signal notifications exist
// rescheduling necessary
// idle is polling for TIF_NEED_RESCHED
// re-arm the timer
// If !LOCKDEP, the value is meaningless
// For trivial one-depth nesting of a lock-class, the following
// global define can be used. (Subsystems with multiple levels
// of nesting should define their own lock-nesting subclasses.)
// disable sas during sighandling
// Writer mask
// Remapping rwlock architecture specific functions to the corresponding
// queued rwlock functions.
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
// GFP_ZONE_BAD is a bitmap for all combinations of __GFP_DMA, __GFP_DMA32
// __GFP_HIGHMEM and __GFP_MOVABLE that are not permitted. One flag per
// entry starting with bit 0. Bit is set if the combination is not
// allowed.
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
// Center X touch position
// Generate SD flag bits
// Resource extended types
// No address assigned yet
// Implementation specific max size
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
macro_rules! ABS_CNT {
    () => {
        0x3fi32.wrapping_add(1i32)
    };
}

const ABS_MAX: i32 = 0x3fi32;

const ABS_MT_FIRST: i32 = 0x30i32;

const ABS_MT_LAST: i32 = 0x3di32;

const ABS_MT_SLOT: i32 = 0x2fi32;

const ABS_MT_TRACKING_ID: i32 = 0x39i32;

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

macro_rules! BITS_TO_LONGS {
    ($nr:expr) => {
        __KERNEL_DIV_ROUND_UP!($nr, (core::mem::size_of::<i64>() as u64).wrapping_mul(8))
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

const EBUSY: i32 = 16i32;

const EINTR: i32 = 4i32;

const EINVAL: i32 = 22i32;

const ENODEV: i32 = 19i32;

const ENOMEM: i32 = 12i32;

const EPOLLIN: u32 = 0x00000001i32 as u32;

const EPOLLRDNORM: u32 = 0x00000040i32 as u32;

const EV_ABS: i32 = 0x03i32;

macro_rules! EV_CNT {
    () => {
        0x1fi32.wrapping_add(1i32)
    };
}

const EV_KEY: i32 = 0x01i32;

const EV_LED: i32 = 0x11i32;

const EV_MAX: i32 = 0x1fi32;

const EV_REP: i32 = 0x14i32;

const EV_SND: i32 = 0x12i32;

const EV_SYN: i32 = 0x00i32;

const FF_MAX: i32 = 0x7fi32;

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

macro_rules! GFP_KERNEL {
    () => {
        ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32)
            | BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
            | (BIT!(___GFP_IO_BIT as i32) as u32) | (BIT!(___GFP_FS_BIT as i32) as u32)
    };
}

const HZ: i32 = 1000i32;

macro_rules! INPUT_ADD_HOTPLUG_BM_VAR {
    ($name:expr, $bm:expr, $max:expr, $env:expr) => {
        {
            let err: i32 = input_add_uevent_bm_var(
                $env,
                ($name) as *const u8,
                $bm,
                $max,
            );
            if err != 0 {
                return err;
            }
        }
    };
}

macro_rules! INPUT_ADD_HOTPLUG_MODALIAS_VAR {
    ($dev:expr, $env:expr) => {
        {
            let err: i32 = input_add_uevent_modalias_var($env, $dev);
            if err != 0 {
                return err;
            }
        }
    };
}

macro_rules! INPUT_ADD_HOTPLUG_VAR {
    ($fmt:expr, $env:expr $(, $__VA_ARGS__:expr)*) => {
        {
            let err: i32 = unsafe {
                add_uevent_var($env, ($fmt) as *const u8, $($__VA_ARGS__,)*)
            };
            if err != 0 {
                return err;
            }
        }
    };
}

macro_rules! INPUT_CLEANSE_BITMASK {
    ($dev:expr) => {
        if !((unsafe { test_bit!(0x12i32, (*$dev).evbit.as_mut_ptr()) }) != 0) {
            unsafe {
                memset(
                    (*$dev).sndbit.as_mut_ptr() as *mut (),
                    0i32,
                    core::mem::size_of::<[u64; 1]>() as u64,
                )
            };
        }
    };
}

macro_rules! INPUT_CLEANSE_BITMASK__2 {
    ($dev:expr) => {
        if !((unsafe { test_bit!(0x04i32, (*$dev).evbit.as_mut_ptr()) }) != 0) {
            unsafe {
                memset(
                    (*$dev).mscbit.as_mut_ptr() as *mut (),
                    0i32,
                    core::mem::size_of::<[u64; 1]>() as u64,
                )
            };
        }
    };
}

macro_rules! INPUT_CLEANSE_BITMASK__3 {
    ($dev:expr) => {
        if !((unsafe { test_bit!(0x15i32, (*$dev).evbit.as_mut_ptr()) }) != 0) {
            unsafe {
                memset(
                    (*$dev).ffbit.as_mut_ptr() as *mut (),
                    0i32,
                    core::mem::size_of::<[u64; 2]>() as u64,
                )
            };
        }
    };
}

macro_rules! INPUT_CLEANSE_BITMASK__4 {
    ($dev:expr) => {
        if !((unsafe { test_bit!(0x03i32, (*$dev).evbit.as_mut_ptr()) }) != 0) {
            unsafe {
                memset(
                    (*$dev).absbit.as_mut_ptr() as *mut (),
                    0i32,
                    core::mem::size_of::<[u64; 1]>() as u64,
                )
            };
        }
    };
}

macro_rules! INPUT_CLEANSE_BITMASK__5 {
    ($dev:expr) => {
        if !((unsafe { test_bit!(0x05i32, (*$dev).evbit.as_mut_ptr()) }) != 0) {
            unsafe {
                memset(
                    (*$dev).swbit.as_mut_ptr() as *mut (),
                    0i32,
                    core::mem::size_of::<[u64; 1]>() as u64,
                )
            };
        }
    };
}

macro_rules! INPUT_CLEANSE_BITMASK__6 {
    ($dev:expr) => {
        if !((unsafe { test_bit!(0x11i32, (*$dev).evbit.as_mut_ptr()) }) != 0) {
            unsafe {
                memset(
                    (*$dev).ledbit.as_mut_ptr() as *mut (),
                    0i32,
                    core::mem::size_of::<[u64; 1]>() as u64,
                )
            };
        }
    };
}

macro_rules! INPUT_CLEANSE_BITMASK__7 {
    ($dev:expr) => {
        if !((unsafe { test_bit!(0x02i32, (*$dev).evbit.as_mut_ptr()) }) != 0) {
            unsafe {
                memset(
                    (*$dev).relbit.as_mut_ptr() as *mut (),
                    0i32,
                    core::mem::size_of::<[u64; 1]>() as u64,
                )
            };
        }
    };
}

macro_rules! INPUT_CLEANSE_BITMASK__8 {
    ($dev:expr) => {
        if !((unsafe { test_bit!(0x01i32, (*$dev).evbit.as_mut_ptr()) }) != 0) {
            unsafe {
                memset(
                    (*$dev).keybit.as_mut_ptr() as *mut (),
                    0i32,
                    core::mem::size_of::<[u64; 12]>() as u64,
                )
            };
        }
    };
}

const INPUT_DEVICE_ID_MATCH_BUS: i32 = 1i32;

const INPUT_DEVICE_ID_MATCH_PRODUCT: i32 = 4i32;

const INPUT_DEVICE_ID_MATCH_VENDOR: i32 = 2i32;

const INPUT_DEVICE_ID_MATCH_VERSION: i32 = 8i32;

macro_rules! INPUT_DO_TOGGLE {
    ($dev:expr, $bits:ident, $on:expr) => {
        let mut i: i32 = 0;
        let mut active: bool = false;
        if (unsafe { test_bit!(0x11i32, (*$dev).evbit.as_mut_ptr()) }) != 0 {
            i = 0;
            loop {
                i = find_next_bit(
                    unsafe { (*$dev).ledbit.as_mut_ptr() as *const u64 },
                    0x0fi32.wrapping_add(1i32) as u64,
                    i as u64,
                ) as i32;
                if i >= 0x0fi32.wrapping_add(1i32) {
                    break;
                }
                active = (unsafe { test_bit__2!(i, (*$dev).$bits.as_mut_ptr()) }) != 0;
                if !(!active && !$on) {
                    unsafe {
                        (*$dev).event
                            .unwrap()(
                            $dev,
                            EV_LED as u32,
                            i as u32,
                            if $on { active as i32 } else { 0i32 },
                        )
                    };
                }
                i = i.wrapping_add(1);
            }
        }
    };
}

macro_rules! INPUT_DO_TOGGLE__2 {
    ($dev:expr, $bits:ident, $on:expr) => {
        let mut i: i32 = 0;
        let mut active: bool = false;
        if (unsafe { test_bit!(0x12i32, (*$dev).evbit.as_mut_ptr()) }) != 0 {
            i = 0;
            loop {
                i = find_next_bit(
                    unsafe { (*$dev).sndbit.as_mut_ptr() as *const u64 },
                    0x07i32.wrapping_add(1i32) as u64,
                    i as u64,
                ) as i32;
                if i >= 0x07i32.wrapping_add(1i32) {
                    break;
                }
                active = (unsafe { test_bit__2!(i, (*$dev).$bits.as_mut_ptr()) }) != 0;
                if !(!active && !$on) {
                    unsafe {
                        (*$dev).event
                            .unwrap()(
                            $dev,
                            EV_SND as u32,
                            i as u32,
                            if $on { active as i32 } else { 0i32 },
                        )
                    };
                }
                i = i.wrapping_add(1);
            }
        }
    };
}

const INPUT_FIRST_DYNAMIC_DEV: i32 = 256i32;

const INPUT_FLUSH: i32 = 8i32;

const INPUT_IGNORE_EVENT: i32 = 0i32;

const INPUT_KEYMAP_BY_INDEX: i32 = 1i32 << 0i32;

const INPUT_MAJOR: i32 = 13i32;

const INPUT_MAX_CHAR_DEVICES: i32 = 1024i32;

const INPUT_PASS_TO_ALL: i32 = 1i32 | 2i32;

const INPUT_PASS_TO_DEVICE: i32 = 2i32;

const INPUT_PASS_TO_HANDLERS: i32 = 1i32;

const INPUT_PROP_MAX: i32 = 0x1fi32;

const INPUT_SLOT: i32 = 4i32;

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

const KEY_MAX: i32 = 0x2ffi32;

const KEY_MIN_INTERESTING: i32 = 113i32;

/// Maximum size for which we actually use a slab cache
macro_rules! KMALLOC_MAX_CACHE_SIZE {
    () => {
        1u64 << 12i32.wrapping_add(1i32)
    };
}

const KMALLOC_MIN_SIZE: i32 = 1i32 << 3i32;

const KMALLOC_SHIFT_LOW: i32 = 3i32;

const KTIME_MAX: i64 = !((1i32 as u64) << 63i32) as i64;

const KTIME_SEC_MAX: i64 = (!((1i32 as u64) << 63i32) as i64) / 1000000000;

const LED_MAX: i32 = 0x0fi32;

/// Change timeval to jiffies, trying to avoid the
/// most obvious overflows..
///
/// And some not so obvious.
///
/// Note that we don't want to return LONG_MAX, because
/// for various timeout reasons we often end up having
/// to wait "jiffies+1" in order to guarantee that we wait
/// at _least_ "jiffies" - so "jiffies+1" had better still
/// be positive.
macro_rules! MAX_JIFFY_OFFSET {
    () => {
        (((!0u64 >> 1i32) as i64) >> 1i32).wrapping_sub(1)
    };
}

macro_rules! MKDEV {
    ($ma:expr, $mi:expr) => {
        ($ma) << 20i32 | $mi
    };
}

const MSC_MAX: i32 = 0x07i32;

const MSEC_PER_SEC: i64 = 1000i64;

const NSEC_PER_SEC: i64 = 1000000000i64;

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

macro_rules! REL_CNT {
    () => {
        0x0fi32.wrapping_add(1i32)
    };
}

const REL_MAX: i32 = 0x0fi32;

const REP_DELAY: i32 = 0x00i32;

const REP_MAX: i32 = 0x01i32;

const REP_PERIOD: i32 = 0x01i32;

const SIZE_MAX: u64 = !(0i32 as u64);

const SND_MAX: i32 = 0x07i32;

const SW_MAX: i32 = 0x11i32;

const SYN_REPORT: i32 = 0i32;

const UEVENT_ENV_EXTRA_LEN: i32 = 96i32;

macro_rules! UL {
    () => {
        _UL!()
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

macro_rules! __GUARD_IS_ERR {
    ($_ptr:expr) => {
        {
            let mut __v: i64;
            let _rc: u64 = ($_ptr) as u64;
            __v = !(!(_rc.wrapping_sub(1)
                >= (4095i32.wrapping_neg().wrapping_sub(1) as u64))) as i64;
            __v
        }
    };
}

macro_rules! __KERNEL_DIV_ROUND_UP {
    ($n:expr, $d:expr) => {
        (($n) as u64).wrapping_add($d).wrapping_sub(1) / $d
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

macro_rules! __WRITE_ONCE__11 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut input_handle,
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
macro_rules! __acquire {
    () => {
        __acquire_ctx_lock!();
    };
}

macro_rules! __acquire_ctx_lock {
    () => {};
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

macro_rules! __change_bit {
    ($nr:expr, $addr:expr) => {
        bitop__24!($nr, $addr);
    };
}

macro_rules! __clear_bit {
    ($nr:expr, $addr:expr) => {
        bitop__5!($nr, $addr);
    };
}

macro_rules! __clear_bit__2 {
    ($nr:expr, $addr:expr) => {
        bitop__11!($nr, $addr);
    };
}

macro_rules! __cmp_once__3 {
    ($type:ty, $x:expr, $y:expr) => {
        {
            let mut __v: $type;
            let __UNIQUE_ID_x__1: $type = ($x) as $type;
            let __UNIQUE_ID_y__1: $type = ($y) as $type;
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
            let __UNIQUE_ID_x__1: $type = $x;
            let __UNIQUE_ID_y__1: $type = ($y) as $type;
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

macro_rules! __is_cond_ptr__4 {
    () => {
        unsafe { class_mutex_intr_is_conditional }
    };
}

macro_rules! __is_cond_ptr__2 {
    () => {
        unsafe { class_spinlock_irq_is_conditional }
    };
}

macro_rules! __is_cond_ptr {
    () => {
        unsafe { class_mutex_is_conditional }
    };
}

macro_rules! __is_cond_ptr__6 {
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
macro_rules! __native_word__11 {
    () => {
        ((const { core::mem::size_of::<*mut input_handle>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut input_handle>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut input_handle>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut input_handle>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__3 {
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
macro_rules! __release {
    () => {
        __release_ctx_lock!();
    };
}

macro_rules! __release_ctx_lock {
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

/// The following macros are non-atomic versions of their non-underscored
/// counterparts.
macro_rules! __set_bit {
    ($nr:expr, $addr:expr) => {
        bitop__3!($nr, $addr);
    };
}

/// The following macros are non-atomic versions of their non-underscored
/// counterparts.
macro_rules! __set_bit__2 {
    ($nr:expr, $addr:expr) => {
        bitop__7!($nr, $addr);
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

macro_rules! __test_and_clear_bit__2 {
    ($nr:expr, $addr:expr) => {
        bitop__20!($nr, $addr)
    };
}

macro_rules! __timer_init__2 {
    ($_timer:expr, $_flags:expr) => {
        unsafe {
            timer_init_key(
                $_timer,
                None,
                ($_flags) as u32,
                core::ptr::null::<u8>(),
                core::ptr::null_mut::<lock_class_key>(),
            )
        };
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

macro_rules! __types_ok3 {
    ($ux:expr, $uy:expr, $uz:expr) => {
        __sign_use!($ux) & __sign_use!($uy) & __sign_use!($uz)
    };
}

macro_rules! __types_ok__2 {
    ($ux:expr, $uy:expr) => {
        __sign_use!($ux) & __sign_use!($uy)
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
        if (unsafe {
            __slate_intrinsic_1c5364fcd9da51fe($nr)
                && __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0)
        }) && (($addr) as u64) != 0
            && unsafe { __slate_intrinsic_f217c4720f04f6db(*(($addr) as *const u64)) } {
            generic___set_bit(($nr) as u64, ($addr) as *mut u64);
        } else {
            ___set_bit(($nr) as u64, ($addr) as *mut u64);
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
macro_rules! bitop__11 {
    ($nr:expr, $addr:expr) => {
        if (unsafe {
            __slate_intrinsic_1c5364fcd9da51fe($nr)
                && __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0)
        }) && (($addr) as u64) != 0
            && unsafe { __slate_intrinsic_f217c4720f04f6db(*(($addr) as *const u64)) } {
            generic___clear_bit(($nr) as u64, ($addr) as *mut u64);
        } else {
            ___clear_bit(($nr) as u64, ($addr) as *mut u64);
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
macro_rules! bitop__20 {
    ($nr:expr, $addr:expr) => {
        {
            let __v: i32 = if (unsafe {
                __slate_intrinsic_1c5364fcd9da51fe($nr)
                    && __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0)
            }) && (($addr) as u64) != 0
                && unsafe {
                    __slate_intrinsic_f217c4720f04f6db(*(($addr) as *const u64))
                } {
                generic___test_and_clear_bit(($nr) as u64, ($addr) as *mut u64) as i32
            } else {
                ___test_and_clear_bit(($nr) as u64, ($addr) as *mut u64) as i32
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
macro_rules! bitop {
    ($nr:expr, $addr:expr) => {
        {
            let __v: i32 = if 1i32 != 0i32
                && unsafe { __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0) }
                && (($addr) as u64) != 0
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
macro_rules! bitop__23 {
    ($nr:expr, $addr:expr) => {
        {
            let __v: i32 = if (unsafe {
                __slate_intrinsic_1c5364fcd9da51fe($nr)
                    && __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0)
            }) && (($addr) as u64) != 0
                && unsafe { __slate_intrinsic_f217c4720f04f6db(*$addr) } {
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
macro_rules! bitop__6 {
    ($nr:expr, $addr:expr) => {
        {
            let __v: i32 = if (unsafe {
                __slate_intrinsic_1c5364fcd9da51fe($nr)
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
macro_rules! bitop__15 {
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
macro_rules! bitop__24 {
    ($nr:expr, $addr:expr) => {
        if (unsafe {
            __slate_intrinsic_1c5364fcd9da51fe($nr)
                && __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0)
        }) && (($addr) as u64) != 0
            && unsafe { __slate_intrinsic_f217c4720f04f6db(*(($addr) as *const u64)) } {
            generic___change_bit(($nr) as u64, ($addr) as *mut u64);
        } else {
            ___change_bit(($nr) as u64, ($addr) as *mut u64);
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
macro_rules! bitop__5 {
    ($nr:expr, $addr:expr) => {
        if 1i32 != 0i32
            && unsafe { __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0) }
            && (($addr) as u64) != 0
            && unsafe { __slate_intrinsic_f217c4720f04f6db(*(($addr) as *const u64)) } {
            generic___clear_bit(($nr) as u64, ($addr) as *mut u64);
        } else {
            ___clear_bit(($nr) as u64, ($addr) as *mut u64);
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
macro_rules! bitop__3 {
    ($nr:expr, $addr:expr) => {
        if 1i32 != 0i32
            && unsafe { __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0) }
            && (($addr) as u64) != 0
            && unsafe { __slate_intrinsic_f217c4720f04f6db(*(($addr) as *const u64)) } {
            generic___set_bit(($nr) as u64, ($addr) as *mut u64);
        } else {
            ___set_bit(($nr) as u64, ($addr) as *mut u64);
        }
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

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of__54 {
    ($ptr:expr) => {
        {
            let mut __v: *mut input_handler;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__99!() as isize)) as *mut ())
                    as *mut input_handler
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
macro_rules! container_of__64 {
    ($ptr:expr) => {
        {
            let mut __v: *mut input_handle;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__20!() as isize)) as *mut ())
                    as *mut input_handle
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
macro_rules! container_of__80 {
    ($ptr:expr) => {
        {
            let mut __v: *mut input_handle;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__25!() as isize)) as *mut ())
                    as *mut input_handle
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
macro_rules! container_of__90 {
    ($ptr:expr) => {
        {
            let mut __v: *mut input_dev;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__98!() as isize)) as *mut ())
                    as *mut input_dev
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
macro_rules! container_of__117 {
    ($ptr:expr) => {
        {
            let mut __v: *mut input_dev;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__144!() as isize)) as *mut ())
                    as *mut input_dev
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
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                ((($ptr) as *const u8).wrapping_offset(-(offsetof__12!($type) as isize))
                    as *mut ()) as *mut $type
            };
            __v
        }
    };
}

macro_rules! dev_dbg {
    ($dev:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        dev_no_printk!(
            c"\x017".as_ptr() as *mut u8,
            $dev,
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1
        );
    };
}

macro_rules! dev_err {
    ($dev:expr, $fmt:expr, $__VA_ARGS____0:expr) => {
        dev_printk_index_wrap!($dev, $fmt, $__VA_ARGS____0);
    };
}

macro_rules! dev_err__2 {
    ($dev:expr, $fmt:expr) => {
        dev_printk_index_wrap__2!($dev, $fmt);
    };
}

/// Dummy dev_printk for disabled debugging statements to use whilst maintaining
/// gcc's format checking.
macro_rules! dev_no_printk {
    ($level:expr, $dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        if 0i32 != 0i32 {
            unsafe {
                _dev_printk(
                    ($level) as *const u8,
                    ($dev) as *const device,
                    ($fmt) as *const u8,
                    $($__VA_ARGS__,)*
                )
            };
        }
    };
}

/// Need to take variadic arguments even though we don't use them, as dev_fmt()
/// may only just have been expanded and may result in multiple arguments.
macro_rules! dev_printk_index_emit {
    () => {
        printk_index_subsys_emit!();
    };
}

macro_rules! dev_printk_index_wrap__2 {
    ($dev:expr, $fmt:expr) => {
        dev_printk_index_emit!();
        unsafe { _dev_err(($dev) as *const device, ($fmt) as *const u8) };
    };
}

macro_rules! dev_printk_index_wrap {
    ($dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_err(($dev) as *const device, ($fmt) as *const u8, $($__VA_ARGS__,)*)
        };
    };
}

macro_rules! dev_printk_index_wrap__3 {
    ($dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_warn(($dev) as *const device, ($fmt) as *const u8, $($__VA_ARGS__,)*)
        };
    };
}

macro_rules! dev_warn__3 {
    ($dev:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        dev_printk_index_wrap__3!($dev, $fmt, $__VA_ARGS____0, $__VA_ARGS____1);
    };
}

macro_rules! devres_alloc__6 {
    ($release:expr, $size:expr, $gfp:expr) => {
        unsafe {
            __devres_alloc_node(
                $release,
                $size,
                $gfp,
                1i32.wrapping_neg(),
                c"devm_input_device_release".as_ptr() as *const u8,
            )
        }
    };
}

macro_rules! devres_alloc__8 {
    ($release:expr, $size:expr, $gfp:expr) => {
        unsafe {
            __devres_alloc_node(
                $release,
                $size,
                $gfp,
                1i32.wrapping_neg(),
                c"devm_input_device_unregister".as_ptr() as *const u8,
            )
        }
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

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type__3 {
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

/// kcsan_check_read - check regular read access for races
///
/// @ptr: address of access
/// @size: size of access
macro_rules! kcsan_check_read {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access(($ptr) as *const (), $size, 0i32);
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

/// kcsan_check_write - check regular write access for races
///
/// @ptr: address of access
/// @size: size of access
macro_rules! kcsan_check_write {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access(absolute_pointer!($ptr) as *const (), $size, 1i32 << 0i32);
    };
}

macro_rules! kcsan_mb {
    () => {};
}

macro_rules! kcsan_release {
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

macro_rules! likely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__29 {
    ($ptr:expr) => {
        container_of__54!($ptr)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__34 {
    ($ptr:expr) => {
        container_of__64!($ptr)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__37 {
    ($ptr:expr) => {
        container_of__80!($ptr)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__54 {
    ($ptr:expr) => {
        container_of__117!($ptr)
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
macro_rules! list_first_entry__55 {
    ($ptr:expr) => {
        unsafe { list_entry__29!((*$ptr).next) }
    };
}

/// list_first_entry - get the first element from a list
/// @ptr:	the list head to take the element from.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
///
/// Note, that list is expected to be not empty.
macro_rules! list_first_entry__56 {
    ($ptr:expr) => {
        unsafe { list_entry__54!((*$ptr).next) }
    };
}

/// list_first_entry - get the first element from a list
/// @ptr:	the list head to take the element from.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
///
/// Note, that list is expected to be not empty.
macro_rules! list_first_entry__62 {
    ($ptr:expr) => {
        unsafe { list_entry__34!((*$ptr).next) }
    };
}

/// list_first_entry - get the first element from a list
/// @ptr:	the list head to take the element from.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
///
/// Note, that list is expected to be not empty.
macro_rules! list_first_entry__14 {
    ($ptr:expr) => {
        unsafe { list_entry__37!((*$ptr).next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__49 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__29!((*$pos).$member.next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__13 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__37!((*$pos).$member.next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__59 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__54!((*$pos).$member.next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__42 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__34!((*$pos).$member.next) }
    };
}

macro_rules! lockdep_assert_held {
    ($l:expr) => {
        __assume_ctx_lock!($l);
    };
}

/// min_t - return minimum of two values, using the specified type
/// @type: data type to use
/// @x: first value
/// @y: second value
macro_rules! min_t {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once__5!($type, $x, $y)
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

macro_rules! offsetof__2 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, dev) as u64
    };
}

macro_rules! offsetof__20 {
    () => {
        core::mem::offset_of!(input_handle, h_node) as u64
    };
}

macro_rules! offsetof__12 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, node) as u64
    };
}

macro_rules! offsetof__98 {
    () => {
        core::mem::offset_of!(input_dev, timer) as u64
    };
}

macro_rules! offsetof__99 {
    () => {
        core::mem::offset_of!(input_handler, node) as u64
    };
}

macro_rules! offsetof__25 {
    () => {
        core::mem::offset_of!(input_handle, d_node) as u64
    };
}

macro_rules! offsetof__144 {
    () => {
        core::mem::offset_of!(input_dev, node) as u64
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
macro_rules! printk__3 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        printk_index_wrap!($fmt, $__VA_ARGS____0, $__VA_ARGS____1);
    };
}

/// Some subsystems have their own custom printk that applies a va_format to a
/// generic format, for example, to include a device number or other metadata
/// alongside the format supplied by the caller.
///
/// In order to store these in the way they would be emitted by the printk
/// infrastructure, the subsystem provides us with the start, fixed string, and
/// any subsequent text in the format string.
///
/// We take a variable argument list as pr_fmt/dev_fmt/etc are sometimes passed
/// as multiple arguments (eg: `"%s: ", "blah"`), and we must only take the
/// first one.
///
/// subsys_fmt_prefix must be known at compile time, or compilation will fail
/// (since this is a mistake). If fmt or level is not known at compile time, no
/// index entry will be made (since this can legitimately happen).
macro_rules! printk_index_subsys_emit {
    () => {
        __printk_index_emit!();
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

macro_rules! raw_spin_lock_irq {
    ($lock:expr) => {
        unsafe { _raw_spin_lock_irq($lock) };
    };
}

macro_rules! raw_spin_lock_irqsave {
    ($lock:expr, $flags:expr) => {
        typecheck!(u64);
        $flags = unsafe { _raw_spin_lock_irqsave($lock) };
    };
}

macro_rules! raw_spin_unlock_irq {
    ($lock:expr) => {
        unsafe { _raw_spin_unlock_irq($lock) };
    };
}

macro_rules! raw_spin_unlock_irqrestore {
    ($lock:expr, $flags:expr) => {
        typecheck!(u64);
        unsafe { _raw_spin_unlock_irqrestore($lock, $flags) };
    };
}

macro_rules! rcu_lock_acquire {
    () => {};
}

macro_rules! rcu_lock_release {
    () => {};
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

macro_rules! spin_lock_irqsave {
    ($lock:expr, $flags:expr) => {
        raw_spin_lock_irqsave!(spinlock_check($lock), $flags);
        __release!();
        __acquire!();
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

/// swap - swap values of @a and @b
/// @a: first value
/// @b: second value
macro_rules! swap__4 {
    ($a:expr, $b:expr) => {
        let __tmp: *mut input_value = $a;
        $a = $b;
        $b = __tmp;
    };
}

macro_rules! test_bit {
    ($nr:expr, $addr:expr) => {
        bitop!($nr, $addr)
    };
}

macro_rules! test_bit__3 {
    ($nr:expr, $addr:expr) => {
        bitop__6!($nr, $addr)
    };
}

macro_rules! test_bit__10 {
    ($nr:expr, $addr:expr) => {
        bitop__23!($nr, $addr)
    };
}

macro_rules! test_bit__2 {
    ($nr:expr, $addr:expr) => {
        bitop__2!($nr, $addr)
    };
}

macro_rules! test_bit__5 {
    ($nr:expr, $addr:expr) => {
        bitop__15!($nr, $addr)
    };
}

macro_rules! timer_container_of__6 {
    ($callback_timer:expr) => {
        container_of__90!($callback_timer)
    };
}

/// timer_setup - prepare a timer for first use
/// @timer: the timer in question
/// @callback: the function to call when timer expires
/// @flags: any TIMER_* flags
///
/// Regular timer initialization should use either DEFINE_TIMER() above,
/// or timer_setup(). For timers on the stack, timer_setup_on_stack() must
/// be used and must be balanced with a call to timer_destroy_on_stack().
macro_rules! timer_setup__2 {
    ($timer:expr, $flags:expr) => {
        __timer_init__2!($timer, $flags);
    };
}

macro_rules! to_input_dev {
    ($d:expr) => {
        {
            let mut __v: *mut input_dev;
            __v = unsafe {
                (((($d) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__2!(input_dev) as isize)) as *mut ())
                    as *mut input_dev
            };
            __v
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

macro_rules! wake_up {
    ($x:expr) => {
        unsafe {
            __wake_up(
                $x,
                (0x00000001i32 | 0x00000002i32) as u32,
                1i32,
                core::ptr::null_mut::<()>(),
            )
        };
    };
}

unsafe extern "C" {
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static cpuinfo_op: seq_operations;
    static mut jiffies: u64;
    static mut sighand_cachep: *mut kmem_cache;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static mut input_poller_attribute_group: attribute_group;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn _printk(arg0: *const u8, ...) -> i32;
    fn dump_stack();
    fn __compiletime_assert_4();
    fn __compiletime_assert_5();
    fn __compiletime_assert_6();
    fn __compiletime_assert_9();
    fn __compiletime_assert_10();
    fn __xadd_wrong_size();
    fn _find_next_bit(arg0: *const u64, arg1: u64, arg2: u64) -> u64;
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn strcpy(arg0: *mut u8, arg1: *const u8) -> *mut u8;
    fn __bitmap_subset(arg0: *const u64, arg1: *const u64, arg2: u32) -> bool;
    fn __bitmap_weight(arg0: *const u64, arg1: u32) -> u32;
    fn kstrtobool(arg0: *const u8, arg1: *mut bool) -> i32;
    fn snprintf(arg0: *mut u8, arg1: u64, arg2: *const u8, ...) -> i32;
    fn kasprintf(arg0: u32, arg1: *const u8, ...) -> *mut u8;
    fn add_input_randomness(arg0: u32, arg1: u32, arg2: u32);
    fn __bad_size_call_parameter();
    fn __compiletime_assert_62();
    fn lockdep_is_held(arg0: *const ()) -> i32;
    fn _raw_spin_lock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_lock_irqsave(arg0: *mut raw_spinlock) -> u64;
    fn _raw_spin_unlock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irqrestore(arg0: *mut raw_spinlock, arg1: u64);
    fn synchronize_rcu();
    fn __rcu_read_lock();
    fn __rcu_read_unlock();
    fn rcu_is_watching() -> bool;
    fn __wake_up(arg0: *mut wait_queue_head, arg1: u32, arg2: i32, arg3: *mut ()) -> i32;
    fn mutex_init_generic(arg0: *mut mutex);
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_lock_interruptible(arg0: *mut mutex) -> i32;
    fn mutex_unlock(arg0: *mut mutex);
    fn __msecs_to_jiffies(arg0: u32) -> u64;
    fn ktime_get() -> i64;
    fn ktime_mono_to_any(arg0: i64, arg1: u32) -> i64;
    fn timer_init_key(
        arg0: *mut timer_list,
        arg1: Option<unsafe extern "C" fn(*mut timer_list)>,
        arg2: u32,
        arg3: *const u8,
        arg4: *mut lock_class_key,
    );
    fn mod_timer(arg0: *mut timer_list, arg1: u64) -> i32;
    fn timer_delete_sync(arg0: *mut timer_list) -> i32;
    fn timer_delete(arg0: *mut timer_list) -> i32;
    fn ida_alloc_range(arg0: *mut ida, arg1: u32, arg2: u32, arg3: u32) -> i32;
    fn ida_free(arg0: *mut ida, arg1: u32);
    fn _dev_printk(arg0: *const u8, arg1: *const device, arg2: *const u8, ...);
    fn _dev_err(arg0: *const device, arg1: *const u8, ...);
    fn _dev_warn(arg0: *const device, arg1: *const u8, ...);
    fn sysfs_emit(arg0: *mut u8, arg1: *const u8, ...) -> i32;
    fn kobject_get_path(arg0: *const kobject, arg1: u32) -> *mut u8;
    fn add_uevent_var(arg0: *mut kobj_uevent_env, arg1: *const u8, ...) -> i32;
    fn class_register(arg0: *const class) -> i32;
    fn class_unregister(arg0: *const class);
    fn __devres_alloc_node(
        arg0: Option<unsafe extern "C" fn(*mut device, *mut ())>,
        arg1: u64,
        arg2: u32,
        arg3: i32,
        arg4: *const u8,
    ) -> *mut ();
    fn devres_free(arg0: *mut ());
    fn devres_add(arg0: *mut device, arg1: *mut ());
    fn devres_destroy(
        arg0: *mut device,
        arg1: Option<unsafe extern "C" fn(*mut device, *mut ())>,
        arg2: Option<unsafe extern "C" fn(*mut device, *mut (), *mut ()) -> i32>,
        arg3: *mut (),
    ) -> i32;
    fn __compiletime_assert_255();
    fn __compiletime_assert_256();
    fn __compiletime_assert_257();
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_388();
    fn __compiletime_assert_409();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_415();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn register_chrdev_region(arg0: u32, arg1: u32, arg2: *const u8) -> i32;
    fn unregister_chrdev_region(arg0: u32, arg1: u32);
    fn __module_get(arg0: *mut module);
    fn module_put(arg0: *mut module);
    fn dev_set_name(arg0: *mut device, arg1: *const u8, ...) -> i32;
    fn device_initialize(arg0: *mut device);
    fn device_add(arg0: *mut device) -> i32;
    fn device_del(arg0: *mut device);
    fn put_device(arg0: *mut device);
    fn input_ff_destroy(arg0: *mut input_dev);
    fn input_mt_destroy_slots(arg0: *mut input_dev);
    fn proc_mkdir(arg0: *const u8, arg1: *mut proc_dir_entry) -> *mut proc_dir_entry;
    fn proc_create(
        arg0: *const u8,
        arg1: u16,
        arg2: *mut proc_dir_entry,
        arg3: *const proc_ops,
    ) -> *mut proc_dir_entry;
    fn remove_proc_entry(arg0: *const u8, arg1: *mut proc_dir_entry);
    fn seq_read(arg0: *mut file, arg1: *mut u8, arg2: u64, arg3: *mut i64) -> i64;
    fn seq_lseek(arg0: *mut file, arg1: i64, arg2: i32) -> i64;
    fn seq_write(arg0: *mut seq_file, arg1: *const (), arg2: u64) -> i32;
    fn seq_printf(arg0: *mut seq_file, arg1: *const u8, ...);
    fn seq_putc(arg0: *mut seq_file, arg1: u8);
    fn __seq_puts(arg0: *mut seq_file, arg1: *const u8);
    #[link_name = "strlen"]
    fn __builtin_strlen(arg0: *const u8) -> u64;
    fn seq_open_private(arg0: *mut file, arg1: *const seq_operations, arg2: i32) -> i32;
    fn seq_release_private(arg0: *mut inode, arg1: *mut file) -> i32;
    fn seq_list_start(arg0: *mut list_head, arg1: i64) -> *mut list_head;
    fn seq_list_next(
        arg0: *mut (),
        arg1: *mut list_head,
        arg2: *mut i64,
    ) -> *mut list_head;
    fn input_bits_to_string(arg0: *mut u8, arg1: i32, arg2: u64, arg3: bool) -> i32;
    fn input_mt_release_slots(arg0: *mut input_dev);
    fn input_dev_poller_finalize(arg0: *mut input_dev_poller);
    fn input_dev_poller_start(arg0: *mut input_dev_poller);
    fn input_dev_poller_stop(arg0: *mut input_dev_poller);
    fn __compiletime_assert_467();
    fn __compiletime_assert_468();
    fn __compiletime_assert_469();
    fn __compiletime_assert_477();
    fn __compiletime_assert_486();
    fn __compiletime_assert_487();
    fn __compiletime_assert_488();
    fn __compiletime_assert_489();
    fn __compiletime_assert_491();
    fn __compiletime_assert_492();
    fn __compiletime_assert_493();
    fn __compiletime_assert_501();
    fn __compiletime_assert_505();
    fn __compiletime_assert_527();
    fn __compiletime_assert_530();
    fn __compiletime_assert_533();
    fn __compiletime_assert_536();
    fn __compiletime_assert_543();
    fn __compiletime_assert_546();
    fn __compiletime_assert_549();
    fn __compiletime_assert_605();
    fn __compiletime_assert_606();
    fn __compiletime_assert_619();
    fn __compiletime_assert_626();
    fn __compiletime_assert_634();
    fn __compiletime_assert_635();
    fn __compiletime_assert_639();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
    #[link_name = "llvm.is.constant.i8"]
    fn __slate_intrinsic_70b71f185ebb8c4a(arg0: u8) -> bool;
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

impl __SlateRecord_types_h_188 {
    const ZERO: Self = Self {
        counter: 0i32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_types_h_195 {
    counter: i64,
}

impl __SlateRecord_types_h_195 {
    const ZERO: Self = Self {
        counter: 0i64,
    };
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
union __SlateRecord_qspinlock_types_h_15 {
    val: __SlateRecord_types_h_188,
    __slate_anon_1: __SlateRecord_qspinlock_types_h_24,
    __slate_anon_2: __SlateRecord_qspinlock_types_h_28,
}

impl __SlateRecord_qspinlock_types_h_15 {
    const ZERO: Self = Self {
        val: __SlateRecord_types_h_188::ZERO,
    };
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
struct static_call_site {
    addr: i32,
    key: i32,
}

// __ADDRESSABLE() is used to ensure the key symbol doesn't get stripped from
// the symbol table so that objtool can reference it when it generates the
// .static_call_sites section.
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

impl qspinlock {
    const ZERO: Self = Self {
        __slate_anon_0: __SlateRecord_qspinlock_types_h_15::ZERO,
    };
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

#[repr(C)]
#[derive(Clone, Copy)]
struct raw_spinlock {
    raw_lock: qspinlock,
}

impl raw_spinlock {
    const ZERO: Self = Self {
        raw_lock: qspinlock::ZERO,
    };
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
struct __SlateRecord_find_h_67 {}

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
fn generic___set_bit(nr: u64, addr: *mut u64) {
    let mask: u64 = BIT_MASK!(nr);
    let p: *mut u64 = (addr as *mut u64).wrapping_offset(BIT_WORD!(nr) as isize);
    unsafe {
        *p |= mask;
    }
}

#[inline(always)]
fn generic___clear_bit(nr: u64, addr: *mut u64) {
    let mask: u64 = BIT_MASK!(nr);
    let p: *mut u64 = (addr as *mut u64).wrapping_offset(BIT_WORD!(nr) as isize);
    unsafe {
        *p &= !mask;
    }
}

#[inline(always)]
fn generic___change_bit(nr: u64, addr: *mut u64) {
    let mask: u64 = BIT_MASK!(nr);
    let p: *mut u64 = (addr as *mut u64).wrapping_offset(BIT_WORD!(nr) as isize);
    unsafe {
        *p ^= mask;
    }
}

#[inline(always)]
fn generic___test_and_clear_bit(nr: u64, addr: *mut u64) -> bool {
    let mask: u64 = BIT_MASK!(nr);
    let p: *mut u64 = (addr as *mut u64).wrapping_offset(BIT_WORD!(nr) as isize);
    let old: u64 = unsafe { *p };
    unsafe {
        *p = old & !mask;
    }
    old & mask != 0
}

// const_*() definitions provide good compile-time optimizations when
// the passed arguments can be resolved at compile time.
#[inline(always)]
fn const_test_bit(nr: u64, addr: *const u64) -> bool {
    let p: *const u64 = (addr as *const u64).wrapping_offset(BIT_WORD!(nr) as isize);
    let mask: u64 = BIT_MASK!(nr);
    let val: u64 = unsafe { *p };
    val & mask != 0
}

#[inline(always)]
fn arch___set_bit(nr: u64, addr: *mut u64) {
    unsafe {
        core::arch::asm!(
            " btsq  {1:r},({0:r})",
            in(reg) addr as *mut i64,
            in(reg) nr,
            options(nostack, att_syntax),
        );
    }
}

#[inline(always)]
fn arch___clear_bit(nr: u64, addr: *mut u64) {
    unsafe {
        core::arch::asm!(
            " btrq  {1:r},({0:r})",
            in(reg) addr as *mut i64,
            in(reg) nr,
            options(nostack, att_syntax),
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[inline(always)]
fn arch___change_bit(nr: u64, addr: *mut u64) {
    unsafe {
        core::arch::asm!(
            " btcq  {1:r},({0:r})",
            in(reg) addr as *mut i64,
            in(reg) nr,
            options(nostack, att_syntax),
        );
    }
}

#[inline(always)]
fn arch___test_and_clear_bit(nr: u64, addr: *mut u64) -> bool {
    let mut oldbit: bool = false;
    {
        let __t0: u8;
        unsafe {
            core::arch::asm!(
                " btrq  {2:r},({1:r})\nsetc {0}",
                lateout(reg_byte) __t0,
                in(reg) addr as *mut i64,
                in(reg) nr,
                options(nostack, att_syntax),
            );
        }
        oldbit = __t0 != 0;
    }
    oldbit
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

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

#[inline(always)]
fn instrument_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_write!(v, size);
}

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
fn instrument_atomic_read(v: *const (), size: u64) {
    kasan_check_read(v, size as u32);
    kcsan_check_atomic_read!(v, size);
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
fn ___set_bit(nr: u64, addr: *mut u64) {
    instrument_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch___set_bit(nr, addr);
}

#[inline(always)]
fn ___clear_bit(nr: u64, addr: *mut u64) {
    instrument_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch___clear_bit(nr, addr);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

#[inline(always)]
fn ___change_bit(nr: u64, addr: *mut u64) {
    instrument_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch___change_bit(nr, addr);
}

#[inline(always)]
fn __instrument_read_write_bitop(nr: i64, addr: *mut u64) {
    if IS_ENABLED!() != 0 {
        // We treat non-atomic read-write bitops a little more special.
        // Given the operations here only modify a single bit, assuming
        // non-atomicity of the writer is sufficient may be reasonable
        // for certain usage (and follows the permissible nature of the
        // assume-plain-writes-atomic rule):
        // 1. report read-modify-write races -> check read;
        // 2. do not report races with marked readers, but do report
        //    races with unmarked readers -> check "atomic" write.
        kcsan_check_read!(
            addr.wrapping_offset(BIT_WORD!(nr) as isize),
            core::mem::size_of::<i64>() as u64
        );
        // Use generic write instrumentation, in case other sanitizers
        // or tools are enabled alongside KCSAN.
        instrument_write(
            addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
            core::mem::size_of::<i64>() as u64,
        );
    } else {
        instrument_read_write(
            addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
            core::mem::size_of::<i64>() as u64,
        );
    }
}

#[inline(always)]
fn ___test_and_clear_bit(nr: u64, addr: *mut u64) -> bool {
    __instrument_read_write_bitop(nr as i64, addr);
    arch___test_and_clear_bit(nr, addr)
}

#[inline(always)]
fn _test_bit(nr: u64, addr: *const u64) -> bool {
    instrument_atomic_read(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_bit(nr, addr)
}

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

// assign_bit - Assign value to a bit in memory
// @nr: the bit to set
// @addr: the address to start counting from
// @value: the value to assign
// LIST_HEAD - definition of a &struct list_head with initialization values
// @name: name of the list_head
fn INIT_LIST_HEAD(list: *mut list_head) {
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_4() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).next, list);
    }
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_5() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).prev, list);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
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
struct mutex_waiter {}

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
        unsafe { __compiletime_assert_6() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*prev).next, new);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

fn list_add_tail(new: *mut list_head, head: *mut list_head) {
    __list_add(new, unsafe { (*head).prev }, head);
}

fn __list_del(prev: *mut list_head, next: *mut list_head) {
    unsafe {
        (*next).prev = prev;
    }
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_9() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*prev).next, next);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {}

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

fn list_is_head(list: *const list_head, head: *const list_head) -> i32 {
    (list == head) as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

fn list_empty(head: *const list_head) -> i32 {
    let mut __v0: *mut list_head;
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_10() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*head).next) as *const *mut list_head,
        )
    };
    (__v0 == (head as *mut list_head)) as i32
}

// list_for_each	-	iterate over a list
// @pos:	the &struct list_head to use as a loop cursor.
// @head:	the head for your list.
// list_for_each_entry	-	iterate over list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
// list_for_each_entry_safe - iterate over list of given type safe against removal of list entry
// @pos:	the type * to use as a loop cursor.
// @n:		another type * to use as temporary storage
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
#[inline(always)]
fn arch_atomic_add_return(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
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
    i.wrapping_add(__v0)
}

#[inline(always)]
fn raw_atomic_add_return(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_add_return(i, v)
}

#[inline(always)]
fn raw_atomic_inc_return(v: *mut __SlateRecord_types_h_188) -> i32 {
    raw_atomic_add_return(1i32, v)
}

#[inline(always)]
fn atomic_inc_return(v: *mut __SlateRecord_types_h_188) -> i32 {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_inc_return(v)
}

#[inline(always)]
fn ERR_PTR(error: i64) -> *mut () {
    error as *mut ()
}

#[inline(always)]
fn IS_ERR(ptr: *const ()) -> bool {
    IS_ERR_VALUE!(ptr as u64) != 0
}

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
    unsafe { _find_next_bit(addr, size, offset) }
}

// same as for_each_set_bit() but use bit as value to start with
#[repr(C)]
#[derive(Clone, Copy)]
struct jump_entry {
    code: i32,
    target: i32,
    key: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

#[inline(always)]
fn bitmap_subset(src1: *const u64, src2: *const u64, nbits: u32) -> bool {
    if small_const_nbits__2!(nbits) {
        return (unsafe { *src1 }) & !unsafe { *src2 } & BITMAP_LAST_WORD_MASK!(nbits)
            == 0;
    } else {
        return unsafe { __bitmap_subset(src1, src2, nbits) };
    }
}

#[inline(always)]
fn bitmap_weight(src: *const u64, nbits: u32) -> u32 {
    if small_const_nbits__2!(nbits) {
        return hweight_long((unsafe { *src }) & BITMAP_LAST_WORD_MASK!(nbits)) as u32;
    }
    unsafe { __bitmap_weight(src, nbits) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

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
struct __kernel_timespec {
    tv_sec: i64,
    tv_nsec: i64,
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
struct timespec64 {
    tv_sec: i64,
    tv_nsec: i64,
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
struct restart_block {
    arch_data: u64,
    r#fn: Option<unsafe extern "C" fn(*mut restart_block) -> i64>,
    __slate_anon_2: __SlateRecord_restart_block_h_29,
}

#[inline(always)]
fn get_current() -> *mut task_struct {
    if IS_ENABLED!() != 0 {
        let mut __v0: *mut task_struct;
        if true {
            unsafe { __compiletime_assert_62() };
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
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits128U0,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct orc_entry {
    sp_offset: i16,
    bp_offset: i16,
    __slate_bits_0: __slate_bits::__SlateBits129U0,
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
struct thread_info {
    flags: u64,
    syscall_work: u64,
    status: u32,
    cpu: u32,
}

// 32-bit address space on 64 bits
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

impl optimistic_spin_queue {
    const ZERO: Self = Self {
        tail: __SlateRecord_types_h_188::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwlock {
    raw_lock: qrwlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mutex {
    owner: __SlateRecord_types_h_195,
    wait_lock: raw_spinlock,
    osq: optimistic_spin_queue,
    first_waiter: *mut mutex_waiter,
}

impl mutex {
    const ZERO: Self = Self {
        owner: __SlateRecord_types_h_195::ZERO,
        wait_lock: raw_spinlock::ZERO,
        osq: optimistic_spin_queue::ZERO,
        first_waiter: core::ptr::null_mut(),
    };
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct timerqueue_head {
    rb_root: rb_root_cached,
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
struct timerqueue_linked_node {
    node: rb_node_linked,
    expires: i64,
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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
struct sigaction {
    sa_handler: Option<unsafe extern "C" fn(i32)>,
    sa_flags: u64,
    sa_restorer: Option<unsafe extern "C" fn()>,
    sa_mask: __SlateRecord_signal_h_23,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq_flags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct k_sigaction {
    sa: sigaction,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
}

// Always evaluate the 'subclass' argument to avoid that the compiler
// warns about set-but-not-used variables when building with
// CONFIG_DEBUG_LOCK_ALLOC=n and with W=1.
#[inline(always)]
fn spinlock_check(lock: *mut spinlock) -> *mut raw_spinlock {
    unsafe { core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock) }
}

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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

#[inline(always)]
fn spin_unlock_irqrestore(lock: *mut spinlock, flags: u64) {
    unsafe {
        raw_spin_unlock_irqrestore!(
            core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock),
            flags
        );
    }
}

static class_spinlock_irq_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_spinlock_h_620 {
    lock: *mut spinlock,
}

#[inline(always)]
fn class_spinlock_irq_destructor(_T: *mut __SlateRecord_spinlock_h_620) {
    spin_unlock_irq(unsafe { (*_T).lock });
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

#[inline(always)]
fn class_spinlock_irq_lock_ptr(_T: &__SlateRecord_spinlock_h_620) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut spinlock) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

#[inline(always)]
fn class_spinlock_irq_constructor(l: *mut spinlock) -> __SlateRecord_spinlock_h_620 {
    let mut _t: __SlateRecord_spinlock_h_620 = __SlateRecord_spinlock_h_620 {
        lock: l,
    };
    let _T: *mut __SlateRecord_spinlock_h_620 = core::ptr::addr_of_mut!(_t);
    spin_lock_irq(unsafe { (*_T).lock });
    return _t;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_struct {}

#[inline(always)]
fn __class_spinlock_irq_cleanup_ctx(_T: *mut *mut __SlateRecord_spinlock_h_620) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_spinlock_h_642 {
    lock: *mut spinlock,
    flags: u64,
}

impl __SlateRecord_spinlock_h_642 {
    const ZERO: Self = Self {
        lock: core::ptr::null_mut(),
        flags: 0u64,
    };
}

#[inline(always)]
fn class_spinlock_irqsave_destructor(_T: *mut __SlateRecord_spinlock_h_642) {
    unsafe { spin_unlock_irqrestore((*_T).lock, (*_T).flags) };
}

#[inline(always)]
fn class_spinlock_irqsave_constructor(l: *mut spinlock) -> __SlateRecord_spinlock_h_642 {
    let mut _t: __SlateRecord_spinlock_h_642 = __SlateRecord_spinlock_h_642 {
        lock: l,
        ..__SlateRecord_spinlock_h_642::ZERO
    };
    let _T: *mut __SlateRecord_spinlock_h_642 = core::ptr::addr_of_mut!(_t);
    unsafe {
        spin_lock_irqsave!((*_T).lock, (*_T).flags);
    }
    return _t;
}

#[inline(always)]
fn __class_spinlock_irqsave_cleanup_ctx(_T: *mut *mut __SlateRecord_spinlock_h_642) {}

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
struct uprobe {}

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
struct uprobe_xol_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq_ids {
    __slate_anon_0: __SlateRecord_rseq_types_h_74,
    node_id: u32,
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
struct xol_area {}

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
struct ldt_struct {}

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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct unwind_cache {
    unwind_completed: u64,
    nr_entries: u32,
    entries: [u64; 0],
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
struct dev_pagemap {}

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
struct vm_operations_struct {}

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
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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
    __slate_bits_0: __slate_bits::__SlateBits269U0,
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
    __slate_bits_0: __slate_bits::__SlateBits65U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits65U1,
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
    __slate_bits_2: __slate_bits::__SlateBits65U2,
    mce_kill_me: callback_head,
    mce_count: i32,
    kretprobe_instances: llist_head,
    rethooks: llist_head,
    l1d_flush_kill: callback_head,
    unwind_info: unwind_task_info,
    thread: thread_struct,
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
struct rcu_gp_seq {
    norm: u64,
    exp: u64,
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
    __acquire_shared!();
    rcu_lock_acquire!();
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
}

fn rcu_read_unlock() {
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
    rcu_lock_release!(); // Keep acq info for rls diags.
    __release_shared!();
    unsafe { __rcu_read_unlock() };
}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_input_h_480 {
    constant: ff_constant_effect,
    ramp: ff_ramp_effect,
    periodic: ff_periodic_effect,
    condition: [ff_condition_effect; 2],
    rumble: ff_rumble_effect,
    haptic: ff_haptic_effect,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {}

#[inline(always)]
fn class_rcu_constructor() -> __SlateRecord_rcupdate_h_1216 {
    let mut _t: __SlateRecord_rcupdate_h_1216 = __SlateRecord_rcupdate_h_1216 {
        lock: 1i32 as *mut (),
    };
    let _T: *mut __SlateRecord_rcupdate_h_1216 = core::ptr::addr_of_mut!(_t);
    rcu_read_lock();
    return _t;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ns_common {}

fn __mutex_init(lock: *mut mutex, name: *const u8, key: *mut lock_class_key) {
    unsafe { mutex_init_generic(lock) };
}

static class_mutex_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mutex_h_253 {
    lock: *mut mutex,
}

impl __SlateRecord_mutex_h_253 {
    const ZERO: Self = Self {
        lock: core::ptr::null_mut(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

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

#[inline(always)]
fn class_mutex_constructor(l: *mut mutex) -> __SlateRecord_mutex_h_253 {
    let mut _t: __SlateRecord_mutex_h_253 = __SlateRecord_mutex_h_253 {
        lock: l,
    };
    let _T: *mut __SlateRecord_mutex_h_253 = core::ptr::addr_of_mut!(_t);
    unsafe { mutex_lock((*_T).lock) };
    return _t;
}

static class_mutex_intr_is_conditional: bool = true;

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
}

#[inline(always)]
fn class_mutex_intr_destructor(_T: *mut __SlateRecord_mutex_h_253) {
    if (unsafe { __GUARD_IS_ERR!((*_T).lock) }) != 0 {
        return;
    }
    class_mutex_destructor(_T);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sock {}

#[inline(always)]
fn class_mutex_intr_constructor(l: *mut mutex) -> __SlateRecord_mutex_h_253 {
    let mut __v0: __SlateRecord_mutex_h_253;
    let mut _t: __SlateRecord_mutex_h_253 = __SlateRecord_mutex_h_253 {
        lock: l,
    };
    let _T: *mut __SlateRecord_mutex_h_253 = core::ptr::addr_of_mut!(_t);
    let _RET: i32 = unsafe { mutex_lock_interruptible((*_T).lock) };
    if !::slate_support::opaque_is_null(unsafe { (*_T).lock }) && _RET != 0 {
        unsafe {
            (*_T).lock = ERR_PTR(_RET as i64) as *mut mutex;
        }
    }
    __v0 = _t;
    let t: __SlateRecord_mutex_h_253 = __v0;
    return t;
}

#[inline(always)]
fn class_mutex_intr_lock_ptr(_T: &__SlateRecord_mutex_h_253) -> *mut () {
    class_mutex_lock_ptr(_T)
}

#[inline(always)]
fn __class_mutex_cleanup_ctx(_T: *mut *mut __SlateRecord_mutex_h_253) {}

#[inline(always)]
fn __class_mutex_intr_cleanup_ctx(_T: *mut *mut __SlateRecord_mutex_h_253) {}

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
struct old_timespec32 {
    tv_sec: i32,
    tv_nsec: i32,
}

fn _msecs_to_jiffies(m: u32) -> u64 {
    ((m as i64).wrapping_add(MSEC_PER_SEC / (HZ as i64)).wrapping_sub(1)
        / (MSEC_PER_SEC / (HZ as i64))) as u64
}

#[inline(always)]
fn msecs_to_jiffies(m: u32) -> u64 {
    if unsafe { __slate_intrinsic_1c5364fcd9da51fe(m) } {
        if (m as i32) < 0 {
            return MAX_JIFFY_OFFSET!() as u64;
        }
        return _msecs_to_jiffies(m);
    } else {
        return unsafe { __msecs_to_jiffies(m) };
    }
}

fn ktime_set(secs: i64, nsecs: u64) -> i64 {
    if unlikely!(secs >= KTIME_SEC_MAX) != 0 {
        return KTIME_MAX;
    }
    secs.wrapping_mul(NSEC_PER_SEC).wrapping_add(nsecs as i64)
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
struct wake_irq {}

fn ktime_compare(cmp1: i64, cmp2: i64) -> i32 {
    if cmp1 < cmp2 {
        return -1;
    }
    if cmp1 > cmp2 {
        return 1;
    }
    0
}

fn ktime_mono_to_real(mono: i64) -> i64 {
    unsafe { ktime_mono_to_any(mono, TK_OFFS_REAL) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_qos {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct fwnode_handle {}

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
struct folio_queue {}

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
union __SlateRecord_uio_h_78 {
    nr_segs: u64,
    folioq_slot: u8,
    xarray_start: i64,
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
struct kmem_cache {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct mnt_idmap {}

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
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_286 {
    val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
struct mmap_action {
    __slate_anon_0: __SlateRecord_mm_types_h_830,
    r#type: u32,
    error_override: i32,
    __slate_bits_0: __slate_bits::__SlateBits395U0,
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

// Opaque type representing current VMA (vm_area_struct) flag state. Must be
// accessed via vma_flags_xxx() helper functions.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_869 {
    __vma_flags: [u64; 1],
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

#[repr(C)]
#[derive(Clone, Copy)]
struct xarray {
    xa_lock: spinlock,
    xa_flags: u32,
    xa_head: *mut (),
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
// Set the IDR flag and the IDR_FREE tag
#[repr(C)]
#[derive(Clone, Copy)]
struct ida {
    xa: xarray,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct input_id {
    bustype: u16,
    vendor: u16,
    product: u16,
    version: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct input_absinfo {
    value: i32,
    minimum: i32,
    maximum: i32,
    fuzz: i32,
    flat: i32,
    resolution: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct input_keymap_entry {
    flags: u8,
    len: u8,
    index: u16,
    keycode: u32,
    scancode: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ff_replay {
    length: u16,
    delay: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ff_trigger {
    button: u16,
    interval: u16,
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
struct ff_envelope {
    attack_length: u16,
    attack_level: u16,
    fade_length: u16,
    fade_level: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ff_constant_effect {
    level: i16,
    envelope: ff_envelope,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ff_ramp_effect {
    start_level: i16,
    end_level: i16,
    envelope: ff_envelope,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ff_condition_effect {
    right_saturation: u16,
    left_saturation: u16,
    right_coeff: i16,
    left_coeff: i16,
    deadband: u16,
    center: i16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ff_periodic_effect {
    waveform: u16,
    period: u16,
    magnitude: i16,
    offset: i16,
    phase: u16,
    envelope: ff_envelope,
    custom_len: u32,
    custom_data: *mut i16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ff_rumble_effect {
    strong_magnitude: u16,
    weak_magnitude: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ff_haptic_effect {
    hid_usage: u16,
    vendor_id: u16,
    vendor_waveform_page: u8,
    intensity: u16,
    repeat_count: u16,
    retrigger_period: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ff_effect {
    r#type: u16,
    id: i16,
    direction: u16,
    trigger: ff_trigger,
    replay: ff_replay,
    u: __SlateRecord_input_h_480,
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
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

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
    __slate_bits_0: __slate_bits::__SlateBits456U0,
    vm_ops: *const vm_operations_struct,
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
struct sysfs_ops {
    show: Option<unsafe extern "C" fn(*mut kobject, *mut attribute, *mut u8) -> i64>,
    store: Option<unsafe extern "C" fn(*mut kobject, *mut attribute, *const u8, u64) -> i64>,
}

// Permissions on a sysfs file: you didn't miss the 0 prefix did you?
// USER_READABLE >= GROUP_READABLE >= OTHER_READABLE
// USER_WRITABLE >= GROUP_WRITABLE
// OTHER_WRITABLE?  Generally considered a bad idea.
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
    __slate_bits_0: __slate_bits::__SlateBits458U0,
}

fn kobject_name(kobj: *const kobject) -> *const u8 {
    unsafe { (*kobj).name }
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
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kset_uevent_ops {
    filter: Option<unsafe extern "C" fn(*const kobject) -> i32>,
    name: Option<unsafe extern "C" fn(*const kobject) -> *const u8>,
    uevent: Option<unsafe extern "C" fn(*const kobject, *mut kobj_uevent_env) -> i32>,
}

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
struct kset {
    list: list_head,
    list_lock: spinlock,
    kobj: kobject,
    uevent_ops: *const kset_uevent_ops,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

#[repr(C)]
#[derive(Clone, Copy)]
struct pm_message {
    event: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_ops {
    prepare: Option<unsafe extern "C" fn(*mut device) -> i32>,
    complete: Option<unsafe extern "C" fn(*mut device)>,
    suspend: Option<unsafe extern "C" fn(*mut device) -> i32>,
    resume: Option<unsafe extern "C" fn(*mut device) -> i32>,
    freeze: Option<unsafe extern "C" fn(*mut device) -> i32>,
    thaw: Option<unsafe extern "C" fn(*mut device) -> i32>,
    poweroff: Option<unsafe extern "C" fn(*mut device) -> i32>,
    restore: Option<unsafe extern "C" fn(*mut device) -> i32>,
    suspend_late: Option<unsafe extern "C" fn(*mut device) -> i32>,
    resume_early: Option<unsafe extern "C" fn(*mut device) -> i32>,
    freeze_late: Option<unsafe extern "C" fn(*mut device) -> i32>,
    thaw_early: Option<unsafe extern "C" fn(*mut device) -> i32>,
    poweroff_late: Option<unsafe extern "C" fn(*mut device) -> i32>,
    restore_early: Option<unsafe extern "C" fn(*mut device) -> i32>,
    suspend_noirq: Option<unsafe extern "C" fn(*mut device) -> i32>,
    resume_noirq: Option<unsafe extern "C" fn(*mut device) -> i32>,
    freeze_noirq: Option<unsafe extern "C" fn(*mut device) -> i32>,
    thaw_noirq: Option<unsafe extern "C" fn(*mut device) -> i32>,
    poweroff_noirq: Option<unsafe extern "C" fn(*mut device) -> i32>,
    restore_noirq: Option<unsafe extern "C" fn(*mut device) -> i32>,
    runtime_suspend: Option<unsafe extern "C" fn(*mut device) -> i32>,
    runtime_resume: Option<unsafe extern "C" fn(*mut device) -> i32>,
    runtime_idle: Option<unsafe extern "C" fn(*mut device) -> i32>,
}

impl dev_pm_ops {
    const ZERO: Self = Self {
        prepare: None,
        complete: None,
        suspend: None,
        resume: None,
        freeze: None,
        thaw: None,
        poweroff: None,
        restore: None,
        suspend_late: None,
        resume_early: None,
        freeze_late: None,
        thaw_early: None,
        poweroff_late: None,
        restore_early: None,
        suspend_noirq: None,
        resume_noirq: None,
        freeze_noirq: None,
        thaw_noirq: None,
        poweroff_noirq: None,
        restore_noirq: None,
        runtime_suspend: None,
        runtime_resume: None,
        runtime_idle: None,
    };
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
struct pm_subsys_data {
    lock: spinlock,
    refcount: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_info {
    power_state: pm_message,
    __slate_bits_0: __slate_bits::__SlateBits483U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits483U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits483U2,
    links_count: u32,
    request: u32,
    runtime_status: i32,
    last_status: i32,
    runtime_error: i32,
    autosuspend_delay: i32,
    last_busy: u64,
    active_time: u64,
    suspended_time: u64,
    accounting_timestamp: u64,
    subsys_data: *mut pm_subsys_data,
    set_latency_tolerance: Option<unsafe extern "C" fn(*mut device, i32)>,
    qos: *mut dev_pm_qos,
    __slate_bits_3: __slate_bits::__SlateBits483U3,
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
struct dev_pm_domain {
    ops: dev_pm_ops,
    start: Option<unsafe extern "C" fn(*mut device) -> i32>,
    detach: Option<unsafe extern "C" fn(*mut device, bool)>,
    activate: Option<unsafe extern "C" fn(*mut device) -> i32>,
    sync: Option<unsafe extern "C" fn(*mut device)>,
    dismiss: Option<unsafe extern "C" fn(*mut device)>,
    set_performance_state: Option<unsafe extern "C" fn(*mut device, u32) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_cmd {}

#[repr(C)]
#[derive(Clone, Copy)]
struct bus_type {
    name: *const u8,
    dev_name: *const u8,
    bus_groups: *const *const attribute_group,
    dev_groups: *const *const attribute_group,
    drv_groups: *const *const attribute_group,
    r#match: Option<unsafe extern "C" fn(*mut device, *const device_driver) -> i32>,
    uevent: Option<unsafe extern "C" fn(*const device, *mut kobj_uevent_env) -> i32>,
    probe: Option<unsafe extern "C" fn(*mut device) -> i32>,
    sync_state: Option<unsafe extern "C" fn(*mut device)>,
    remove: Option<unsafe extern "C" fn(*mut device)>,
    shutdown: Option<unsafe extern "C" fn(*mut device)>,
    irq_get_affinity: Option<unsafe extern "C" fn(*mut device, u32) -> *const cpumask>,
    online: Option<unsafe extern "C" fn(*mut device) -> i32>,
    offline: Option<unsafe extern "C" fn(*mut device) -> i32>,
    suspend: Option<unsafe extern "C" fn(*mut device, pm_message) -> i32>,
    resume: Option<unsafe extern "C" fn(*mut device) -> i32>,
    num_vf: Option<unsafe extern "C" fn(*mut device) -> i32>,
    dma_configure: Option<unsafe extern "C" fn(*mut device) -> i32>,
    dma_cleanup: Option<unsafe extern "C" fn(*mut device)>,
    pm: *const dev_pm_ops,
    driver_override: bool,
    need_parent_lock: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct class {
    name: *const u8,
    class_groups: *const *const attribute_group,
    dev_groups: *const *const attribute_group,
    dev_uevent: Option<unsafe extern "C" fn(*const device, *mut kobj_uevent_env) -> i32>,
    devnode: Option<unsafe extern "C" fn(*const device, *mut u16) -> *mut u8>,
    class_release: Option<unsafe extern "C" fn(*const class)>,
    dev_release: Option<unsafe extern "C" fn(*mut device)>,
    shutdown_pre: Option<unsafe extern "C" fn(*mut device) -> i32>,
    ns_type: *const kobj_ns_type_operations,
    namespace: Option<unsafe extern "C" fn(*const device) -> *const ns_common>,
    get_ownership: Option<unsafe extern "C" fn(*const device, *mut __SlateRecord_uidgid_types_h_7, *mut __SlateRecord_uidgid_types_h_11)>,
    pm: *const dev_pm_ops,
}

impl class {
    const ZERO: Self = Self {
        name: core::ptr::null(),
        class_groups: core::ptr::null(),
        dev_groups: core::ptr::null(),
        dev_uevent: None,
        devnode: None,
        class_release: None,
        dev_release: None,
        shutdown_pre: None,
        ns_type: core::ptr::null(),
        namespace: None,
        get_ownership: None,
        pm: core::ptr::null(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhash_head {
    next: *mut rhash_head,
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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
struct module_param_attrs {}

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
fn __list_add_rcu(new: *mut list_head, prev: *mut list_head, next: *mut list_head) {
    if !__list_add_valid(new, prev, next) {
        return;
    }
    unsafe {
        (*new).next = next;
        (*new).prev = prev;
    }
    let _r_a_p__v: u64 = new as u64;
    if false && _r_a_p__v == 0 {
        if !(__native_word__2!()
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_255() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE!(
                *core::ptr::addr_of_mut!((*prev).next),
                _r_a_p__v as *mut list_head
            );
        }
    } else {
        kcsan_release!();
        if !__native_word__2!() {
            unsafe { __compiletime_assert_256() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if !(__native_word__2!()
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_257() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE!(
                *core::ptr::addr_of_mut!((*prev).next),
                RCU_INITIALIZER!(_r_a_p__v as *mut list_head)
            );
        }
    }
    unsafe {
        (*next).prev = new;
    }
}

fn list_add_rcu(new: *mut list_head, head: *mut list_head) {
    __list_add_rcu(new, head, unsafe { (*head).next });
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

fn list_add_tail_rcu(new: *mut list_head, head: *mut list_head) {
    __list_add_rcu(new, unsafe { (*head).prev }, head);
}

fn list_del_rcu(entry: *mut list_head) {
    __list_del_entry(entry);
    unsafe {
        (*entry).prev = (((0x122i32 as *mut ()) as *const u8)
            .wrapping_offset(_AC__2!() as isize) as *mut ()) as *mut list_head;
    }
}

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
#[repr(C)]
#[derive(Clone, Copy)]
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct exception_table_entry {
    insn: i32,
    fixup: i32,
    data: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct iommu_group {}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_iommu {}

#[repr(C)]
#[derive(Clone, Copy)]
struct msi_device_data {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_capability_h_24 {
    val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_device_h_108 {
    show: Option<unsafe extern "C" fn(*mut device, *mut device_attribute, *mut u8) -> i64>,
    show_const: Option<unsafe extern "C" fn(*mut device, *const device_attribute, *mut u8) -> i64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_device_h_114 {
    store: Option<unsafe extern "C" fn(*mut device, *mut device_attribute, *const u8, u64) -> i64>,
    store_const: Option<unsafe extern "C" fn(*mut device, *const device_attribute, *const u8, u64) -> i64>,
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
struct __SlateRecord_device_h_719 {
    name: *const u8,
    lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct bus_dma_region {}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_tlb_mem {}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_restriction {
    check: Option<unsafe extern "C" fn(*mut key, *const key_type, *const key_payload, *mut key) -> i32>,
    key: *mut key,
    keytype: *mut key_type,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct input_dev_poller {}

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

fn hrtimer_get_expires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer).node.expires }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct proc_dir_entry {}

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
struct __SlateRecord_input_c_1345 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1345_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1345_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1345_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1345_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1345_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1346 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1346_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1346_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1346_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1346_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1346_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1347 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1347_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1347_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1347_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1347_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1347_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1463 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1463_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1463_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1463_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1463_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1463_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1477 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1477_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1477_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1477_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1477_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1477_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1513 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1513_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1513_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1513_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1513_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1513_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1539 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1539_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1539_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1539_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1539_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1539_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1540 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1540_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1540_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1540_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1540_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1540_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1541 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1541_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1541_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1541_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1541_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1541_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1542 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1542_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1542_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1542_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1542_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1542_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1599 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1599_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1599_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1599_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1599_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1599_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1600 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1600_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1600_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1600_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1600_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1600_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1601 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1601_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1601_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1601_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1601_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1601_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1602 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1602_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1602_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1602_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1602_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1602_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1603 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1603_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1603_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1603_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1603_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1603_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1604 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1604_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1604_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1604_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1604_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1604_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1605 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1605_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1605_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1605_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1605_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1605_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1606 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1606_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1606_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1606_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1606_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1606_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1607 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1607_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1607_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1607_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1607_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_input_c_1607_6 {}

fn hrtimer_restart(timer: *mut hrtimer) {
    hrtimer_start_expires(timer, HRTIMER_MODE_ABS);
}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const ___GFP_LAST_BIT: u32 = 24;

const TK_OFFS_REAL: u32 = 0;

const TK_OFFS_BOOT: u32 = 1;

const XA_LOCK_IRQ: u32 = 1;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const INPUT_CLK_REAL: u32 = 0;

const INPUT_CLK_MONO: u32 = 1;

const INPUT_CLK_BOOT: u32 = 2;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits269U0 {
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
    pub struct __SlateBits65U0 {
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
    pub struct __SlateBits65U1 {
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
    pub struct __SlateBits272U0 {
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
    pub struct __SlateBits65U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits128U0 {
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
    pub struct __SlateBits456U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits458U0 {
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
    pub struct __SlateBits395U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits483U0 {
        #[bits(1)]
        pub can_wakeup: bool,
        #[bits(1)]
        pub async_suspend: bool,
        #[bits(1)]
        pub in_dpm_list: bool,
        #[bits(1)]
        pub is_prepared: bool,
        #[bits(1)]
        pub is_suspended: bool,
        #[bits(1)]
        pub is_noirq_suspended: bool,
        #[bits(1)]
        pub is_late_suspended: bool,
        #[bits(1)]
        pub no_pm: bool,
        #[bits(1)]
        pub early_init: bool,
        #[bits(1)]
        pub direct_complete: bool,
        #[bits(6, access = na)]
        pub __slate_pad_10: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits480U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits483U1 {
        #[bits(1)]
        pub wakeup_path: bool,
        #[bits(1)]
        pub syscore: bool,
        #[bits(1)]
        pub no_pm_callbacks: bool,
        #[bits(1)]
        pub smart_suspend: bool,
        #[bits(1)]
        pub must_resume: bool,
        #[bits(1)]
        pub may_skip_resume: bool,
        #[bits(1)]
        pub out_band_wakeup: bool,
        #[bits(1)]
        pub strict_midlayer: bool,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits483U2 {
        #[bits(3)]
        pub disable_depth: u32,
        #[bits(1)]
        pub idle_notification: bool,
        #[bits(1)]
        pub request_pending: bool,
        #[bits(1)]
        pub deferred_resume: bool,
        #[bits(1)]
        pub needs_force_resume: bool,
        #[bits(1)]
        pub runtime_auto: bool,
        #[bits(1)]
        pub ignore_children: bool,
        #[bits(1)]
        pub no_callbacks: bool,
        #[bits(1)]
        pub irq_safe: bool,
        #[bits(1)]
        pub use_autosuspend: bool,
        #[bits(1)]
        pub timer_autosuspends: bool,
        #[bits(1)]
        pub memalloc_noio: bool,
        #[bits(2, access = na)]
        pub __slate_pad_12: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits483U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits128U0 {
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
    __slate_bits_0: __slate_bits::__SlateBits272U0,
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
    if !(__native_word!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_388() };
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
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<*mut mnt_idmap>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_409() };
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
            unsafe { __compiletime_assert_415() };
            unsafe { core::hint::unreachable_unchecked() };
        }
    } else {
        unsafe {
            core::arch::asm!(
                "416: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 416b - ., 3; .popsection\n# {0}",
                const 416i32,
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
// All kzalloc aliases for kmalloc_(obj|objs|flex).
fn _kzalloc_noprof(size: u64, flags: u32, token: __SlateRecord_slab_h_532) -> *mut () {
    _kmalloc_noprof(size, flags | __GFP_ZERO!(), token)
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

// module_exit() - driver exit entry point
// @x: function to be run when driver is removed
//
// module_exit() will wrap the driver clean-up code
// with cleanup_module() when used with rmmod when
// the driver is a module.  If the driver is statically
// compiled into the kernel, module_exit() has no effect.
// There can only be one per module.
// The following license idents are currently accepted as indicating free
// software modules
//
// 	"GPL"				[GNU Public License v2]
// 	"GPL v2"			[GNU Public License v2]
// 	"GPL and additional rights"	[GNU Public License v2 rights and more]
// 	"Dual BSD/GPL"			[GNU Public License v2
// 					 or BSD license choice]
// 	"Dual MIT/GPL"			[GNU Public License v2
// 					 or MIT license choice]
// 	"Dual MPL/GPL"			[GNU Public License v2
// 					 or Mozilla license choice]
//
// The following other idents are available
//
// 	"Proprietary"			[Non free products]
//
// Both "GPL v2" and "GPL" (the latter also in dual licensed strings) are
// merely stating that the module is licensed under the GPL v2, but are not
// telling whether "GPL v2 only" or "GPL v2 or later". The reason why there
// are two variants is a historic and failed attempt to convey more
// information in the MODULE_LICENSE string. For module loading the
// "only/or later" distinction is completely irrelevant and does neither
// replace the proper license identifiers in the corresponding source file
// nor amends them in any way. The sole purpose is to make the
// 'Proprietary' flagging work and to refuse to bind symbols which are
// exported with EXPORT_SYMBOL_GPL when a non free module is loaded.
//
// In the same way "BSD" is not a clear license information. It merely
// states, that the module is licensed under one of the compatible BSD
// license variants. The detailed and correct license information is again
// to be found in the corresponding source files.
//
// There are dual licensed components, but when running with Linux it is the
// GPL that is relevant so this is a non issue. Similarly LGPL linked with GPL
// is a GPL combined work.
//
// This exists for several reasons
// 1.	So modinfo can show license info for users wanting to vet their setup
// 	is free
// 2.	So the community can ignore bug reports including proprietary modules
// 3.	So vendors can do likewise based on their own policies
// Author(s), use "Name <email>" or just "Name", for multiple
// authors use multiple MODULE_AUTHOR() statements/lines.
// What your module does.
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
struct acpi_device_id {
    id: [u8; 16],
    driver_data: u64,
    cls: u32,
    cls_msk: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct of_device_id {
    name: [u8; 32],
    r#type: [u8; 32],
    compatible: [u8; 128],
    data: *const (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_driver {
    name: *const u8,
    bus: *const bus_type,
    owner: *mut module,
    mod_name: *const u8,
    suppress_bind_attrs: bool,
    probe_type: u32,
    of_match_table: *const of_device_id,
    acpi_match_table: *const acpi_device_id,
    probe: Option<unsafe extern "C" fn(*mut device) -> i32>,
    sync_state: Option<unsafe extern "C" fn(*mut device)>,
    remove: Option<unsafe extern "C" fn(*mut device) -> i32>,
    shutdown: Option<unsafe extern "C" fn(*mut device)>,
    suspend: Option<unsafe extern "C" fn(*mut device, pm_message) -> i32>,
    resume: Option<unsafe extern "C" fn(*mut device) -> i32>,
    groups: *const *const attribute_group,
    dev_groups: *const *const attribute_group,
    pm: *const dev_pm_ops,
    coredump: Option<unsafe extern "C" fn(*mut device)>,
    p: *mut driver_private,
    p_cb: __SlateRecord_driver_h_126,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_archdata {}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_type {
    name: *const u8,
    groups: *mut *const attribute_group,
    uevent: Option<unsafe extern "C" fn(*const device, *mut kobj_uevent_env) -> i32>,
    devnode: Option<unsafe extern "C" fn(*const device, *mut u16, *mut __SlateRecord_uidgid_types_h_7, *mut __SlateRecord_uidgid_types_h_11) -> *mut u8>,
    release: Option<unsafe extern "C" fn(*mut device)>,
    pm: *const dev_pm_ops,
}

impl device_type {
    const ZERO: Self = Self {
        name: core::ptr::null(),
        groups: core::ptr::null_mut(),
        uevent: None,
        devnode: None,
        release: None,
        pm: core::ptr::null(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_attribute {
    attr: attribute,
    __slate_anon_1: __SlateRecord_device_h_108,
    __slate_anon_2: __SlateRecord_device_h_114,
}

// DEVICE_ATTR - Define a device attribute.
// @_name: Attribute name.
// @_mode: File mode.
// @_show: Show handler. Optional, but mandatory if attribute is readable.
// @_store: Store handler. Optional, but mandatory if attribute is writable.
//
// Convenience macro for defining a struct device_attribute.
//
// For example, ``DEVICE_ATTR(foo, 0644, foo_show, foo_store);`` expands to:
//
// .. code-block:: c
//
// 	struct device_attribute dev_attr_foo = {
// 		.attr	= { .name = "foo", .mode = 0644 },
// 		.show	= foo_show,
// 		.store	= foo_store,
// 	};
// DEVICE_ATTR_RW - Define a read-write device attribute.
// @_name: Attribute name.
//
// Like DEVICE_ATTR(), but @_mode is 0644, @_show is <_name>_show,
// and @_store is <_name>_store.
#[repr(C)]
#[derive(Clone, Copy)]
struct device_dma_parameters {
    max_segment_size: u32,
    min_align_mask: u32,
    segment_boundary_mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_links_info {
    suppliers: list_head,
    consumers: list_head,
    defer_sync: list_head,
    status: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_msi_info {
    domain: *mut irq_domain,
    data: *mut msi_device_data,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_physical_location {
    panel: u32,
    vertical_position: u32,
    horizontal_position: u32,
    dock: bool,
    lid: bool,
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_input_event: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_inject_event: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_alloc_absinfo: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_set_abs_params: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_copy_abs: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_grab_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_release_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_open_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_flush_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_close_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_scancode_to_scalar: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_default_setkeycode: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_get_keycode: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_set_keycode: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_match_device_id: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_reset_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_class: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {16} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_allocate_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_devm_input_allocate_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {18} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_free_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {19} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_set_timestamp: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {20} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_get_timestamp: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {21} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_set_capability: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {22} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_enable_softrepeat: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {23} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_device_enabled: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {24} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_register_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {25} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_unregister_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {26} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_register_handler: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {27} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_unregister_handler: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {28} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_handler_for_each_handle: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {29} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_register_handle: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {30} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_unregister_handle: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {31} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_get_new_minor: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {32} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_input_free_minor: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {33} ; .previous\n.section\t\".initcall4.init\", \"a\"\t\t\n__initcall__kmod_input_core__646_2822_input_init4:\t\t\t\n.long\t{34} - .\t\n.previous\t\t\t\t\t\n",
    sym input_event,
    sym input_inject_event,
    sym input_alloc_absinfo,
    sym input_set_abs_params,
    sym input_copy_abs,
    sym input_grab_device,
    sym input_release_device,
    sym input_open_device,
    sym input_flush_device,
    sym input_close_device,
    sym input_scancode_to_scalar,
    sym input_default_setkeycode,
    sym input_get_keycode,
    sym input_set_keycode,
    sym input_match_device_id,
    sym input_reset_device,
    sym input_class,
    sym input_allocate_device,
    sym devm_input_allocate_device,
    sym input_free_device,
    sym input_set_timestamp,
    sym input_get_timestamp,
    sym input_set_capability,
    sym input_enable_softrepeat,
    sym input_device_enabled,
    sym input_register_device,
    sym input_unregister_device,
    sym input_register_handler,
    sym input_unregister_handler,
    sym input_handler_for_each_handle,
    sym input_register_handle,
    sym input_unregister_handle,
    sym input_get_new_minor,
    sym input_free_minor,
    sym input_init,
    options(att_syntax),
);

#[repr(C)]
#[derive(Clone, Copy)]
struct device {
    kobj: kobject,
    parent: *mut device,
    p: *mut device_private,
    init_name: *const u8,
    r#type: *const device_type,
    bus: *const bus_type,
    driver: *mut device_driver,
    platform_data: *mut (),
    driver_data: *mut (),
    driver_override: __SlateRecord_device_h_719,
    mutex: mutex,
    links: dev_links_info,
    power: dev_pm_info,
    pm_domain: *mut dev_pm_domain,
    msi: dev_msi_info,
    dma_mask: *mut u64,
    coherent_dma_mask: u64,
    bus_dma_limit: u64,
    dma_range_map: *const bus_dma_region,
    dma_parms: *mut device_dma_parameters,
    dma_pools: list_head,
    dma_io_tlb_mem: *mut io_tlb_mem,
    archdata: dev_archdata,
    of_node: *mut device_node,
    fwnode: *mut fwnode_handle,
    numa_node: i32,
    devt: u32,
    id: u32,
    devres_lock: spinlock,
    devres_head: list_head,
    class: *const class,
    groups: *mut *const attribute_group,
    release: Option<unsafe extern "C" fn(*mut device)>,
    iommu_group: *mut iommu_group,
    iommu: *mut dev_iommu,
    physical_location: *mut device_physical_location,
    removable: u32,
    flags: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wakeup_source {
    name: *const u8,
    id: i32,
    entry: list_head,
    lock: spinlock,
    wakeirq: *mut wake_irq,
    timer: timer_list,
    timer_expires: u64,
    total_time: i64,
    max_time: i64,
    last_time: i64,
    start_prevent_time: i64,
    prevent_sleep_time: i64,
    event_count: u64,
    active_count: u64,
    relax_count: u64,
    expire_count: u64,
    wakeup_count: u64,
    dev: *mut device,
    __slate_bits_0: __slate_bits::__SlateBits480U0,
}

fn dev_name(dev: *const device) -> *const u8 {
    // Use the init name until the kobject becomes available
    if !::slate_support::opaque_is_null(unsafe { (*dev).init_name }) {
        return unsafe { (*dev).init_name };
    }
    kobject_name(unsafe { core::ptr::addr_of!((*dev).kobj) })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct input_device_id {
    flags: u64,
    bustype: u16,
    vendor: u16,
    product: u16,
    version: u16,
    evbit: [u64; 1],
    keybit: [u64; 12],
    relbit: [u64; 1],
    absbit: [u64; 1],
    mscbit: [u64; 1],
    ledbit: [u64; 1],
    sndbit: [u64; 1],
    ffbit: [u64; 2],
    swbit: [u64; 1],
    propbit: [u64; 1],
    driver_info: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct input_value {
    r#type: u16,
    code: u16,
    value: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct input_dev {
    name: *const u8,
    phys: *const u8,
    uniq: *const u8,
    id: input_id,
    propbit: [u64; 1],
    evbit: [u64; 1],
    keybit: [u64; 12],
    relbit: [u64; 1],
    absbit: [u64; 1],
    mscbit: [u64; 1],
    ledbit: [u64; 1],
    sndbit: [u64; 1],
    ffbit: [u64; 2],
    swbit: [u64; 1],
    hint_events_per_packet: u32,
    keycodemax: u32,
    keycodesize: u32,
    keycode: *mut (),
    setkeycode: Option<unsafe extern "C" fn(*mut input_dev, *const input_keymap_entry, *mut u32) -> i32>,
    getkeycode: Option<unsafe extern "C" fn(*mut input_dev, *mut input_keymap_entry) -> i32>,
    ff: *mut ff_device,
    poller: *mut input_dev_poller,
    repeat_key: u32,
    timer: timer_list,
    rep: [i32; 2],
    mt: *mut input_mt,
    absinfo: *mut input_absinfo,
    key: [u64; 12],
    led: [u64; 1],
    snd: [u64; 1],
    sw: [u64; 1],
    open: Option<unsafe extern "C" fn(*mut input_dev) -> i32>,
    close: Option<unsafe extern "C" fn(*mut input_dev)>,
    flush: Option<unsafe extern "C" fn(*mut input_dev, *mut file) -> i32>,
    event: Option<unsafe extern "C" fn(*mut input_dev, u32, u32, i32) -> i32>,
    grab: *mut input_handle,
    event_lock: spinlock,
    mutex: mutex,
    users: u32,
    going_away: bool,
    dev: device,
    h_list: list_head,
    node: list_head,
    num_vals: u32,
    max_vals: u32,
    vals: *mut input_value,
    devres_managed: bool,
    timestamp: [i64; 3],
    inhibited: bool,
    ready: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct input_handler {
    private: *mut (),
    event: Option<unsafe extern "C" fn(*mut input_handle, u32, u32, i32)>,
    events: Option<unsafe extern "C" fn(*mut input_handle, *mut input_value, u32) -> u32>,
    filter: Option<unsafe extern "C" fn(*mut input_handle, u32, u32, i32) -> bool>,
    r#match: Option<unsafe extern "C" fn(*mut input_handler, *mut input_dev) -> bool>,
    connect: Option<unsafe extern "C" fn(*mut input_handler, *mut input_dev, *const input_device_id) -> i32>,
    disconnect: Option<unsafe extern "C" fn(*mut input_handle)>,
    start: Option<unsafe extern "C" fn(*mut input_handle)>,
    passive_observer: bool,
    legacy_minors: bool,
    minor: i32,
    name: *const u8,
    id_table: *const input_device_id,
    h_list: list_head,
    node: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct input_handle {
    private: *mut (),
    open: i32,
    name: *const u8,
    dev: *mut input_dev,
    handler: *mut input_handler,
    handle_events: Option<unsafe extern "C" fn(*mut input_handle, *mut input_value, u32) -> u32>,
    d_node: list_head,
    h_node: list_head,
}

fn input_put_device(dev: *mut input_dev) {
    if !::slate_support::opaque_is_null(dev) {
        unsafe { put_device(core::ptr::addr_of_mut!((*dev).dev)) };
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_register_device")]
extern "C" fn input_register_device(dev: *mut input_dev) -> i32 {
    let mut devres: *mut input_devres = core::ptr::null_mut::<input_devres>();
    let mut handler: *mut input_handler = core::ptr::null_mut();
    let mut path: *const u8 = core::ptr::null();
    let mut error: i32 = 0;
    let __v0: i32 = if true
        && unsafe {
            __slate_intrinsic_1cfe0293d0a2af8d(((*dev).evbit.as_mut_ptr() as u64) != 0)
        } && (unsafe { (*dev).evbit.as_mut_ptr() as u64 }) != 0
        && unsafe {
            __slate_intrinsic_f217c4720f04f6db(
                *((*dev).evbit.as_mut_ptr() as *const u64),
            )
        } {
        const_test_bit(0x03u64, unsafe { (*dev).evbit.as_mut_ptr() as *const u64 })
            as i32
    } else {
        _test_bit(0x03u64, unsafe { (*dev).evbit.as_mut_ptr() as *const u64 }) as i32
    };
    if __v0 != 0 && ::slate_support::opaque_is_null(unsafe { (*dev).absinfo }) {
        unsafe {
            dev_err__2!(
                core::ptr::addr_of_mut!((*dev).dev),
                c"Absolute device without dev->absinfo, refusing to register\n".as_ptr()
                    as *mut u8
            );
        }
        return EINVAL.wrapping_neg();
    }
    if unsafe { (*dev).devres_managed } {
        devres = devres_alloc__8!(
            Some(devm_input_device_unregister),
            core::mem::size_of::<input_devres>() as u64,
            GFP_KERNEL!()
        ) as *mut input_devres;
        if ::slate_support::opaque_is_null(devres) {
            return ENOMEM.wrapping_neg();
        }
        unsafe {
            (*devres).input = dev;
        }
    }
    // Every input device generates EV_SYN/SYN_REPORT events.
    unsafe {
        __set_bit!(0x00i32, (*dev).evbit.as_mut_ptr());
    }
    // KEY_RESERVED is not supposed to be transmitted to userspace.
    unsafe {
        __clear_bit!(0i32, (*dev).keybit.as_mut_ptr());
    }
    // Make sure that bitmasks not mentioned in dev->evbit are clean.
    input_cleanse_bitmasks(dev);
    error = input_device_tune_vals(dev);
    if error == 0 {
        // If delay and period are pre-set by the driver, then autorepeating
        // is handled by the driver itself and we don't do it in input.c.
        if (unsafe { *(*dev).rep.as_mut_ptr().wrapping_offset(REP_DELAY as isize) }) == 0
            && (unsafe { *(*dev).rep.as_mut_ptr().wrapping_offset(REP_PERIOD as isize) })
                == 0 {
            input_enable_softrepeat(dev, 250i32, 33i32);
        }
        if (unsafe { (*dev).getkeycode }) == None {
            unsafe {
                (*dev).getkeycode = Some(input_default_getkeycode);
            }
        }
        if (unsafe { (*dev).setkeycode }) == None {
            unsafe {
                (*dev).setkeycode = Some(input_default_setkeycode);
            }
        }
        if !::slate_support::opaque_is_null(unsafe { (*dev).poller }) {
            unsafe { input_dev_poller_finalize((*dev).poller) };
        }
        error = unsafe { device_add(core::ptr::addr_of_mut!((*dev).dev)) };
        if error == 0 {
            path = unsafe {
                kobject_get_path(
                    core::ptr::addr_of_mut!((*dev).dev.kobj) as *const kobject,
                    GFP_KERNEL!(),
                ) as *const u8
            };
            printk__3!(
                c"\x016input: %s as %s\n".as_ptr() as *mut u8,
                if !::slate_support::opaque_is_null(unsafe { (*dev).name }) {
                    unsafe { (*dev).name }
                } else {
                    c"Unspecified device".as_ptr() as *const u8
                },
                if !::slate_support::opaque_is_null(path) {
                    path
                } else {
                    c"N/A".as_ptr() as *const u8
                }
            );
            unsafe { kfree(path as *const ()) };
            error = EINTR.wrapping_neg();
            '__slate_break_2: {
                {
                    let mut scope: __SlateRecord_mutex_h_253 = class_mutex_intr_constructor(
                        core::ptr::addr_of_mut!(input_mutex),
                    );
                    let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(scope) as *mut _;
                    let __slate_cleanup_3 = ::slate_support::Guard(
                        &mut || class_mutex_intr_destructor(
                            __slate_cleanup_ptr_3 as *mut _,
                        ),
                    );
                    let mut __UNIQUE_ID_unlock_618: *mut __SlateRecord_mutex_h_253 = ((core::ptr::addr_of_mut!(input_mutex)
                        as u64) as *mut ()) as *mut __SlateRecord_mutex_h_253;
                    let __slate_cleanup_ptr_4 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_618)
                        as *mut _;
                    let __slate_cleanup_4 = ::slate_support::Guard(
                        &mut || __class_mutex_intr_cleanup_ctx(
                            __slate_cleanup_ptr_4 as *mut _,
                        ),
                    );
                    loop {
                        if ::slate_support::opaque_is_null(
                            class_mutex_intr_lock_ptr(&scope),
                        ) {
                            if !__is_cond_ptr__4!() {
                                unsafe { __compiletime_assert_619() };
                                unsafe { core::hint::unreachable_unchecked() };
                            }
                            break '__slate_break_2;
                            break;
                        } else {
                            list_add_tail(
                                unsafe { core::ptr::addr_of_mut!((*dev).node) },
                                core::ptr::addr_of_mut!(input_dev_list),
                            );
                            handler = list_first_entry__55!(
                                core::ptr::addr_of_mut!(input_handler_list)
                            );
                            while list_entry_is_head!(
                                handler,
                                core::ptr::addr_of_mut!(input_handler_list),
                                node
                            ) == 0 {
                                input_attach_handler(dev, handler);
                                handler = list_next_entry__49!(handler, node);
                            }
                            input_wakeup_procfs_readers();
                        }
                        break;
                    }
                }
                if unsafe { (*dev).devres_managed } {
                    unsafe {
                        dev_dbg!(
                            (*dev).dev.parent,
                            c"%s: registering %s with devres.\n".as_ptr() as *mut u8,
                            c"input_register_device".as_ptr() as *mut u8,
                            dev_name(
                                core::ptr::addr_of_mut!((*dev).dev) as *const device,
                            )
                        );
                    }
                    unsafe { devres_add((*dev).dev.parent, devres as *mut ()) };
                }
                return 0;
            }
            unsafe { device_del(core::ptr::addr_of_mut!((*dev).dev)) };
        }
    }
    unsafe { devres_free(devres as *mut ()) };
    error
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_register_handler")]
extern "C" fn input_register_handler(handler: *mut input_handler) -> i32 {
    let mut dev: *mut input_dev = core::ptr::null_mut();
    let mut error: i32 = 0;
    error = input_handler_check_methods(handler as *const input_handler);
    if error != 0 {
        return error;
    }
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_intr_constructor(
            core::ptr::addr_of_mut!(input_mutex),
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_intr_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_625: *mut __SlateRecord_mutex_h_253 = ((core::ptr::addr_of_mut!(input_mutex)
            as u64) as *mut ()) as *mut __SlateRecord_mutex_h_253;
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_625)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_intr_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        loop {
            if ::slate_support::opaque_is_null(class_mutex_intr_lock_ptr(&scope)) {
                if !__is_cond_ptr__4!() {
                    unsafe { __compiletime_assert_626() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                return EINTR.wrapping_neg();
                break;
            } else {
                INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*handler).h_list) });
                list_add_tail(
                    unsafe { core::ptr::addr_of_mut!((*handler).node) },
                    core::ptr::addr_of_mut!(input_handler_list),
                );
                dev = list_first_entry__56!(core::ptr::addr_of_mut!(input_dev_list));
                while list_entry_is_head!(
                    dev,
                    core::ptr::addr_of_mut!(input_dev_list),
                    node
                ) == 0 {
                    input_attach_handler(dev, handler);
                    dev = list_next_entry__59!(dev, node);
                }
                input_wakeup_procfs_readers();
            }
            break;
        }
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_handler_for_each_handle")]
extern "C" fn input_handler_for_each_handle(
    handler: *mut input_handler,
    data: *mut (),
    r#fn: Option<unsafe extern "C" fn(*mut input_handle, *mut ()) -> i32>,
) -> i32 {
    let mut handle: *mut input_handle = core::ptr::null_mut();
    let mut retval: i32 = 0;
    let mut __UNIQUE_ID_guard_633: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_633) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __v1: *mut input_handle;
    let mut __v2: *mut list_head;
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
        unsafe { __compiletime_assert_634() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v2 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*handler).h_list)).next)
                as *const *mut list_head,
        )
    };
    __v1 = unsafe {
        (((__v2 as *mut ()) as *const u8).wrapping_offset(-(offsetof__20!() as isize))
            as *mut ()) as *mut input_handle
    };
    handle = __v1;
    while unsafe {
        core::ptr::addr_of_mut!((*handle).h_node)
            != core::ptr::addr_of_mut!((*handler).h_list)
    } {
        retval = unsafe { r#fn.unwrap()(handle, data) };
        if retval != 0 {
            return retval;
        }
        let mut __v4: *mut input_handle;
        let mut __v5: *mut list_head;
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
            unsafe { __compiletime_assert_635() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v5 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*handle).h_node.next) as *const *mut list_head,
            )
        };
        __v4 = unsafe {
            (((__v5 as *mut ()) as *const u8)
                .wrapping_offset(-(offsetof__20!() as isize)) as *mut ())
                as *mut input_handle
        };
        handle = __v4;
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_register_handle")]
extern "C" fn input_register_handle(handle: *mut input_handle) -> i32 {
    let handler: *mut input_handler = unsafe { (*handle).handler };
    let dev: *mut input_dev = unsafe { (*handle).dev };
    input_handle_setup_event_handler(handle);
    // We take dev->mutex here to prevent race with
    // input_release_device().
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_intr_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_intr_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_638: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).mutex) as u64) as *mut ())
                as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_638)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_intr_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        loop {
            if ::slate_support::opaque_is_null(class_mutex_intr_lock_ptr(&scope)) {
                if !__is_cond_ptr__4!() {
                    unsafe { __compiletime_assert_639() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                return EINTR.wrapping_neg();
                break;
            } else {
                // Filters go to the head of the list, normal handlers
                // to the tail.
                if (unsafe { (*handler).filter }) != None {
                    unsafe {
                        list_add_rcu(
                            core::ptr::addr_of_mut!((*handle).d_node),
                            core::ptr::addr_of_mut!((*dev).h_list),
                        )
                    };
                } else {
                    unsafe {
                        list_add_tail_rcu(
                            core::ptr::addr_of_mut!((*handle).d_node),
                            core::ptr::addr_of_mut!((*dev).h_list),
                        )
                    };
                }
            }
            break;
        }
    }
    // Since we are supposed to be called from ->connect()
    // which is mutually exclusive with ->disconnect()
    // we can't be racing with input_unregister_handle()
    // and so separate lock is not needed here.
    unsafe {
        list_add_tail_rcu(
            core::ptr::addr_of_mut!((*handle).h_node),
            core::ptr::addr_of_mut!((*handler).h_list),
        )
    };
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_grab_device")]
extern "C" fn input_grab_device(handle: *mut input_handle) -> i32 {
    let dev: *mut input_dev = unsafe { (*handle).dev };
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_intr_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_intr_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_485: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).mutex) as u64) as *mut ())
                as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_485)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_intr_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        loop {
            if ::slate_support::opaque_is_null(class_mutex_intr_lock_ptr(&scope)) {
                if !__is_cond_ptr__4!() {
                    unsafe { __compiletime_assert_486() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                return EINTR.wrapping_neg();
                break;
            } else {
                if !::slate_support::opaque_is_null(unsafe { (*dev).grab }) {
                    return EBUSY.wrapping_neg();
                }
                let _r_a_p__v: u64 = handle as u64;
                if false && _r_a_p__v == 0 {
                    if !(__native_word__11!()
                        || ((const { core::mem::size_of::<*mut input_handle>() }) as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_487() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        __WRITE_ONCE__11!((*dev).grab, _r_a_p__v as *mut input_handle);
                    }
                } else {
                    kcsan_release!();
                    if !__native_word__11!() {
                        unsafe { __compiletime_assert_488() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        core::arch::asm!("", options(nostack, att_syntax));
                    }
                    if !(__native_word__11!()
                        || ((const { core::mem::size_of::<*mut input_handle>() }) as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_489() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    unsafe {
                        __WRITE_ONCE__11!(
                            *core::ptr::addr_of_mut!((*dev).grab),
                            RCU_INITIALIZER!(_r_a_p__v as *mut input_handle)
                        );
                    }
                }
            }
            break;
        }
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_open_device")]
extern "C" fn input_open_device(handle: *mut input_handle) -> i32 {
    let dev: *mut input_dev = unsafe { (*handle).dev };
    let mut error: i32 = 0;
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_intr_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_intr_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_500: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).mutex) as u64) as *mut ())
                as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_500)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_intr_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        loop {
            if ::slate_support::opaque_is_null(class_mutex_intr_lock_ptr(&scope)) {
                if !__is_cond_ptr__4!() {
                    unsafe { __compiletime_assert_501() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                return EINTR.wrapping_neg();
                break;
            } else {
                if unsafe { (*dev).going_away } {
                    return ENODEV.wrapping_neg();
                }
                unsafe {
                    (*handle).open = (*handle).open.wrapping_add(1);
                }
                if !unsafe { (*(*handle).handler).passive_observer } {
                    error = input_start_device(dev);
                    if error != 0 {
                        unsafe {
                            (*handle).open = (*handle).open.wrapping_sub(1);
                        }
                        // Make sure we are not delivering any more
                        // events through this handle.
                        unsafe { synchronize_rcu() };
                        return error;
                    }
                }
                if (unsafe { (*handle).open }) == 1
                    && (unsafe { (*(*handle).handler).start }) != None {
                    unsafe { (*(*handle).handler).start.unwrap()(handle) };
                }
            }
            break;
        }
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_flush_device")]
extern "C" fn input_flush_device(handle: *mut input_handle, file: *mut file) -> i32 {
    let dev: *mut input_dev = unsafe { (*handle).dev };
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_intr_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_intr_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_504: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).mutex) as u64) as *mut ())
                as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_504)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_intr_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        loop {
            if ::slate_support::opaque_is_null(class_mutex_intr_lock_ptr(&scope)) {
                if !__is_cond_ptr__4!() {
                    unsafe { __compiletime_assert_505() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                return EINTR.wrapping_neg();
                break;
            } else {
                if (unsafe { (*dev).flush }) != None {
                    return unsafe { (*dev).flush.unwrap()(dev, file) };
                }
            }
            break;
        }
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_inject_event")]
extern "C" fn input_inject_event(
    handle: *mut input_handle,
    r#type: u32,
    code: u32,
    value: i32,
) {
    let dev: *mut input_dev = unsafe { (*handle).dev };
    let mut grab: *mut input_handle = core::ptr::null_mut();
    if is_event_supported(r#type, unsafe { (*dev).evbit.as_mut_ptr() }, EV_MAX as u32)
        != 0 {
        let mut __UNIQUE_ID_guard_473: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_473)
            as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_474: *mut __SlateRecord_spinlock_h_642 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
                as *mut __SlateRecord_spinlock_h_642
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_474)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        let mut __UNIQUE_ID_guard_475: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
        let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_475)
            as *mut _;
        let __slate_cleanup_2 = ::slate_support::Guard(
            &mut || class_rcu_destructor(__slate_cleanup_ptr_2 as *mut _),
        );
        let mut __v3: *mut input_handle;
        let mut __v4: *mut input_handle;
        if !(__native_word__11!()
            || ((const { core::mem::size_of::<*mut input_handle>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_477() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v4 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*dev).grab) as *const *mut input_handle,
            )
        };
        let __UNIQUE_ID_rcu_476: *mut input_handle = __v4;
        RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
        __v3 = __UNIQUE_ID_rcu_476;
        grab = __v3;
        if ::slate_support::opaque_is_null(grab) || grab == handle {
            input_handle_event(dev, r#type, code, value);
        }
    }
}

#[unsafe(no_mangle)]
static input_class: __SlateConst<class> = __SlateConst(
    class {
        name: c"input".as_ptr() as *const u8,
        devnode: Some(input_devnode),
        ..class::ZERO
    },
);

#[repr(C)]
#[derive(Clone, Copy)]
struct ff_device {
    upload: Option<unsafe extern "C" fn(*mut input_dev, *mut ff_effect, *mut ff_effect) -> i32>,
    erase: Option<unsafe extern "C" fn(*mut input_dev, i32) -> i32>,
    playback: Option<unsafe extern "C" fn(*mut input_dev, i32, i32) -> i32>,
    set_gain: Option<unsafe extern "C" fn(*mut input_dev, u16)>,
    set_autocenter: Option<unsafe extern "C" fn(*mut input_dev, u16)>,
    destroy: Option<unsafe extern "C" fn(*mut ff_device)>,
    stop: Option<unsafe extern "C" fn(*mut ff_device)>,
    private: *mut (),
    ffbit: [u64; 2],
    mutex: mutex,
    max_effects: i32,
    effects: *mut ff_effect,
    effect_owners: [*mut file; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct input_mt_slot {
    abs: [i32; 14],
    frame: u32,
    key: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct input_mt {
    trkid: i32,
    num_slots: i32,
    slot: i32,
    flags: u32,
    frame: u32,
    red: *mut i32,
    slots: [input_mt_slot; 0],
}

fn input_mt_slot(dev: *mut input_dev, slot: i32) {
    input_event(dev, EV_ABS as u32, ABS_MT_SLOT as u32, slot);
}

fn input_is_mt_value(axis: i32) -> bool {
    axis >= ABS_MT_FIRST && axis <= ABS_MT_LAST
}

fn input_is_mt_axis(axis: i32) -> bool {
    axis == ABS_MT_SLOT || input_is_mt_value(axis)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct proc_ops {
    proc_flags: u32,
    proc_open: Option<unsafe extern "C" fn(*mut inode, *mut file) -> i32>,
    proc_read: Option<unsafe extern "C" fn(*mut file, *mut u8, u64, *mut i64) -> i64>,
    proc_read_iter: Option<unsafe extern "C" fn(*mut kiocb, *mut iov_iter) -> i64>,
    proc_write: Option<unsafe extern "C" fn(*mut file, *const u8, u64, *mut i64) -> i64>,
    proc_lseek: Option<unsafe extern "C" fn(*mut file, i64, i32) -> i64>,
    proc_release: Option<unsafe extern "C" fn(*mut inode, *mut file) -> i32>,
    proc_poll: Option<unsafe extern "C" fn(*mut file, *mut poll_table_struct) -> u32>,
    proc_ioctl: Option<unsafe extern "C" fn(*mut file, u32, u64) -> i64>,
    proc_compat_ioctl: Option<unsafe extern "C" fn(*mut file, u32, u64) -> i64>,
    proc_mmap: Option<unsafe extern "C" fn(*mut file, *mut vm_area_struct) -> i32>,
    proc_get_unmapped_area: Option<unsafe extern "C" fn(*mut file, u64, u64, u64, u64) -> u64>,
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
fn seq_puts(m: *mut seq_file, s: *const u8) {
    if !unsafe { __slate_intrinsic_70b71f185ebb8c4a(*s) } {
        unsafe { __seq_puts(m, s) };
    } else {
        if (unsafe { *s.wrapping_offset(0 as isize) }) != 0
            && (unsafe { *s.wrapping_offset(1 as isize) }) == 0 {
            unsafe { seq_putc(m, *s.wrapping_offset(0 as isize)) };
        } else {
            unsafe { seq_write(m, s as *const (), __builtin_strlen(s)) };
        }
    }
}

// The rest seem to be more-or-less nonstandard. Check them!
#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {
    fd: i32,
    events: i16,
    revents: i16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct poll_table_struct {
    _qproc: Option<unsafe extern "C" fn(*mut file, *mut wait_queue_head, *mut poll_table_struct)>,
    _key: u32,
}

fn poll_wait(
    filp: *mut file,
    wait_address: *mut wait_queue_head,
    p: *mut poll_table_struct,
) {
    if !::slate_support::opaque_is_null(p) && (unsafe { (*p)._qproc }) != None {
        unsafe { (*p)._qproc.unwrap()(filp, wait_address, p) };
        // This memory barrier is paired in the wq_has_sleeper().
        // See the comment above prepare_to_wait(), we need to
        // ensure that subsequent tests in this thread can't be
        // reordered with __add_wait_queue() in _qproc() paths.
        kcsan_mb!();
        unsafe {
            core::arch::asm!("lock addl $0,-4(%rsp)", options(nostack, att_syntax));
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_461: [u8; 51] = *b"input_core.author=Vojtech Pavlik <vojtech@suse.cz>\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_462: [u8; 34] = *b"input_core.description=Input core\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_463: [u8; 41] = *b"input_core.file=drivers/input/input-core\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_464: [u8; 23] = *b"input_core.license=GPL\0";

static mut input_ida: ida = ida {
    xa: xarray {
        xa_lock: spinlock {
            __slate_anon_0: {
                let mut __t0: __SlateRecord_spinlock_types_h_18 = unsafe {
                    core::mem::zeroed()
                };
                __t0.rlock = raw_spinlock {
                    raw_lock: qspinlock {
                        __slate_anon_0: {
                            let mut __t1: __SlateRecord_qspinlock_types_h_15 = unsafe {
                                core::mem::zeroed()
                            };
                            __t1.val = __SlateRecord_types_h_188 {
                                counter: 0i32,
                            };
                            __t1
                        },
                    },
                };
                __t0
            },
        },
        xa_flags: XA_LOCK_IRQ
            | (4u32 | ((1u32 << (___GFP_LAST_BIT as i32) << 0u32) as u32)),
        xa_head: core::ptr::null_mut::<()>(),
    },
};

static mut input_dev_list: list_head = list_head {
    next: core::ptr::addr_of_mut!(input_dev_list),
    prev: core::ptr::addr_of_mut!(input_dev_list),
};

static mut input_handler_list: list_head = list_head {
    next: core::ptr::addr_of_mut!(input_handler_list),
    prev: core::ptr::addr_of_mut!(input_handler_list),
};

/// input_mutex protects access to both input_dev_list and input_handler_list.
/// This also causes input_[un]register_device and input_[un]register_handler
/// be mutually exclusive which simplifies locking in drivers implementing
/// input handlers.
static mut input_mutex: mutex = mutex {
    owner: __SlateRecord_types_h_195 {
        counter: 0i64,
    },
    wait_lock: raw_spinlock {
        raw_lock: qspinlock {
            __slate_anon_0: {
                let mut __t0: __SlateRecord_qspinlock_types_h_15 = unsafe {
                    core::mem::zeroed()
                };
                __t0.val = __SlateRecord_types_h_188 {
                    counter: 0i32,
                };
                __t0
            },
        },
    },
    first_waiter: core::ptr::null_mut::<mutex_waiter>(),
    ..mutex::ZERO
};

static input_value_sync: input_value = input_value {
    r#type: 0x00u16,
    code: 0u16,
    value: 1i32,
};

static input_max_code: __SlateAlign16<[u32; 32]> = __SlateAlign16(
    {
        let mut __t0: [u32; 32] = unsafe { core::mem::zeroed() };
        __t0[1] = 0x2ffu32;
        __t0[2] = 0x0fu32;
        __t0[3] = 0x3fu32;
        __t0[4] = 0x07u32;
        __t0[5] = 0x11u32;
        __t0[17] = 0x0fu32;
        __t0[18] = 0x07u32;
        __t0[21] = 0x7fu32;
        __t0
    },
);

fn is_event_supported(code: u32, bm: *mut u64, max: u32) -> i32 {
    (code <= max && test_bit__3!(code, bm) != 0) as i32
}

fn input_defuzz_abs_event(value: i32, old_val: i32, fuzz: i32) -> i32 {
    if fuzz != 0 {
        if value > old_val.wrapping_sub(fuzz / 2)
            && value < old_val.wrapping_add(fuzz / 2) {
            return old_val;
        }
        if value > old_val.wrapping_sub(fuzz) && value < old_val.wrapping_add(fuzz) {
            return old_val.wrapping_mul(3).wrapping_add(value) / 4;
        }
        if value > old_val.wrapping_sub(fuzz.wrapping_mul(2))
            && value < old_val.wrapping_add(fuzz.wrapping_mul(2)) {
            return old_val.wrapping_add(value) / 2;
        }
    }
    value
}

fn input_start_autorepeat(dev: *mut input_dev, code: i32) {
    let __v0: i32 = if true
        && unsafe {
            __slate_intrinsic_1cfe0293d0a2af8d(((*dev).evbit.as_mut_ptr() as u64) != 0)
        } && (unsafe { (*dev).evbit.as_mut_ptr() as u64 }) != 0
        && unsafe {
            __slate_intrinsic_f217c4720f04f6db(
                *((*dev).evbit.as_mut_ptr() as *const u64),
            )
        } {
        const_test_bit(0x14u64, unsafe { (*dev).evbit.as_mut_ptr() as *const u64 })
            as i32
    } else {
        _test_bit(0x14u64, unsafe { (*dev).evbit.as_mut_ptr() as *const u64 }) as i32
    };
    if __v0 != 0
        && (unsafe { *(*dev).rep.as_mut_ptr().wrapping_offset(REP_PERIOD as isize) })
            != 0
        && (unsafe { *(*dev).rep.as_mut_ptr().wrapping_offset(REP_DELAY as isize) }) != 0
        && (unsafe { (*dev).timer.function }) != None {
        unsafe {
            (*dev).repeat_key = code as u32;
        }
        unsafe {
            mod_timer(
                core::ptr::addr_of_mut!((*dev).timer),
                core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                    .wrapping_add(
                        msecs_to_jiffies(
                            *(*dev).rep.as_mut_ptr().wrapping_offset(REP_DELAY as isize)
                                as u32,
                        ),
                    ),
            )
        };
    }
}

fn input_stop_autorepeat(dev: *mut input_dev) {
    unsafe { timer_delete(core::ptr::addr_of_mut!((*dev).timer)) };
}

// Pass values first through all filters and then, if event has not been
// filtered out, through all open handles. This order is achieved by placing
// filters at the head of the list of handles attached to the device, and
// placing regular handles at the tail of the list.
//
// This function is called with dev->event_lock held and interrupts disabled.
fn input_pass_values(dev: *mut input_dev, vals: *mut input_value, mut count: u32) {
    let mut handle: *mut input_handle = core::ptr::null_mut();
    let mut v: *mut input_value = core::ptr::null_mut();
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*dev).event_lock));
    }
    {
        let mut scope: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_rcu_lock_ptr(&scope))
            || !__is_cond_ptr__6!() {
            if false {
                break;
            } else {
                let mut __v2: *mut input_handle;
                let mut __v3: *mut input_handle;
                if !(__native_word__11!()
                    || ((const { core::mem::size_of::<*mut input_handle>() }) as u64)
                        == ((const { core::mem::size_of::<i64>() }) as u64)) {
                    unsafe { __compiletime_assert_467() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v3 = unsafe {
                    core::ptr::read_volatile(
                        core::ptr::addr_of_mut!((*dev).grab) as *const *mut input_handle,
                    )
                };
                let __UNIQUE_ID_rcu_466: *mut input_handle = __v3;
                RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
                __v2 = __UNIQUE_ID_rcu_466;
                handle = __v2;
                if !::slate_support::opaque_is_null(handle) {
                    count = unsafe {
                        (*handle).handle_events.unwrap()(handle, vals, count)
                    };
                    break;
                }
                let mut __v6: *mut input_handle;
                let mut __v7: *mut list_head;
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
                    unsafe { __compiletime_assert_468() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v7 = unsafe {
                    core::ptr::read_volatile(
                        core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*dev).h_list)).next)
                            as *const *mut list_head,
                    )
                };
                __v6 = unsafe {
                    (((__v7 as *mut ()) as *const u8)
                        .wrapping_offset(-(offsetof__25!() as isize)) as *mut ())
                        as *mut input_handle
                };
                handle = __v6;
                while unsafe {
                    core::ptr::addr_of_mut!((*handle).d_node)
                        != core::ptr::addr_of_mut!((*dev).h_list)
                } {
                    if (unsafe { (*handle).open }) != 0 {
                        count = unsafe {
                            (*handle).handle_events.unwrap()(handle, vals, count)
                        };
                        if count == 0 {
                            break;
                        }
                    }
                    let mut __v9: *mut input_handle;
                    let mut __v10: *mut list_head;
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
                        unsafe { __compiletime_assert_469() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    __v10 = unsafe {
                        core::ptr::read_volatile(
                            core::ptr::addr_of_mut!((*handle).d_node.next)
                                as *const *mut list_head,
                        )
                    };
                    __v9 = unsafe {
                        (((__v10 as *mut ()) as *const u8)
                            .wrapping_offset(-(offsetof__25!() as isize)) as *mut ())
                            as *mut input_handle
                    };
                    handle = __v9;
                }
            }
            break;
        }
    }
    // trigger auto repeat for key events
    let __v11: i32 = if true
        && unsafe {
            __slate_intrinsic_1cfe0293d0a2af8d(((*dev).evbit.as_mut_ptr() as u64) != 0)
        } && (unsafe { (*dev).evbit.as_mut_ptr() as u64 }) != 0
        && unsafe {
            __slate_intrinsic_f217c4720f04f6db(
                *((*dev).evbit.as_mut_ptr() as *const u64),
            )
        } {
        const_test_bit(0x14u64, unsafe { (*dev).evbit.as_mut_ptr() as *const u64 })
            as i32
    } else {
        _test_bit(0x14u64, unsafe { (*dev).evbit.as_mut_ptr() as *const u64 }) as i32
    };
    if __v11 != 0 && (unsafe { test_bit!(0x01i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        v = vals;
        while v != vals.wrapping_offset(count as isize) {
            if (unsafe { (*v).r#type as i32 }) == EV_KEY
                && (unsafe { (*v).value }) != 2 {
                if (unsafe { (*v).value }) != 0 {
                    input_start_autorepeat(dev, unsafe { (*v).code as i32 });
                } else {
                    input_stop_autorepeat(dev);
                }
            }
            v = v.wrapping_offset(1 as isize);
        }
    }
}

fn input_handle_abs_event(dev: *mut input_dev, code: u32, pval: &mut i32) -> i32 {
    let mt: *mut input_mt = unsafe { (*dev).mt };
    let mut is_new_slot: bool = false;
    let mut is_mt_event: bool = false;
    let mut pold: *mut i32 = core::ptr::null_mut();
    if code == (ABS_MT_SLOT as u32) {
        // "Stage" the event; we'll flush it later, when we
        // get actual touch data.
        if !::slate_support::opaque_is_null(mt) && *pval >= 0
            && *pval < unsafe { (*mt).num_slots } {
            unsafe {
                (*mt).slot = *pval;
            }
        }
        return INPUT_IGNORE_EVENT;
    }
    is_mt_event = input_is_mt_value(code as i32);
    if !is_mt_event {
        pold = unsafe {
            core::ptr::addr_of_mut!((*(*dev).absinfo
                .wrapping_offset(code as isize)).value)
        };
    } else {
        if !::slate_support::opaque_is_null(mt) {
            pold = unsafe {
                (*(core::ptr::addr_of_mut!((*mt).slots) as *mut input_mt_slot)
                        .wrapping_offset((*mt).slot as isize)).abs
                    .as_mut_ptr()
                    .wrapping_offset(code.wrapping_sub(ABS_MT_FIRST as u32) as isize)
            };
            is_new_slot = unsafe {
                (*mt).slot
                    != (*(*dev).absinfo.wrapping_offset(ABS_MT_SLOT as isize)).value
            };
        } else {
            // Bypass filtering for multi-touch events when
            // not employing slots.
            pold = core::ptr::null_mut::<i32>();
        }
    }
    if !::slate_support::opaque_is_null(pold) {
        *pval = unsafe {
            input_defuzz_abs_event(
                *pval,
                *pold,
                (*(*dev).absinfo.wrapping_offset(code as isize)).fuzz,
            )
        };
        if (unsafe { *pold }) == *pval {
            return INPUT_IGNORE_EVENT;
        }
        unsafe {
            *pold = *pval;
        }
    }
    // Flush pending "slot" event
    if is_new_slot {
        unsafe {
            (*(*dev).absinfo.wrapping_offset(ABS_MT_SLOT as isize)).value = (*mt).slot;
        }
        return INPUT_PASS_TO_HANDLERS | INPUT_SLOT;
    }
    INPUT_PASS_TO_HANDLERS
}

fn input_get_disposition(
    dev: *mut input_dev,
    r#type: u32,
    code: u32,
    pval: &mut i32,
) -> i32 {
    let mut disposition: i32 = INPUT_IGNORE_EVENT;
    let mut value: i32 = *pval;
    // filter-out events from inhibited devices
    if unsafe { (*dev).inhibited } {
        return INPUT_IGNORE_EVENT;
    }
    match r#type {
        0x00 => {
            match code {
                1 => {
                    disposition = INPUT_PASS_TO_ALL;
                }
                0 => {
                    disposition = INPUT_PASS_TO_HANDLERS | INPUT_FLUSH;
                }
                2 => {
                    disposition = INPUT_PASS_TO_HANDLERS;
                }
                _ => {}
            }
        }
        0x01 => {
            if is_event_supported(
                code,
                unsafe { (*dev).keybit.as_mut_ptr() },
                KEY_MAX as u32,
            ) != 0 {
                // auto-repeat bypasses state updates
                if value == 2 {
                    disposition = INPUT_PASS_TO_HANDLERS;
                } else {
                    let __v2: i32 = if (unsafe {
                        __slate_intrinsic_1c5364fcd9da51fe(code)
                            && __slate_intrinsic_1cfe0293d0a2af8d(
                                ((*dev).key.as_mut_ptr() as u64) != 0,
                            )
                    }) && (unsafe { (*dev).key.as_mut_ptr() as u64 }) != 0
                        && unsafe {
                            __slate_intrinsic_f217c4720f04f6db(
                                *((*dev).key.as_mut_ptr() as *const u64),
                            )
                        } {
                        const_test_bit(
                            code as u64,
                            unsafe { (*dev).key.as_mut_ptr() as *const u64 },
                        ) as i32
                    } else {
                        _test_bit(
                            code as u64,
                            unsafe { (*dev).key.as_mut_ptr() as *const u64 },
                        ) as i32
                    };
                    if ((__v2 != 0) as i32) != ((value != 0) as i32) {
                        unsafe {
                            __change_bit!(code, (*dev).key.as_mut_ptr());
                        }
                        disposition = INPUT_PASS_TO_HANDLERS;
                    }
                }
            }
        }
        0x05 => {
            let __v3: bool = if is_event_supported(
                code,
                unsafe { (*dev).swbit.as_mut_ptr() },
                SW_MAX as u32,
            ) != 0 {
                let __v4: i32 = if (unsafe {
                    __slate_intrinsic_1c5364fcd9da51fe(code)
                        && __slate_intrinsic_1cfe0293d0a2af8d(
                            ((*dev).sw.as_mut_ptr() as u64) != 0,
                        )
                }) && (unsafe { (*dev).sw.as_mut_ptr() as u64 }) != 0
                    && unsafe {
                        __slate_intrinsic_f217c4720f04f6db(
                            *((*dev).sw.as_mut_ptr() as *const u64),
                        )
                    } {
                    const_test_bit(
                        code as u64,
                        unsafe { (*dev).sw.as_mut_ptr() as *const u64 },
                    ) as i32
                } else {
                    _test_bit(
                        code as u64,
                        unsafe { (*dev).sw.as_mut_ptr() as *const u64 },
                    ) as i32
                };
                ((__v4 != 0) as i32) != ((value != 0) as i32)
            } else {
                false
            };
            if __v3 {
                unsafe {
                    __change_bit!(code, (*dev).sw.as_mut_ptr());
                }
                disposition = INPUT_PASS_TO_HANDLERS;
            }
        }
        0x03 => {
            if is_event_supported(
                code,
                unsafe { (*dev).absbit.as_mut_ptr() },
                ABS_MAX as u32,
            ) != 0 {
                disposition = input_handle_abs_event(dev, code, &mut value);
            }
        }
        0x02 => {
            if is_event_supported(
                code,
                unsafe { (*dev).relbit.as_mut_ptr() },
                REL_MAX as u32,
            ) != 0 && value != 0 {
                disposition = INPUT_PASS_TO_HANDLERS;
            }
        }
        0x04 => {
            if is_event_supported(
                code,
                unsafe { (*dev).mscbit.as_mut_ptr() },
                MSC_MAX as u32,
            ) != 0 {
                disposition = INPUT_PASS_TO_ALL;
            }
        }
        0x11 => {
            let __v5: bool = if is_event_supported(
                code,
                unsafe { (*dev).ledbit.as_mut_ptr() },
                LED_MAX as u32,
            ) != 0 {
                let __v6: i32 = if (unsafe {
                    __slate_intrinsic_1c5364fcd9da51fe(code)
                        && __slate_intrinsic_1cfe0293d0a2af8d(
                            ((*dev).led.as_mut_ptr() as u64) != 0,
                        )
                }) && (unsafe { (*dev).led.as_mut_ptr() as u64 }) != 0
                    && unsafe {
                        __slate_intrinsic_f217c4720f04f6db(
                            *((*dev).led.as_mut_ptr() as *const u64),
                        )
                    } {
                    const_test_bit(
                        code as u64,
                        unsafe { (*dev).led.as_mut_ptr() as *const u64 },
                    ) as i32
                } else {
                    _test_bit(
                        code as u64,
                        unsafe { (*dev).led.as_mut_ptr() as *const u64 },
                    ) as i32
                };
                ((__v6 != 0) as i32) != ((value != 0) as i32)
            } else {
                false
            };
            if __v5 {
                unsafe {
                    __change_bit!(code, (*dev).led.as_mut_ptr());
                }
                disposition = INPUT_PASS_TO_ALL;
            }
        }
        0x12 => {
            if is_event_supported(
                code,
                unsafe { (*dev).sndbit.as_mut_ptr() },
                SND_MAX as u32,
            ) != 0 {
                let __v7: i32 = if (unsafe {
                    __slate_intrinsic_1c5364fcd9da51fe(code)
                        && __slate_intrinsic_1cfe0293d0a2af8d(
                            ((*dev).snd.as_mut_ptr() as u64) != 0,
                        )
                }) && (unsafe { (*dev).snd.as_mut_ptr() as u64 }) != 0
                    && unsafe {
                        __slate_intrinsic_f217c4720f04f6db(
                            *((*dev).snd.as_mut_ptr() as *const u64),
                        )
                    } {
                    const_test_bit(
                        code as u64,
                        unsafe { (*dev).snd.as_mut_ptr() as *const u64 },
                    ) as i32
                } else {
                    _test_bit(
                        code as u64,
                        unsafe { (*dev).snd.as_mut_ptr() as *const u64 },
                    ) as i32
                };
                if ((__v7 != 0) as i32) != ((value != 0) as i32) {
                    unsafe {
                        __change_bit!(code, (*dev).snd.as_mut_ptr());
                    }
                }
                disposition = INPUT_PASS_TO_ALL;
            }
        }
        0x14 => {
            if code <= (REP_MAX as u32) && value >= 0
                && (unsafe { *(*dev).rep.as_mut_ptr().wrapping_offset(code as isize) })
                    != value {
                unsafe {
                    *(*dev).rep.as_mut_ptr().wrapping_offset(code as isize) = value;
                }
                disposition = INPUT_PASS_TO_ALL;
            }
        }
        0x15 => {
            if value >= 0 {
                disposition = INPUT_PASS_TO_ALL;
            }
        }
        0x16 => {
            disposition = INPUT_PASS_TO_ALL;
        }
        _ => {}
    }
    *pval = value;
    disposition
}

fn input_event_dispose(
    dev: *mut input_dev,
    disposition: i32,
    r#type: u32,
    code: u32,
    value: i32,
) {
    if disposition & INPUT_PASS_TO_DEVICE != 0 && (unsafe { (*dev).event }) != None
        && unsafe { (*dev).ready } {
        unsafe { (*dev).event.unwrap()(dev, r#type, code, value) };
    }
    if disposition & INPUT_PASS_TO_HANDLERS != 0 {
        let mut v: *mut input_value = core::ptr::null_mut();
        if disposition & INPUT_SLOT != 0 {
            let __v0: *mut input_value = unsafe { (*dev).vals };
            let __v1: u32 = unsafe { (*dev).num_vals };
            unsafe {
                (*dev).num_vals = __v1.wrapping_add(1);
            }
            v = __v0.wrapping_offset(__v1 as isize);
            unsafe {
                (*v).r#type = EV_ABS as u16;
                (*v).code = ABS_MT_SLOT as u16;
                (*v).value = (*(*dev).mt).slot;
            }
        }
        let __v2: *mut input_value = unsafe { (*dev).vals };
        let __v3: u32 = unsafe { (*dev).num_vals };
        unsafe {
            (*dev).num_vals = __v3.wrapping_add(1);
        }
        v = __v2.wrapping_offset(__v3 as isize);
        unsafe {
            (*v).r#type = r#type as u16;
            (*v).code = code as u16;
            (*v).value = value;
        }
    }
    if disposition & INPUT_FLUSH != 0 {
        if (unsafe { (*dev).num_vals }) >= 2 {
            unsafe { input_pass_values(dev, (*dev).vals, (*dev).num_vals) };
        }
        unsafe {
            (*dev).num_vals = 0;
        }
        // Reset the timestamp on flush so we won't end up
        // with a stale one. Note we only need to reset the
        // monolithic one as we use its presence when deciding
        // whether to generate a synthetic timestamp.
        unsafe {
            *(*dev).timestamp
                .as_mut_ptr()
                .wrapping_offset((INPUT_CLK_MONO as i32) as isize) = ktime_set(
                0i64, 0u64,
            );
        }
    } else {
        if unsafe { (*dev).num_vals >= (*dev).max_vals.wrapping_sub(2) } {
            let __v4: input_value = unsafe { input_value_sync };
            let __v5: *mut input_value = unsafe { (*dev).vals };
            let __v6: u32 = unsafe { (*dev).num_vals };
            unsafe {
                (*dev).num_vals = __v6.wrapping_add(1);
                *__v5.wrapping_offset(__v6 as isize) = __v4;
            }
            unsafe { input_pass_values(dev, (*dev).vals, (*dev).num_vals) };
            unsafe {
                (*dev).num_vals = 0;
            }
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn input_handle_event(
    dev: *mut input_dev,
    r#type: u32,
    code: u32,
    mut value: i32,
) {
    let mut disposition: i32 = 0;
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*dev).event_lock));
    }
    disposition = input_get_disposition(dev, r#type, code, &mut value);
    if disposition != INPUT_IGNORE_EVENT {
        if r#type != (EV_SYN as u32) {
            unsafe { add_input_randomness(r#type, code, value as u32) };
        }
        input_event_dispose(dev, disposition, r#type, code, value);
    }
}

/// input_event() - report new input event
/// @dev: device that generated the event
/// @type: type of the event
/// @code: event code
/// @value: value of the event
///
/// This function should be used by drivers implementing various input
/// devices to report input events. See also input_inject_event().
///
/// NOTE: input_event() may be safely used right after input device was
/// allocated with input_allocate_device(), even before it is registered
/// with input_register_device(), but the event will not reach any of the
/// input handlers. Such early invocation of input_event() may be used
/// to 'seed' initial state of a switch or initial position of absolute
/// axis, etc.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_event")]
extern "C" fn input_event(dev: *mut input_dev, r#type: u32, code: u32, value: i32) {
    if is_event_supported(r#type, unsafe { (*dev).evbit.as_mut_ptr() }, EV_MAX as u32)
        != 0 {
        let mut __UNIQUE_ID_guard_470: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_470)
            as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_471: *mut __SlateRecord_spinlock_h_642 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
                as *mut __SlateRecord_spinlock_h_642
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_471)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        input_handle_event(dev, r#type, code, value);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_event_472: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev, u32, u32, i32)>, *mut ()>(
        Some(input_event),
    )
};

// input_inject_event() - send input event from input handler
// @handle: input handle to send event through
// @type: type of the event
// @code: event code
// @value: value of the event
//
// Similar to input_event() but will ignore event if device is
// "grabbed" and handle injecting event is not the one that owns
// the device.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_inject_event_478: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_handle, u32, u32, i32)>, *mut ()>(
        Some(input_inject_event),
    )
};

/// input_alloc_absinfo - allocates array of input_absinfo structs
/// @dev: the input device emitting absolute events
///
/// If the absinfo struct the caller asked for is already allocated, this
/// functions will not do anything.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_alloc_absinfo")]
extern "C" fn input_alloc_absinfo(dev: *mut input_dev) {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    if !::slate_support::opaque_is_null(unsafe { (*dev).absinfo }) {
        return;
    }
    let mut __v0: *mut input_absinfo;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<input_absinfo>() as u64,
        ABS_CNT!() as u64,
    );
    let mut __v1: *mut ();
    let mut __v2: *mut ();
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
                    __slate_compound_3 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_3)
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
                    __slate_compound_4 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_4)
                }
            },
        );
    }
    __v2 = _res;
    __v1 = __v2;
    __v0 = __v1 as *mut input_absinfo;
    unsafe {
        (*dev).absinfo = __v0;
    }
    if ::slate_support::opaque_is_null(unsafe { (*dev).absinfo }) {
        dev_err!(
            {
                let __v5: *mut device = unsafe { (*dev).dev.parent };
                if !::slate_support::opaque_is_null(__v5) {
                    __v5
                } else {
                    unsafe { core::ptr::addr_of_mut!((*dev).dev) }
                }
            },
            c"%s: unable to allocate memory\n".as_ptr() as *mut u8,
            c"input_alloc_absinfo".as_ptr() as *mut u8
        );
        // We will handle this allocation failure in
        // input_register_device() when we refuse to register input
        // device with ABS bits but without absinfo.
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_alloc_absinfo_479: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev)>, *mut ()>(
        Some(input_alloc_absinfo),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_set_abs_params")]
extern "C" fn input_set_abs_params(
    dev: *mut input_dev,
    axis: u32,
    min: i32,
    max: i32,
    fuzz: i32,
    flat: i32,
) {
    let mut absinfo: *mut input_absinfo = core::ptr::null_mut();
    unsafe {
        __set_bit!(0x03i32, (*dev).evbit.as_mut_ptr());
        __set_bit__2!(axis, (*dev).absbit.as_mut_ptr());
    }
    input_alloc_absinfo(dev);
    if ::slate_support::opaque_is_null(unsafe { (*dev).absinfo }) {
        return;
    }
    absinfo = unsafe { (*dev).absinfo.wrapping_offset(axis as isize) };
    unsafe {
        (*absinfo).minimum = min;
        (*absinfo).maximum = max;
        (*absinfo).fuzz = fuzz;
        (*absinfo).flat = flat;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_set_abs_params_480: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev, u32, i32, i32, i32, i32)>, *mut ()>(
        Some(input_set_abs_params),
    )
};

/// input_copy_abs - Copy absinfo from one input_dev to another
/// @dst: Destination input device to copy the abs settings to
/// @dst_axis: ABS_* value selecting the destination axis
/// @src: Source input device to copy the abs settings from
/// @src_axis: ABS_* value selecting the source axis
///
/// Set absinfo for the selected destination axis by copying it from
/// the specified source input device's source axis.
/// This is useful to e.g. setup a pen/stylus input-device for combined
/// touchscreen/pen hardware where the pen uses the same coordinates as
/// the touchscreen.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_copy_abs")]
extern "C" fn input_copy_abs(
    dst: *mut input_dev,
    dst_axis: u32,
    src: *const input_dev,
    src_axis: u32,
) {
    // src must have EV_ABS and src_axis set
    let mut __v0: i64;
    let __v1: i32 = if true
        && unsafe {
            __slate_intrinsic_1cfe0293d0a2af8d(((*src).evbit.as_ptr() as u64) != 0)
        } && (unsafe { (*src).evbit.as_ptr() as u64 }) != 0
        && unsafe { __slate_intrinsic_f217c4720f04f6db(*(*src).evbit.as_ptr()) } {
        const_test_bit(0x03u64, unsafe { (*src).evbit.as_ptr() }) as i32
    } else {
        _test_bit(0x03u64, unsafe { (*src).evbit.as_ptr() }) as i32
    };
    let __ret_warn_on: i32 = !(__v1 != 0
        && (unsafe { test_bit__10!(src_axis, (*src).absbit.as_ptr()) }) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "481: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 481b - ., 3; .popsection\n# {0}",
                const 481i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_input_copy_abs_3,
                sym __slate_asm_string_input_copy_abs_4,
                const 493i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "482: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 482b - ., 4; .popsection\n# {0}",
                const 482i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return;
    }
    // input_alloc_absinfo() may have failed for the source. Our caller is
    // expected to catch this when registering the input devices, which may
    // happen after the input_copy_abs() call.
    if ::slate_support::opaque_is_null(unsafe { (*src).absinfo }) {
        return;
    }
    input_set_capability(dst, EV_ABS as u32, dst_axis);
    if ::slate_support::opaque_is_null(unsafe { (*dst).absinfo }) {
        return;
    }
    unsafe {
        *(*dst).absinfo.wrapping_offset(dst_axis as isize) = *(*src).absinfo
            .wrapping_offset(src_axis as isize);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_copy_abs_483: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev, u32, *const input_dev, u32)>, *mut ()>(
        Some(input_copy_abs),
    )
};

// input_grab_device - grabs device for exclusive use
// @handle: input handle that wants to own the device
//
// When a device is grabbed by an input handle all events generated by
// the device are delivered only to this handle. Also events injected
// by other input handles are ignored while device is grabbed.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_grab_device_490: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_handle) -> i32>, *mut ()>(
        Some(input_grab_device),
    )
};

fn __input_release_device(mut handle: *mut input_handle) {
    let dev: *mut input_dev = unsafe { (*handle).dev };
    let mut grabber: *mut input_handle = core::ptr::null_mut();
    let mut __v0: *mut input_handle;
    RCU_LOCKDEP_WARN!(
        !((unsafe {
            lockdep_is_held(core::ptr::addr_of_mut!((*dev).mutex) as *const ())
        }) != 0)
    );
    __v0 = unsafe { (*dev).grab };
    grabber = __v0;
    if grabber == handle {
        let _r_a_p__v: u64 = 0;
        if true && _r_a_p__v == 0 {
            if !(__native_word__11!()
                || ((const { core::mem::size_of::<*mut input_handle>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_491() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            unsafe {
                __WRITE_ONCE__11!((*dev).grab, _r_a_p__v as *mut input_handle);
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
                || ((const { core::mem::size_of::<*mut input_handle>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_493() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            unsafe {
                __WRITE_ONCE__11!(
                    *core::ptr::addr_of_mut!((*dev).grab),
                    RCU_INITIALIZER!(_r_a_p__v as *mut input_handle)
                );
            }
        }
        // Make sure input_pass_values() notices that grab is gone
        unsafe { synchronize_rcu() };
        handle = unsafe {
            list_first_entry__14!(core::ptr::addr_of_mut!((*dev).h_list))
        };
        while (unsafe {
            list_entry_is_head!(handle, core::ptr::addr_of_mut!((*dev).h_list), d_node)
        }) == 0 {
            if (unsafe { (*handle).open }) != 0
                && (unsafe { (*(*handle).handler).start }) != None {
                unsafe { (*(*handle).handler).start.unwrap()(handle) };
            }
            handle = list_next_entry__13!(handle, d_node);
        }
    }
}

/// input_release_device - release previously grabbed device
/// @handle: input handle that owns the device
///
/// Releases previously grabbed device so that other input handles can
/// start receiving input events. Upon release all handlers attached
/// to the device have their start() method called so they have a change
/// to synchronize device state with the rest of the system.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_release_device")]
extern "C" fn input_release_device(handle: *mut input_handle) {
    let dev: *mut input_dev = unsafe { (*handle).dev };
    let mut __UNIQUE_ID_guard_494: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_494) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_495: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*dev).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_495)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    __input_release_device(handle);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_release_device_496: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_handle)>, *mut ()>(
        Some(input_release_device),
    )
};

/// Iterate through the logical state of the input device (LEDs, sounds,
/// auto-repeat) and explicitly push that state down to the hardware
/// via dev->event() to match the current logical state (if activate is true),
/// or forcibly turn off all feedback like LEDs and sounds during teardown
/// or suspend (if activate is false).
///
/// Primarily used as a state-replay mechanism after a device is opened
/// or uninhibited, as events might have been dropped by the core while the
/// hardware was not marked as ready.
fn input_dev_toggle(dev: *mut input_dev, activate: bool) {
    if (unsafe { (*dev).event }) == None || !unsafe { (*dev).ready } {
        return;
    }
    INPUT_DO_TOGGLE!(dev, led, activate);
    INPUT_DO_TOGGLE__2!(dev, snd, activate);
    if activate && (unsafe { test_bit!(0x14i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        unsafe {
            (*dev).event
                .unwrap()(
                dev,
                EV_REP as u32,
                REP_PERIOD as u32,
                *(*dev).rep.as_mut_ptr().wrapping_offset(REP_PERIOD as isize),
            )
        };
        unsafe {
            (*dev).event
                .unwrap()(
                dev,
                EV_REP as u32,
                REP_DELAY as u32,
                *(*dev).rep.as_mut_ptr().wrapping_offset(REP_DELAY as isize),
            )
        };
    }
}

fn input_start_device(dev: *mut input_dev) -> i32 {
    let mut error: i32 = 0;
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*dev).mutex));
    }
    let __v0: u32 = unsafe { (*dev).users };
    unsafe {
        (*dev).users = __v0.wrapping_add(1);
    }
    if __v0 == 0 && !unsafe { (*dev).inhibited } {
        if (unsafe { (*dev).open }) != None {
            error = unsafe { (*dev).open.unwrap()(dev) };
            if error != 0 {
                unsafe {
                    (*dev).users = (*dev).users.wrapping_sub(1);
                }
                return error;
            }
        }
        {
            let mut scope: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
                unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
            );
            let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(scope) as *mut _;
            let __slate_cleanup_1 = ::slate_support::Guard(
                &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_1 as *mut _),
            );
            let mut __UNIQUE_ID_unlock_498: *mut __SlateRecord_spinlock_h_620 = unsafe {
                ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
                    as *mut __SlateRecord_spinlock_h_620
            };
            let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_498)
                as *mut _;
            let __slate_cleanup_2 = ::slate_support::Guard(
                &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_2 as *mut _),
            );
            while !::slate_support::opaque_is_null(class_spinlock_irq_lock_ptr(&scope))
                || !__is_cond_ptr__2!() {
                if false {
                    break;
                } else {
                    unsafe {
                        (*dev).ready = true;
                    }
                    input_dev_toggle(dev, true);
                }
                break;
            }
        }
        if !::slate_support::opaque_is_null(unsafe { (*dev).poller }) {
            unsafe { input_dev_poller_start((*dev).poller) };
        }
    }
    0
}

// input_open_device - open input device
// @handle: handle through which device is being accessed
//
// This function should be called by input handlers when they
// want to start receive events from given input device.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_open_device_502: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_handle) -> i32>, *mut ()>(
        Some(input_open_device),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_flush_device_506: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_handle, *mut file) -> i32>, *mut ()>(
        Some(input_flush_device),
    )
};

/// input_close_device - close input device
/// @handle: handle through which device is being accessed
///
/// This function should be called by input handlers when they
/// want to stop receive events from given input device.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_close_device")]
extern "C" fn input_close_device(handle: *mut input_handle) {
    let dev: *mut input_dev = unsafe { (*handle).dev };
    let mut __UNIQUE_ID_guard_507: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_507) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_508: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*dev).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_508)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    __input_release_device(handle);
    if !unsafe { (*(*handle).handler).passive_observer } {
        let __v2: u32 = unsafe { (*dev).users.wrapping_sub(1) };
        unsafe {
            (*dev).users = __v2;
        }
        if __v2 == 0 && !unsafe { (*dev).inhibited } {
            if !::slate_support::opaque_is_null(unsafe { (*dev).poller }) {
                unsafe { input_dev_poller_stop((*dev).poller) };
            }
            {
                let mut scope: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
                    unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
                );
                let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(scope) as *mut _;
                let __slate_cleanup_3 = ::slate_support::Guard(
                    &mut || class_spinlock_irq_destructor(
                        __slate_cleanup_ptr_3 as *mut _,
                    ),
                );
                let mut __UNIQUE_ID_unlock_510: *mut __SlateRecord_spinlock_h_620 = unsafe {
                    ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
                        as *mut __SlateRecord_spinlock_h_620
                };
                let __slate_cleanup_ptr_4 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_510)
                    as *mut _;
                let __slate_cleanup_4 = ::slate_support::Guard(
                    &mut || __class_spinlock_irq_cleanup_ctx(
                        __slate_cleanup_ptr_4 as *mut _,
                    ),
                );
                while !::slate_support::opaque_is_null(
                    class_spinlock_irq_lock_ptr(&scope),
                ) || !__is_cond_ptr__2!() {
                    if false {
                        break;
                    } else {
                        input_dev_toggle(dev, false);
                        unsafe {
                            (*dev).ready = false;
                        }
                    }
                    break;
                }
            }
            if (unsafe { (*dev).close }) != None {
                unsafe { (*dev).close.unwrap()(dev) };
            }
        }
    }
    let __v6: i32 = unsafe { (*handle).open.wrapping_sub(1) };
    unsafe {
        (*handle).open = __v6;
    }
    if __v6 == 0 {
        // synchronize_rcu() makes sure that input_pass_values()
        // completed and that no more input events are delivered
        // through this handle
        unsafe { synchronize_rcu() };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_close_device_511: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_handle)>, *mut ()>(
        Some(input_close_device),
    )
};

/// Simulate keyup events for all keys that are marked as pressed.
/// The function must be called with dev->event_lock held.
fn input_dev_release_keys(dev: *mut input_dev) -> bool {
    let mut need_sync: bool = false;
    let mut code: i32 = 0;
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*dev).event_lock));
    }
    if is_event_supported(
        EV_KEY as u32,
        unsafe { (*dev).evbit.as_mut_ptr() },
        EV_MAX as u32,
    ) != 0 {
        code = 0;
        loop {
            code = find_next_bit(
                unsafe { (*dev).key.as_mut_ptr() as *const u64 },
                0x2ffi32.wrapping_add(1i32) as u64,
                code as u64,
            ) as i32;
            if code >= 0x2ffi32.wrapping_add(1i32) {
                break;
            }
            input_handle_event(dev, EV_KEY as u32, code as u32, 0i32);
            need_sync = true;
            code = code.wrapping_add(1);
        }
    }
    need_sync
}

/// Prepare device for unregistering
fn input_disconnect_device(dev: *mut input_dev) {
    let mut handle: *mut input_handle = core::ptr::null_mut();
    // Mark device as going away. Note that we take dev->mutex here
    // not to protect access to dev->going_away but rather to ensure
    // that there are no threads in the middle of input_open_device()
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_513: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).mutex) as u64) as *mut ())
                as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_513)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_mutex_lock_ptr(&scope))
            || !__is_cond_ptr!() {
            if false {
                break;
            } else {
                unsafe {
                    (*dev).going_away = true;
                }
            }
            break;
        }
    }
    let mut __UNIQUE_ID_guard_514: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
        unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
    );
    let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_514) as *mut _;
    let __slate_cleanup_3 = ::slate_support::Guard(
        &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_3 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_515: *mut __SlateRecord_spinlock_h_620 = unsafe {
        ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_620
    };
    let __slate_cleanup_ptr_4 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_515)
        as *mut _;
    let __slate_cleanup_4 = ::slate_support::Guard(
        &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_4 as *mut _),
    );
    // Simulate keyup events for all pressed keys so that handlers
    // are not left with "stuck" keys. The driver may continue
    // generate events even after we done here but they will not
    // reach any handlers.
    if input_dev_release_keys(dev) {
        input_handle_event(dev, EV_SYN as u32, SYN_REPORT as u32, 1i32);
    }
    handle = unsafe { list_first_entry__14!(core::ptr::addr_of_mut!((*dev).h_list)) };
    while (unsafe {
        list_entry_is_head!(handle, core::ptr::addr_of_mut!((*dev).h_list), d_node)
    }) == 0 {
        unsafe {
            (*handle).open = 0;
        }
        handle = list_next_entry__13!(handle, d_node);
    }
}

/// input_scancode_to_scalar() - converts scancode in &struct input_keymap_entry
/// @ke: keymap entry containing scancode to be converted.
/// @scancode: pointer to the location where converted scancode should
/// 	be stored.
///
/// This function is used to convert scancode stored in &struct keymap_entry
/// into scalar form understood by legacy keymap handling methods. These
/// methods expect scancodes to be represented as 'unsigned int'.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_scancode_to_scalar")]
extern "C" fn input_scancode_to_scalar(
    ke: *const input_keymap_entry,
    scancode: *mut u32,
) -> i32 {
    match unsafe { (*ke).len as i32 } {
        1 => {
            unsafe {
                *scancode = *((*ke).scancode.as_ptr() as *mut u8) as u32;
            }
        }
        2 => {
            unsafe {
                *scancode = *((*ke).scancode.as_ptr() as *mut u16) as u32;
            }
        }
        4 => {
            unsafe {
                *scancode = *((*ke).scancode.as_ptr() as *mut u32);
            }
        }
        _ => {
            return EINVAL.wrapping_neg();
        }
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_scancode_to_scalar_516: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const input_keymap_entry, *mut u32) -> i32>, *mut ()>(
        Some(input_scancode_to_scalar),
    )
};

// Those routines handle the default case where no [gs]etkeycode() is
// defined. In this case, an array indexed by the scancode is used.
fn input_fetch_keycode(dev: *mut input_dev, index: u32) -> u32 {
    match unsafe { (*dev).keycodesize } {
        1 => {
            return unsafe {
                *((*dev).keycode as *mut u8).wrapping_offset(index as isize) as u32
            };
        }
        2 => {
            return unsafe {
                *((*dev).keycode as *mut u16).wrapping_offset(index as isize) as u32
            };
        }
        _ => {
            return unsafe {
                *((*dev).keycode as *mut u32).wrapping_offset(index as isize)
            };
        }
    }
    unsafe { core::mem::zeroed() }
}

#[unsafe(link_section = ".text.slate_distinct.input.input_default_getkeycode")]
extern "C" fn input_default_getkeycode(
    dev: *mut input_dev,
    ke: *mut input_keymap_entry,
) -> i32 {
    let mut index: u32 = 0;
    let mut error: i32 = 0;
    if (unsafe { (*dev).keycodesize }) == 0 {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*ke).flags as i32 }) & INPUT_KEYMAP_BY_INDEX != 0 {
        index = unsafe { (*ke).index as u32 };
    } else {
        error = input_scancode_to_scalar(
            ke as *const input_keymap_entry,
            core::ptr::addr_of_mut!(index),
        );
        if error != 0 {
            return error;
        }
    }
    if index >= unsafe { (*dev).keycodemax } {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        (*ke).keycode = input_fetch_keycode(dev, index);
        (*ke).index = index as u16;
        (*ke).len = core::mem::size_of::<u32>() as u8;
    }
    unsafe {
        memcpy(
            (*ke).scancode.as_mut_ptr() as *mut (),
            core::ptr::addr_of_mut!(index) as *const (),
            core::mem::size_of::<u32>() as u64,
        )
    };
    0
}

/// input_default_setkeycode - default setkeycode method
/// @dev: input device which keymap is being updated.
/// @ke: new keymap entry.
/// @old_keycode: pointer to the location where old keycode should be stored.
///
/// This function is the default implementation of &input_dev.setkeycode()
/// method. It is typically used when a driver does not provide its own
/// implementation, but it is also exported so drivers can extend it.
///
/// The function must be called with &input_dev.event_lock held.
///
/// Return: 0 on success, or a negative error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_default_setkeycode")]
extern "C" fn input_default_setkeycode(
    dev: *mut input_dev,
    ke: *const input_keymap_entry,
    old_keycode: *mut u32,
) -> i32 {
    let mut index: u32 = 0;
    let mut error: i32 = 0;
    let mut i: i32 = 0;
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*dev).event_lock));
    }
    if (unsafe { (*dev).keycodesize }) == 0 {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*ke).flags as i32 }) & INPUT_KEYMAP_BY_INDEX != 0 {
        index = unsafe { (*ke).index as u32 };
    } else {
        error = input_scancode_to_scalar(ke, core::ptr::addr_of_mut!(index));
        if error != 0 {
            return error;
        }
    }
    if index >= unsafe { (*dev).keycodemax } {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*dev).keycodesize as u64 }) < (core::mem::size_of::<u32>() as u64)
        && (unsafe { (*ke).keycode >> (*dev).keycodesize.wrapping_mul(8) }) != 0 {
        return EINVAL.wrapping_neg();
    }
    match unsafe { (*dev).keycodesize } {
        1 => {
            let k: *mut u8 = unsafe { (*dev).keycode as *mut u8 };
            unsafe {
                *old_keycode = *k.wrapping_offset(index as isize) as u32;
                *k.wrapping_offset(index as isize) = (*ke).keycode as u8;
            }
        }
        2 => {
            let k: *mut u16 = unsafe { (*dev).keycode as *mut u16 };
            unsafe {
                *old_keycode = *k.wrapping_offset(index as isize) as u32;
                *k.wrapping_offset(index as isize) = (*ke).keycode as u16;
            }
        }
        _ => {
            let k: *mut u32 = unsafe { (*dev).keycode as *mut u32 };
            unsafe {
                *old_keycode = *k.wrapping_offset(index as isize);
                *k.wrapping_offset(index as isize) = (*ke).keycode;
            }
        }
    }
    if (unsafe { *old_keycode }) <= (KEY_MAX as u32) {
        unsafe {
            __clear_bit__2!(*old_keycode, (*dev).keybit.as_mut_ptr());
        }
        i = 0;
        while (i as u32) < unsafe { (*dev).keycodemax } {
            if input_fetch_keycode(dev, i as u32) == unsafe { *old_keycode } {
                unsafe {
                    __set_bit__2!(*old_keycode, (*dev).keybit.as_mut_ptr());
                }
                // Setting the bit twice is useless, so break
                break;
            }
            i = i.wrapping_add(1);
        }
    }
    unsafe {
        __set_bit__2!((*ke).keycode, (*dev).keybit.as_mut_ptr());
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_default_setkeycode_517: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev, *const input_keymap_entry, *mut u32) -> i32>, *mut ()>(
        Some(input_default_setkeycode),
    )
};

/// input_get_keycode - retrieve keycode currently mapped to a given scancode
/// @dev: input device which keymap is being queried
/// @ke: keymap entry
///
/// This function should be called by anyone interested in retrieving current
/// keymap. Presently evdev handlers use it.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_get_keycode")]
extern "C" fn input_get_keycode(
    dev: *mut input_dev,
    ke: *mut input_keymap_entry,
) -> i32 {
    let mut __UNIQUE_ID_guard_518: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_518) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_519: *mut __SlateRecord_spinlock_h_642 = unsafe {
        ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_642
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_519)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    unsafe { (*dev).getkeycode.unwrap()(dev, ke) }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_get_keycode_520: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev, *mut input_keymap_entry) -> i32>, *mut ()>(
        Some(input_get_keycode),
    )
};

/// input_set_keycode - attribute a keycode to a given scancode
/// @dev: input device which keymap is being updated
/// @ke: new keymap entry
///
/// This function should be called by anyone needing to update current
/// keymap. Presently keyboard and evdev handlers use it.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_set_keycode")]
extern "C" fn input_set_keycode(
    dev: *mut input_dev,
    ke: *const input_keymap_entry,
) -> i32 {
    let mut old_keycode: u32 = 0;
    let mut error: i32 = 0;
    if (unsafe { (*ke).keycode }) > (KEY_MAX as u32) {
        return EINVAL.wrapping_neg();
    }
    let mut __UNIQUE_ID_guard_521: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_521) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_522: *mut __SlateRecord_spinlock_h_642 = unsafe {
        ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_642
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_522)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    error = unsafe {
        (*dev).setkeycode.unwrap()(dev, ke, core::ptr::addr_of_mut!(old_keycode))
    };
    if error != 0 {
        return error;
    }
    // Make sure KEY_RESERVED did not get enabled.
    unsafe {
        __clear_bit!(0i32, (*dev).keybit.as_mut_ptr());
    }
    // Simulate keyup event if keycode is not present
    // in the keymap anymore
    if old_keycode > (KEY_MAX as u32) {
        dev_warn__3!(
            {
                let __v2: *mut device = unsafe { (*dev).dev.parent };
                if !::slate_support::opaque_is_null(__v2) {
                    __v2
                } else {
                    unsafe { core::ptr::addr_of_mut!((*dev).dev) }
                }
            },
            c"%s: got too big old keycode %#x\n".as_ptr() as *mut u8,
            c"input_set_keycode".as_ptr() as *mut u8,
            old_keycode
        );
    } else {
        let __v3: i32 = if true
            && unsafe {
                __slate_intrinsic_1cfe0293d0a2af8d(
                    ((*dev).evbit.as_mut_ptr() as u64) != 0,
                )
            } && (unsafe { (*dev).evbit.as_mut_ptr() as u64 }) != 0
            && unsafe {
                __slate_intrinsic_f217c4720f04f6db(
                    *((*dev).evbit.as_mut_ptr() as *const u64),
                )
            } {
            const_test_bit(0x01u64, unsafe { (*dev).evbit.as_mut_ptr() as *const u64 })
                as i32
        } else {
            _test_bit(0x01u64, unsafe { (*dev).evbit.as_mut_ptr() as *const u64 }) as i32
        };
        let __v4: bool = __v3 != 0
            && is_event_supported(
                old_keycode,
                unsafe { (*dev).keybit.as_mut_ptr() },
                KEY_MAX as u32,
            ) == 0;
        if __v4
            && (unsafe {
                __test_and_clear_bit__2!(old_keycode, (*dev).key.as_mut_ptr())
            }) != 0 {
            // We have to use input_event_dispose() here directly instead
            // of input_handle_event() because the key we want to release
            // here is considered no longer supported by the device and
            // input_handle_event() will ignore it.
            input_event_dispose(
                dev,
                INPUT_PASS_TO_HANDLERS,
                EV_KEY as u32,
                old_keycode,
                0i32,
            );
            input_event_dispose(
                dev,
                INPUT_PASS_TO_HANDLERS | INPUT_FLUSH,
                EV_SYN as u32,
                SYN_REPORT as u32,
                1i32,
            );
        }
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_set_keycode_523: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev, *const input_keymap_entry) -> i32>, *mut ()>(
        Some(input_set_keycode),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_match_device_id")]
extern "C" fn input_match_device_id(
    dev: *const input_dev,
    id: *const input_device_id,
) -> bool {
    if (unsafe { (*id).flags }) & (INPUT_DEVICE_ID_MATCH_BUS as u64) != 0 {
        if unsafe { ((*id).bustype as i32) != ((*dev).id.bustype as i32) } {
            return false;
        }
    }
    if (unsafe { (*id).flags }) & (INPUT_DEVICE_ID_MATCH_VENDOR as u64) != 0 {
        if unsafe { ((*id).vendor as i32) != ((*dev).id.vendor as i32) } {
            return false;
        }
    }
    if (unsafe { (*id).flags }) & (INPUT_DEVICE_ID_MATCH_PRODUCT as u64) != 0 {
        if unsafe { ((*id).product as i32) != ((*dev).id.product as i32) } {
            return false;
        }
    }
    if (unsafe { (*id).flags }) & (INPUT_DEVICE_ID_MATCH_VERSION as u64) != 0 {
        if unsafe { ((*id).version as i32) != ((*dev).id.version as i32) } {
            return false;
        }
    }
    let __v0: bool = !unsafe {
        bitmap_subset((*id).evbit.as_ptr(), (*dev).evbit.as_ptr(), EV_MAX as u32)
    }
        || !unsafe {
            bitmap_subset((*id).keybit.as_ptr(), (*dev).keybit.as_ptr(), KEY_MAX as u32)
        };
    let __v1: bool = __v0
        || !unsafe {
            bitmap_subset((*id).relbit.as_ptr(), (*dev).relbit.as_ptr(), REL_MAX as u32)
        };
    let __v2: bool = __v1
        || !unsafe {
            bitmap_subset((*id).absbit.as_ptr(), (*dev).absbit.as_ptr(), ABS_MAX as u32)
        };
    let __v3: bool = __v2
        || !unsafe {
            bitmap_subset((*id).mscbit.as_ptr(), (*dev).mscbit.as_ptr(), MSC_MAX as u32)
        };
    let __v4: bool = __v3
        || !unsafe {
            bitmap_subset((*id).ledbit.as_ptr(), (*dev).ledbit.as_ptr(), LED_MAX as u32)
        };
    let __v5: bool = __v4
        || !unsafe {
            bitmap_subset((*id).sndbit.as_ptr(), (*dev).sndbit.as_ptr(), SND_MAX as u32)
        };
    let __v6: bool = __v5
        || !unsafe {
            bitmap_subset((*id).ffbit.as_ptr(), (*dev).ffbit.as_ptr(), FF_MAX as u32)
        };
    let __v7: bool = __v6
        || !unsafe {
            bitmap_subset((*id).swbit.as_ptr(), (*dev).swbit.as_ptr(), SW_MAX as u32)
        };
    if __v7
        || !unsafe {
            bitmap_subset(
                (*id).propbit.as_ptr(),
                (*dev).propbit.as_ptr(),
                INPUT_PROP_MAX as u32,
            )
        } {
        return false;
    }
    true
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_match_device_id_524: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const input_dev, *const input_device_id) -> bool>, *mut ()>(
        Some(input_match_device_id),
    )
};

fn input_match_device(
    handler: *mut input_handler,
    dev: *mut input_dev,
) -> *const input_device_id {
    let mut id: *const input_device_id = core::ptr::null();
    id = unsafe { (*handler).id_table };
    while (unsafe { (*id).flags }) != 0 {
        if input_match_device_id(dev as *const input_dev, id)
            && ((unsafe { (*handler).r#match }) == None
                || unsafe { (*handler).r#match.unwrap()(handler, dev) }) {
            return id;
        }
        id = id.wrapping_offset(1 as isize);
    }
    core::ptr::null::<input_device_id>()
}

fn input_attach_handler(dev: *mut input_dev, handler: *mut input_handler) -> i32 {
    let mut id: *const input_device_id = core::ptr::null();
    let mut error: i32 = 0;
    id = input_match_device(handler, dev);
    if ::slate_support::opaque_is_null(id) {
        return ENODEV.wrapping_neg();
    }
    error = unsafe { (*handler).connect.unwrap()(handler, dev, id) };
    if error != 0 && error != ENODEV.wrapping_neg() {
        unsafe {
            printk__4!(
                c"\x013input: failed to attach handler %s to device %s, error: %d\n"
                    .as_ptr() as *mut u8,
                (*handler).name,
                kobject_name(core::ptr::addr_of_mut!((*dev).dev.kobj) as *const kobject),
                error
            );
        }
    }
    error
}

static mut proc_bus_input_dir: *mut proc_dir_entry = unsafe { core::mem::zeroed() };

static mut input_devices_poll_wait: wait_queue_head = {
    let mut __t0: wait_queue_head = unsafe { core::mem::zeroed() };
    __t0.lock = spinlock {
        __slate_anon_0: {
            let mut __t1: __SlateRecord_spinlock_types_h_18 = unsafe {
                core::mem::zeroed()
            };
            __t1.rlock = raw_spinlock {
                raw_lock: qspinlock {
                    __slate_anon_0: {
                        let mut __t2: __SlateRecord_qspinlock_types_h_15 = unsafe {
                            core::mem::zeroed()
                        };
                        __t2.val = __SlateRecord_types_h_188 {
                            counter: 0i32,
                        };
                        __t2
                    },
                },
            };
            __t1
        },
    };
    __t0.head = unsafe {
        list_head {
            next: core::ptr::addr_of_mut!(input_devices_poll_wait.head),
            prev: core::ptr::addr_of_mut!(input_devices_poll_wait.head),
        }
    };
    __t0
};

static mut input_devices_state: i32 = unsafe { core::mem::zeroed() };

fn input_wakeup_procfs_readers() {
    unsafe {
        input_devices_state = input_devices_state.wrapping_add(1);
    }
    wake_up!(core::ptr::addr_of_mut!(input_devices_poll_wait));
}

#[repr(C)]
#[derive(Clone, Copy)]
struct input_seq_state {
    pos: u16,
    mutex_acquired: bool,
    input_devices_state: i32,
}

#[unsafe(link_section = ".text.slate_distinct.input.input_proc_devices_poll")]
extern "C" fn input_proc_devices_poll(
    file: *mut file,
    wait: *mut poll_table_struct,
) -> u32 {
    let seq: *mut seq_file = unsafe { (*file).private_data as *mut seq_file };
    let state: *mut input_seq_state = unsafe { (*seq).private as *mut input_seq_state };
    poll_wait(file, core::ptr::addr_of_mut!(input_devices_poll_wait), wait);
    if unsafe { (*state).input_devices_state != input_devices_state } {
        unsafe {
            (*state).input_devices_state = input_devices_state;
        }
        return EPOLLIN | EPOLLRDNORM;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.input.input_devices_seq_start")]
extern "C" fn input_devices_seq_start(seq: *mut seq_file, pos: *mut i64) -> *mut () {
    let state: *mut input_seq_state = unsafe { (*seq).private as *mut input_seq_state };
    let mut error: i32 = 0;
    error = unsafe { mutex_lock_interruptible(core::ptr::addr_of_mut!(input_mutex)) };
    if error != 0 {
        unsafe {
            (*state).mutex_acquired = false;
        }
        return ERR_PTR(error as i64);
    }
    unsafe {
        (*state).mutex_acquired = true;
    }
    unsafe { seq_list_start(core::ptr::addr_of_mut!(input_dev_list), *pos) as *mut () }
}

#[unsafe(link_section = ".text.slate_distinct.input.input_devices_seq_next")]
extern "C" fn input_devices_seq_next(
    seq: *mut seq_file,
    v: *mut (),
    pos: *mut i64,
) -> *mut () {
    unsafe { seq_list_next(v, core::ptr::addr_of_mut!(input_dev_list), pos) as *mut () }
}

#[unsafe(link_section = ".text.slate_distinct.input.input_seq_stop")]
extern "C" fn input_seq_stop(seq: *mut seq_file, v: *mut ()) {
    let state: *mut input_seq_state = unsafe { (*seq).private as *mut input_seq_state };
    if unsafe { (*state).mutex_acquired } {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!(input_mutex)) };
    }
}

fn input_seq_print_bitmap(
    seq: *mut seq_file,
    name: *const u8,
    bitmap: *mut u64,
    max: i32,
) {
    let mut i: i32 = 0;
    let mut skip_empty: bool = true;
    let mut buf: __SlateAlign16<[u8; 18]> = __SlateAlign16([0u8; 18]);
    unsafe { seq_printf(seq, c"B: %s=".as_ptr() as *const u8, name) };
    i = BITS_TO_LONGS!(max).wrapping_sub(1) as i32;
    while i >= 0 {
        if (unsafe {
            input_bits_to_string(
                buf.0.as_mut_ptr(),
                core::mem::size_of::<[u8; 18]>() as i32,
                *bitmap.wrapping_offset(i as isize),
                skip_empty,
            )
        }) != 0 {
            skip_empty = false;
            unsafe {
                seq_printf(
                    seq,
                    c"%s%s".as_ptr() as *const u8,
                    buf.0.as_mut_ptr(),
                    if i > 0 {
                        c" ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                )
            };
        }
        i = i.wrapping_sub(1);
    }
    // If no output was produced print a single 0.
    if skip_empty {
        unsafe { seq_putc(seq, b'0') };
    }
    unsafe { seq_putc(seq, b'\n') };
}

#[unsafe(link_section = ".text.slate_distinct.input.input_devices_seq_show")]
extern "C" fn input_devices_seq_show(seq: *mut seq_file, v: *mut ()) -> i32 {
    let dev: *mut input_dev = container_of__20!(v, input_dev);
    let path: *const u8 = unsafe {
        kobject_get_path(
            core::ptr::addr_of_mut!((*dev).dev.kobj) as *const kobject,
            GFP_KERNEL!(),
        ) as *const u8
    };
    let mut handle: *mut input_handle = core::ptr::null_mut();
    unsafe {
        seq_printf(
            seq,
            c"I: Bus=%04x Vendor=%04x Product=%04x Version=%04x\n".as_ptr() as *const u8,
            (*dev).id.bustype as i32,
            (*dev).id.vendor as i32,
            (*dev).id.product as i32,
            (*dev).id.version as i32,
        )
    };
    unsafe {
        seq_printf(
            seq,
            c"N: Name=\"%s\"\n".as_ptr() as *const u8,
            if !::slate_support::opaque_is_null((*dev).name) {
                (*dev).name
            } else {
                c"".as_ptr() as *const u8
            },
        )
    };
    unsafe {
        seq_printf(
            seq,
            c"P: Phys=%s\n".as_ptr() as *const u8,
            if !::slate_support::opaque_is_null((*dev).phys) {
                (*dev).phys
            } else {
                c"".as_ptr() as *const u8
            },
        )
    };
    unsafe {
        seq_printf(
            seq,
            c"S: Sysfs=%s\n".as_ptr() as *const u8,
            if !::slate_support::opaque_is_null(path) {
                path
            } else {
                c"".as_ptr() as *const u8
            },
        )
    };
    unsafe {
        seq_printf(
            seq,
            c"U: Uniq=%s\n".as_ptr() as *const u8,
            if !::slate_support::opaque_is_null((*dev).uniq) {
                (*dev).uniq
            } else {
                c"".as_ptr() as *const u8
            },
        )
    };
    seq_puts(seq, c"H: Handlers=".as_ptr() as *const u8);
    handle = unsafe { list_first_entry__14!(core::ptr::addr_of_mut!((*dev).h_list)) };
    while (unsafe {
        list_entry_is_head!(handle, core::ptr::addr_of_mut!((*dev).h_list), d_node)
    }) == 0 {
        unsafe { seq_printf(seq, c"%s ".as_ptr() as *const u8, (*handle).name) };
        handle = list_next_entry__13!(handle, d_node);
    }
    unsafe { seq_putc(seq, b'\n') };
    input_seq_print_bitmap(
        seq,
        c"PROP".as_ptr() as *const u8,
        unsafe { (*dev).propbit.as_mut_ptr() },
        INPUT_PROP_MAX,
    );
    input_seq_print_bitmap(
        seq,
        c"EV".as_ptr() as *const u8,
        unsafe { (*dev).evbit.as_mut_ptr() },
        EV_MAX,
    );
    if (unsafe { test_bit!(0x01i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        input_seq_print_bitmap(
            seq,
            c"KEY".as_ptr() as *const u8,
            unsafe { (*dev).keybit.as_mut_ptr() },
            KEY_MAX,
        );
    }
    if (unsafe { test_bit!(0x02i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        input_seq_print_bitmap(
            seq,
            c"REL".as_ptr() as *const u8,
            unsafe { (*dev).relbit.as_mut_ptr() },
            REL_MAX,
        );
    }
    if (unsafe { test_bit!(0x03i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        input_seq_print_bitmap(
            seq,
            c"ABS".as_ptr() as *const u8,
            unsafe { (*dev).absbit.as_mut_ptr() },
            ABS_MAX,
        );
    }
    if (unsafe { test_bit!(0x04i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        input_seq_print_bitmap(
            seq,
            c"MSC".as_ptr() as *const u8,
            unsafe { (*dev).mscbit.as_mut_ptr() },
            MSC_MAX,
        );
    }
    if (unsafe { test_bit!(0x11i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        input_seq_print_bitmap(
            seq,
            c"LED".as_ptr() as *const u8,
            unsafe { (*dev).ledbit.as_mut_ptr() },
            LED_MAX,
        );
    }
    if (unsafe { test_bit!(0x12i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        input_seq_print_bitmap(
            seq,
            c"SND".as_ptr() as *const u8,
            unsafe { (*dev).sndbit.as_mut_ptr() },
            SND_MAX,
        );
    }
    if (unsafe { test_bit!(0x15i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        input_seq_print_bitmap(
            seq,
            c"FF".as_ptr() as *const u8,
            unsafe { (*dev).ffbit.as_mut_ptr() },
            FF_MAX,
        );
    }
    if (unsafe { test_bit!(0x05i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        input_seq_print_bitmap(
            seq,
            c"SW".as_ptr() as *const u8,
            unsafe { (*dev).swbit.as_mut_ptr() },
            SW_MAX,
        );
    }
    unsafe { seq_putc(seq, b'\n') };
    unsafe { kfree(path as *const ()) };
    0
}

static input_devices_seq_ops: __SlateConst<seq_operations> = __SlateConst(
    seq_operations {
        start: Some(input_devices_seq_start),
        stop: Some(input_seq_stop),
        next: Some(input_devices_seq_next),
        show: Some(input_devices_seq_show),
    },
);

#[unsafe(link_section = ".text.slate_distinct.input.input_proc_devices_open")]
extern "C" fn input_proc_devices_open(inode: *mut inode, file: *mut file) -> i32 {
    unsafe {
        seq_open_private(
            file,
            core::ptr::addr_of!(input_devices_seq_ops.0),
            core::mem::size_of::<input_seq_state>() as i32,
        )
    }
}

static input_devices_proc_ops: __SlateConst<proc_ops> = __SlateConst(
    {
        let mut __t0: proc_ops = unsafe { core::mem::zeroed() };
        __t0.proc_open = Some(input_proc_devices_open);
        __t0.proc_read = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut file, *mut u8, u64, *mut i64) -> i64>>(
                seq_read as *const (),
            )
        };
        __t0.proc_lseek = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut file, i64, i32) -> i64>>(
                seq_lseek as *const (),
            )
        };
        __t0.proc_release = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut inode, *mut file) -> i32>>(
                seq_release_private as *const (),
            )
        };
        __t0.proc_poll = Some(input_proc_devices_poll);
        __t0
    },
);

#[unsafe(link_section = ".text.slate_distinct.input.input_handlers_seq_start")]
extern "C" fn input_handlers_seq_start(seq: *mut seq_file, pos: *mut i64) -> *mut () {
    let state: *mut input_seq_state = unsafe { (*seq).private as *mut input_seq_state };
    let mut error: i32 = 0;
    error = unsafe { mutex_lock_interruptible(core::ptr::addr_of_mut!(input_mutex)) };
    if error != 0 {
        unsafe {
            (*state).mutex_acquired = false;
        }
        return ERR_PTR(error as i64);
    }
    unsafe {
        (*state).mutex_acquired = true;
        (*state).pos = *pos as u16;
    }
    unsafe {
        seq_list_start(core::ptr::addr_of_mut!(input_handler_list), *pos) as *mut ()
    }
}

#[unsafe(link_section = ".text.slate_distinct.input.input_handlers_seq_next")]
extern "C" fn input_handlers_seq_next(
    seq: *mut seq_file,
    v: *mut (),
    pos: *mut i64,
) -> *mut () {
    let state: *mut input_seq_state = unsafe { (*seq).private as *mut input_seq_state };
    unsafe {
        (*state).pos = (*pos).wrapping_add(1) as u16;
    }
    unsafe {
        seq_list_next(v, core::ptr::addr_of_mut!(input_handler_list), pos) as *mut ()
    }
}

#[unsafe(link_section = ".text.slate_distinct.input.input_handlers_seq_show")]
extern "C" fn input_handlers_seq_show(seq: *mut seq_file, v: *mut ()) -> i32 {
    let handler: *mut input_handler = container_of__20!(v, input_handler);
    let state: *mut input_seq_state = unsafe { (*seq).private as *mut input_seq_state };
    unsafe {
        seq_printf(
            seq,
            c"N: Number=%u Name=%s".as_ptr() as *const u8,
            (*state).pos as i32,
            (*handler).name,
        )
    };
    if (unsafe { (*handler).filter }) != None {
        seq_puts(seq, c" (filter)".as_ptr() as *const u8);
    }
    if unsafe { (*handler).legacy_minors } {
        unsafe { seq_printf(seq, c" Minor=%d".as_ptr() as *const u8, (*handler).minor) };
    }
    unsafe { seq_putc(seq, b'\n') };
    0
}

static input_handlers_seq_ops: __SlateConst<seq_operations> = __SlateConst(
    seq_operations {
        start: Some(input_handlers_seq_start),
        stop: Some(input_seq_stop),
        next: Some(input_handlers_seq_next),
        show: Some(input_handlers_seq_show),
    },
);

#[unsafe(link_section = ".text.slate_distinct.input.input_proc_handlers_open")]
extern "C" fn input_proc_handlers_open(inode: *mut inode, file: *mut file) -> i32 {
    unsafe {
        seq_open_private(
            file,
            core::ptr::addr_of!(input_handlers_seq_ops.0),
            core::mem::size_of::<input_seq_state>() as i32,
        )
    }
}

static input_handlers_proc_ops: __SlateConst<proc_ops> = __SlateConst(
    {
        let mut __t0: proc_ops = unsafe { core::mem::zeroed() };
        __t0.proc_open = Some(input_proc_handlers_open);
        __t0.proc_read = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut file, *mut u8, u64, *mut i64) -> i64>>(
                seq_read as *const (),
            )
        };
        __t0.proc_lseek = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut file, i64, i32) -> i64>>(
                seq_lseek as *const (),
            )
        };
        __t0.proc_release = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut inode, *mut file) -> i32>>(
                seq_release_private as *const (),
            )
        };
        __t0
    },
);

#[unsafe(link_section = ".init.text")]
fn input_proc_init() -> i32 {
    let mut entry: *mut proc_dir_entry = core::ptr::null_mut();
    unsafe {
        proc_bus_input_dir = proc_mkdir(
            c"bus/input".as_ptr() as *const u8,
            core::ptr::null_mut::<proc_dir_entry>(),
        );
    }
    if ::slate_support::opaque_is_null(unsafe { proc_bus_input_dir }) {
        return ENOMEM.wrapping_neg();
    }
    entry = unsafe {
        proc_create(
            c"devices".as_ptr() as *const u8,
            0u16,
            proc_bus_input_dir,
            core::ptr::addr_of!(input_devices_proc_ops.0),
        )
    };
    if !::slate_support::opaque_is_null(entry) {
        entry = unsafe {
            proc_create(
                c"handlers".as_ptr() as *const u8,
                0u16,
                proc_bus_input_dir,
                core::ptr::addr_of!(input_handlers_proc_ops.0),
            )
        };
        if !::slate_support::opaque_is_null(entry) {
            return 0;
        }
        unsafe {
            remove_proc_entry(c"devices".as_ptr() as *const u8, proc_bus_input_dir)
        };
    }
    unsafe {
        remove_proc_entry(
            c"bus/input".as_ptr() as *const u8,
            core::ptr::null_mut::<proc_dir_entry>(),
        )
    };
    ENOMEM.wrapping_neg()
}

fn input_proc_exit() {
    unsafe { remove_proc_entry(c"devices".as_ptr() as *const u8, proc_bus_input_dir) };
    unsafe { remove_proc_entry(c"handlers".as_ptr() as *const u8, proc_bus_input_dir) };
    unsafe {
        remove_proc_entry(
            c"bus/input".as_ptr() as *const u8,
            core::ptr::null_mut::<proc_dir_entry>(),
        )
    };
}

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_name")]
extern "C" fn input_dev_show_name(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    unsafe {
        sysfs_emit(
            buf,
            c"%s\n".as_ptr() as *const u8,
            if !::slate_support::opaque_is_null((*input_dev).name) {
                (*input_dev).name
            } else {
                c"".as_ptr() as *const u8
            },
        ) as i64
    }
}

static mut dev_attr_name: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"name".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1345>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1345_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1345_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1345_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1345_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1345_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_name),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_phys")]
extern "C" fn input_dev_show_phys(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    unsafe {
        sysfs_emit(
            buf,
            c"%s\n".as_ptr() as *const u8,
            if !::slate_support::opaque_is_null((*input_dev).phys) {
                (*input_dev).phys
            } else {
                c"".as_ptr() as *const u8
            },
        ) as i64
    }
}

static mut dev_attr_phys: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"phys".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1346>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1346_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1346_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1346_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1346_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1346_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_phys),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_uniq")]
extern "C" fn input_dev_show_uniq(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    unsafe {
        sysfs_emit(
            buf,
            c"%s\n".as_ptr() as *const u8,
            if !::slate_support::opaque_is_null((*input_dev).uniq) {
                (*input_dev).uniq
            } else {
                c"".as_ptr() as *const u8
            },
        ) as i64
    }
}

static mut dev_attr_uniq: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"uniq".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1347>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1347_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1347_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1347_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1347_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1347_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_uniq),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

fn input_print_modalias_bits(
    buf: *mut u8,
    size: i32,
    name: u8,
    bm: *const u64,
    min_bit: u32,
    max_bit: u32,
) -> i32 {
    let mut bit: i32 = min_bit as i32;
    let mut len: i32 = 0;
    let mut __v0: i32;
    let __UNIQUE_ID_x__525: i32 = size;
    let __UNIQUE_ID_y__526: i32 = 0;
    if __types_ok__2!(__UNIQUE_ID_x__525, __UNIQUE_ID_y__526) == 0 {
        unsafe { __compiletime_assert_527() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_x__525 > __UNIQUE_ID_y__526 {
        __UNIQUE_ID_x__525
    } else {
        __UNIQUE_ID_y__526
    };
    len = len
        .wrapping_add(
            unsafe {
                snprintf(buf, __v0 as u64, c"%c".as_ptr() as *const u8, name as i32)
            },
        );
    loop {
        bit = find_next_bit(bm, max_bit as u64, bit as u64) as i32;
        if (bit as u32) >= max_bit {
            break;
        }
        let mut __v1: i32;
        let __UNIQUE_ID_x__528: i32 = size.wrapping_sub(len);
        let __UNIQUE_ID_y__529: i32 = 0;
        if __types_ok__2!(__UNIQUE_ID_x__528, __UNIQUE_ID_y__529) == 0 {
            unsafe { __compiletime_assert_530() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = if __UNIQUE_ID_x__528 > __UNIQUE_ID_y__529 {
            __UNIQUE_ID_x__528
        } else {
            __UNIQUE_ID_y__529
        };
        len = len
            .wrapping_add(
                unsafe {
                    snprintf(
                        buf.wrapping_offset(len as isize),
                        __v1 as u64,
                        c"%X,".as_ptr() as *const u8,
                        bit,
                    )
                },
            );
        bit = bit.wrapping_add(1);
    }
    len
}

fn input_print_modalias_parts(
    buf: *mut u8,
    size: i32,
    full_len: i32,
    id: *const input_dev,
) -> i32 {
    let mut len: i32 = 0;
    let mut klen: i32 = 0;
    let mut remainder: i32 = 0;
    let mut space: i32 = 0;
    let mut __v0: i32;
    let __UNIQUE_ID_x__531: i32 = size;
    let __UNIQUE_ID_y__532: i32 = 0;
    if __types_ok__2!(__UNIQUE_ID_x__531, __UNIQUE_ID_y__532) == 0 {
        unsafe { __compiletime_assert_533() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_x__531 > __UNIQUE_ID_y__532 {
        __UNIQUE_ID_x__531
    } else {
        __UNIQUE_ID_y__532
    };
    len = unsafe {
        snprintf(
            buf,
            __v0 as u64,
            c"input:b%04Xv%04Xp%04Xe%04X-".as_ptr() as *const u8,
            (*id).id.bustype as i32,
            (*id).id.vendor as i32,
            (*id).id.product as i32,
            (*id).id.version as i32,
        )
    };
    len = len
        .wrapping_add(
            input_print_modalias_bits(
                buf.wrapping_offset(len as isize),
                size.wrapping_sub(len),
                b'e',
                unsafe { (*id).evbit.as_ptr() },
                0u32,
                EV_MAX as u32,
            ),
        );
    // Calculate the remaining space in the buffer making sure we
    // have place for the terminating 0.
    let mut __v1: i32;
    let __UNIQUE_ID_x__534: i32 = size.wrapping_sub(len.wrapping_add(1));
    let __UNIQUE_ID_y__535: i32 = 0;
    if __types_ok__2!(__UNIQUE_ID_x__534, __UNIQUE_ID_y__535) == 0 {
        unsafe { __compiletime_assert_536() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = if __UNIQUE_ID_x__534 > __UNIQUE_ID_y__535 {
        __UNIQUE_ID_x__534
    } else {
        __UNIQUE_ID_y__535
    };
    space = __v1;
    klen = input_print_modalias_bits(
        buf.wrapping_offset(len as isize),
        size.wrapping_sub(len),
        b'k',
        unsafe { (*id).keybit.as_ptr() },
        KEY_MIN_INTERESTING as u32,
        KEY_MAX as u32,
    );
    len = len.wrapping_add(klen);
    // If we have more data than we can fit in the buffer, check
    // if we can trim key data to fit in the rest. We will indicate
    // that key data is incomplete by adding "+" sign at the end, like
    // this: * "k1,2,3,45,+,".
    //
    // Note that we shortest key info (if present) is "k+," so we
    // can only try to trim if key data is longer than that.
    if full_len != 0 && size < full_len.wrapping_add(1) && klen > 3 {
        remainder = full_len.wrapping_sub(len);
        // We can only trim if we have space for the remainder
        // and also for at least "k+," which is 3 more characters.
        if remainder <= space.wrapping_sub(3) {
            // We are guaranteed to have 'k' in the buffer, so
            // we need at least 3 additional bytes for storing
            // "+," in addition to the remainder.
            let mut i: i32 = size
                .wrapping_sub(1)
                .wrapping_sub(remainder)
                .wrapping_sub(3);
            while i >= 0 {
                if (unsafe { *buf.wrapping_offset(i as isize) as i32 }) == (b'k' as i32)
                    || (unsafe { *buf.wrapping_offset(i as isize) as i32 })
                        == (b',' as i32) {
                    unsafe {
                        strcpy(
                            buf.wrapping_offset(i as isize).wrapping_offset(1 as isize),
                            c"+,".as_ptr() as *const u8,
                        )
                    };
                    len = i.wrapping_add(3); // Not counting '\0'
                    break;
                }
                i = i.wrapping_sub(1);
            }
        }
    }
    len = len
        .wrapping_add(
            input_print_modalias_bits(
                buf.wrapping_offset(len as isize),
                size.wrapping_sub(len),
                b'r',
                unsafe { (*id).relbit.as_ptr() },
                0u32,
                REL_MAX as u32,
            ),
        );
    len = len
        .wrapping_add(
            input_print_modalias_bits(
                buf.wrapping_offset(len as isize),
                size.wrapping_sub(len),
                b'a',
                unsafe { (*id).absbit.as_ptr() },
                0u32,
                ABS_MAX as u32,
            ),
        );
    len = len
        .wrapping_add(
            input_print_modalias_bits(
                buf.wrapping_offset(len as isize),
                size.wrapping_sub(len),
                b'm',
                unsafe { (*id).mscbit.as_ptr() },
                0u32,
                MSC_MAX as u32,
            ),
        );
    len = len
        .wrapping_add(
            input_print_modalias_bits(
                buf.wrapping_offset(len as isize),
                size.wrapping_sub(len),
                b'l',
                unsafe { (*id).ledbit.as_ptr() },
                0u32,
                LED_MAX as u32,
            ),
        );
    len = len
        .wrapping_add(
            input_print_modalias_bits(
                buf.wrapping_offset(len as isize),
                size.wrapping_sub(len),
                b's',
                unsafe { (*id).sndbit.as_ptr() },
                0u32,
                SND_MAX as u32,
            ),
        );
    len = len
        .wrapping_add(
            input_print_modalias_bits(
                buf.wrapping_offset(len as isize),
                size.wrapping_sub(len),
                b'f',
                unsafe { (*id).ffbit.as_ptr() },
                0u32,
                FF_MAX as u32,
            ),
        );
    len = len
        .wrapping_add(
            input_print_modalias_bits(
                buf.wrapping_offset(len as isize),
                size.wrapping_sub(len),
                b'w',
                unsafe { (*id).swbit.as_ptr() },
                0u32,
                SW_MAX as u32,
            ),
        );
    len
}

fn input_print_modalias(buf: *mut u8, size: i32, id: *const input_dev) -> i32 {
    let mut full_len: i32 = 0;
    // Printing is done in 2 passes: first one figures out total length
    // needed for the modalias string, second one will try to trim key
    // data in case when buffer is too small for the entire modalias.
    // If the buffer is too small regardless, it will fill as much as it
    // can (without trimming key data) into the buffer and leave it to
    // the caller to figure out what to do with the result.
    full_len = input_print_modalias_parts(core::ptr::null_mut::<u8>(), 0i32, 0i32, id);
    input_print_modalias_parts(buf, size, full_len, id)
}

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_modalias")]
extern "C" fn input_dev_show_modalias(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let id: *mut input_dev = to_input_dev!(dev);
    let mut len: i64 = 0;
    len = input_print_modalias(buf, PAGE_SIZE!() as i32, id as *const input_dev) as i64;
    if (len as u64) < PAGE_SIZE!().wrapping_sub(2) {
        len = len
            .wrapping_add(
                unsafe {
                    snprintf(
                        buf.wrapping_offset(len as isize),
                        PAGE_SIZE!().wrapping_sub(len as u64),
                        c"\n".as_ptr() as *const u8,
                    ) as i64
                },
            );
    }
    min_t__4!(i32, len, PAGE_SIZE!()) as i64
}

static mut dev_attr_modalias: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"modalias".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1463>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1463_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1463_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1463_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1463_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1463_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_modalias),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

fn input_print_bitmap(
    buf: *mut u8,
    buf_size: i32,
    bitmap: *const u64,
    max: i32,
    add_cr: i32,
) -> i32 {
    let mut i: i32 = 0;
    let mut len: i32 = 0;
    let mut skip_empty: bool = true;
    i = BITS_TO_LONGS!(max).wrapping_sub(1) as i32;
    while i >= 0 {
        let mut __v0: i32;
        let __UNIQUE_ID_x__541: i32 = buf_size.wrapping_sub(len);
        let __UNIQUE_ID_y__542: i32 = 0;
        if __types_ok__2!(__UNIQUE_ID_x__541, __UNIQUE_ID_y__542) == 0 {
            unsafe { __compiletime_assert_543() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__541 > __UNIQUE_ID_y__542 {
            __UNIQUE_ID_x__541
        } else {
            __UNIQUE_ID_y__542
        };
        len = len
            .wrapping_add(
                unsafe {
                    input_bits_to_string(
                        buf.wrapping_offset(len as isize),
                        __v0,
                        *bitmap.wrapping_offset(i as isize),
                        skip_empty,
                    )
                },
            );
        if len != 0 {
            skip_empty = false;
            if i > 0 {
                let mut __v1: i32;
                let __UNIQUE_ID_x__544: i32 = buf_size.wrapping_sub(len);
                let __UNIQUE_ID_y__545: i32 = 0;
                if __types_ok__2!(__UNIQUE_ID_x__544, __UNIQUE_ID_y__545) == 0 {
                    unsafe { __compiletime_assert_546() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v1 = if __UNIQUE_ID_x__544 > __UNIQUE_ID_y__545 {
                    __UNIQUE_ID_x__544
                } else {
                    __UNIQUE_ID_y__545
                };
                len = len
                    .wrapping_add(
                        unsafe {
                            snprintf(
                                buf.wrapping_offset(len as isize),
                                __v1 as u64,
                                c" ".as_ptr() as *const u8,
                            )
                        },
                    );
            }
        }
        i = i.wrapping_sub(1);
    }
    // If no output was produced print a single 0.
    if len == 0 {
        len = unsafe {
            snprintf(buf, buf_size as u64, c"%d".as_ptr() as *const u8, 0i32)
        };
    }
    if add_cr != 0 {
        let mut __v3: i32;
        let __UNIQUE_ID_x__547: i32 = buf_size.wrapping_sub(len);
        let __UNIQUE_ID_y__548: i32 = 0;
        if __types_ok__2!(__UNIQUE_ID_x__547, __UNIQUE_ID_y__548) == 0 {
            unsafe { __compiletime_assert_549() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = if __UNIQUE_ID_x__547 > __UNIQUE_ID_y__548 {
            __UNIQUE_ID_x__547
        } else {
            __UNIQUE_ID_y__548
        };
        len = len
            .wrapping_add(
                unsafe {
                    snprintf(
                        buf.wrapping_offset(len as isize),
                        __v3 as u64,
                        c"\n".as_ptr() as *const u8,
                    )
                },
            );
    }
    len
}

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_properties")]
extern "C" fn input_dev_show_properties(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let len: i32 = input_print_bitmap(
        buf,
        PAGE_SIZE!() as i32,
        unsafe { (*input_dev).propbit.as_mut_ptr() as *const u64 },
        INPUT_PROP_MAX,
        1i32,
    );
    min_t!(i32, len, PAGE_SIZE!()) as i64
}

static mut dev_attr_properties: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"properties".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1477>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1477_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1477_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1477_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1477_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1477_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_properties),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.inhibited_show")]
extern "C" fn inhibited_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    unsafe {
        sysfs_emit(buf, c"%d\n".as_ptr() as *const u8, (*input_dev).inhibited as i32)
            as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.input.inhibited_store")]
extern "C" fn inhibited_store(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    len: u64,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let mut rv: i64 = 0;
    let mut inhibited: bool = false;
    if (unsafe { kstrtobool(buf, core::ptr::addr_of_mut!(inhibited)) }) != 0 {
        return EINVAL.wrapping_neg() as i64;
    }
    if inhibited {
        rv = input_inhibit_device(input_dev) as i64;
    } else {
        rv = input_uninhibit_device(input_dev) as i64;
    }
    if rv != 0 {
        return rv;
    }
    len as i64
}

static mut dev_attr_inhibited: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"inhibited".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1513>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1513_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1513_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1513_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1513_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1513_6>() as i32)
            .wrapping_add(0o644i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(inhibited_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(inhibited_store),
    },
};

static mut input_dev_attrs: __SlateAlign16<[*mut attribute; 7]> = __SlateAlign16(
    unsafe {
        [
            core::ptr::addr_of_mut!(dev_attr_name.attr),
            core::ptr::addr_of_mut!(dev_attr_phys.attr),
            core::ptr::addr_of_mut!(dev_attr_uniq.attr),
            core::ptr::addr_of_mut!(dev_attr_modalias.attr),
            core::ptr::addr_of_mut!(dev_attr_properties.attr),
            core::ptr::addr_of_mut!(dev_attr_inhibited.attr),
            core::ptr::null_mut::<attribute>(),
        ]
    },
);

static input_dev_attr_group: __SlateConst<attribute_group> = __SlateConst(
    {
        let mut __t0: attribute_group = unsafe { core::mem::zeroed() };
        __t0.__slate_anon_4 = __SlateRecord_sysfs_h_118 {
            attrs: unsafe {
                core::ptr::addr_of_mut!(input_dev_attrs.0) as *mut *mut attribute
            },
        };
        __t0
    },
);

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_id_bustype")]
extern "C" fn input_dev_show_id_bustype(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    unsafe {
        sysfs_emit(buf, c"%04x\n".as_ptr() as *const u8, (*input_dev).id.bustype as i32)
            as i64
    }
}

static mut dev_attr_bustype: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"bustype".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1539>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1539_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1539_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1539_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1539_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1539_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_id_bustype),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_id_vendor")]
extern "C" fn input_dev_show_id_vendor(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    unsafe {
        sysfs_emit(buf, c"%04x\n".as_ptr() as *const u8, (*input_dev).id.vendor as i32)
            as i64
    }
}

static mut dev_attr_vendor: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"vendor".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1540>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1540_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1540_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1540_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1540_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1540_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_id_vendor),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_id_product")]
extern "C" fn input_dev_show_id_product(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    unsafe {
        sysfs_emit(buf, c"%04x\n".as_ptr() as *const u8, (*input_dev).id.product as i32)
            as i64
    }
}

static mut dev_attr_product: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"product".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1541>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1541_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1541_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1541_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1541_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1541_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_id_product),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_id_version")]
extern "C" fn input_dev_show_id_version(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    unsafe {
        sysfs_emit(buf, c"%04x\n".as_ptr() as *const u8, (*input_dev).id.version as i32)
            as i64
    }
}

static mut dev_attr_version: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"version".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1542>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1542_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1542_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1542_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1542_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1542_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_id_version),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut input_dev_id_attrs: __SlateAlign16<[*mut attribute; 5]> = __SlateAlign16(
    unsafe {
        [
            core::ptr::addr_of_mut!(dev_attr_bustype.attr),
            core::ptr::addr_of_mut!(dev_attr_vendor.attr),
            core::ptr::addr_of_mut!(dev_attr_product.attr),
            core::ptr::addr_of_mut!(dev_attr_version.attr),
            core::ptr::null_mut::<attribute>(),
        ]
    },
);

static input_dev_id_attr_group: __SlateConst<attribute_group> = __SlateConst(
    {
        let mut __t0: attribute_group = unsafe { core::mem::zeroed() };
        __t0.name = c"id".as_ptr() as *const u8;
        __t0.__slate_anon_4 = __SlateRecord_sysfs_h_118 {
            attrs: unsafe {
                core::ptr::addr_of_mut!(input_dev_id_attrs.0) as *mut *mut attribute
            },
        };
        __t0
    },
);

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_cap_ev")]
extern "C" fn input_dev_show_cap_ev(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let len: i32 = input_print_bitmap(
        buf,
        (_AC!() << 12i32) as i32,
        unsafe { (*input_dev).evbit.as_mut_ptr() as *const u64 },
        EV_MAX,
        1i32,
    );
    min_t!(i32, len, _AC!() << 12i32) as i64
}

static mut dev_attr_ev: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"ev".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1599>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1599_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1599_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1599_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1599_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1599_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_cap_ev),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_cap_key")]
extern "C" fn input_dev_show_cap_key(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let len: i32 = input_print_bitmap(
        buf,
        (_AC!() << 12i32) as i32,
        unsafe { (*input_dev).keybit.as_mut_ptr() as *const u64 },
        KEY_MAX,
        1i32,
    );
    min_t!(i32, len, _AC!() << 12i32) as i64
}

static mut dev_attr_key: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"key".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1600>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1600_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1600_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1600_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1600_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1600_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_cap_key),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_cap_rel")]
extern "C" fn input_dev_show_cap_rel(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let len: i32 = input_print_bitmap(
        buf,
        (_AC!() << 12i32) as i32,
        unsafe { (*input_dev).relbit.as_mut_ptr() as *const u64 },
        REL_MAX,
        1i32,
    );
    min_t!(i32, len, _AC!() << 12i32) as i64
}

static mut dev_attr_rel: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"rel".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1601>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1601_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1601_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1601_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1601_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1601_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_cap_rel),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_cap_abs")]
extern "C" fn input_dev_show_cap_abs(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let len: i32 = input_print_bitmap(
        buf,
        (_AC!() << 12i32) as i32,
        unsafe { (*input_dev).absbit.as_mut_ptr() as *const u64 },
        ABS_MAX,
        1i32,
    );
    min_t!(i32, len, _AC!() << 12i32) as i64
}

static mut dev_attr_abs: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"abs".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1602>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1602_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1602_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1602_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1602_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1602_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_cap_abs),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_cap_msc")]
extern "C" fn input_dev_show_cap_msc(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let len: i32 = input_print_bitmap(
        buf,
        (_AC!() << 12i32) as i32,
        unsafe { (*input_dev).mscbit.as_mut_ptr() as *const u64 },
        MSC_MAX,
        1i32,
    );
    min_t!(i32, len, _AC!() << 12i32) as i64
}

static mut dev_attr_msc: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"msc".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1603>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1603_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1603_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1603_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1603_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1603_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_cap_msc),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_cap_led")]
extern "C" fn input_dev_show_cap_led(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let len: i32 = input_print_bitmap(
        buf,
        (_AC!() << 12i32) as i32,
        unsafe { (*input_dev).ledbit.as_mut_ptr() as *const u64 },
        LED_MAX,
        1i32,
    );
    min_t!(i32, len, _AC!() << 12i32) as i64
}

static mut dev_attr_led: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"led".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1604>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1604_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1604_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1604_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1604_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1604_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_cap_led),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_cap_snd")]
extern "C" fn input_dev_show_cap_snd(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let len: i32 = input_print_bitmap(
        buf,
        (_AC!() << 12i32) as i32,
        unsafe { (*input_dev).sndbit.as_mut_ptr() as *const u64 },
        SND_MAX,
        1i32,
    );
    min_t!(i32, len, _AC!() << 12i32) as i64
}

static mut dev_attr_snd: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"snd".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1605>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1605_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1605_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1605_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1605_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1605_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_cap_snd),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_cap_ff")]
extern "C" fn input_dev_show_cap_ff(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let len: i32 = input_print_bitmap(
        buf,
        (_AC!() << 12i32) as i32,
        unsafe { (*input_dev).ffbit.as_mut_ptr() as *const u64 },
        FF_MAX,
        1i32,
    );
    min_t!(i32, len, _AC!() << 12i32) as i64
}

static mut dev_attr_ff: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"ff".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1606>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1606_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1606_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1606_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1606_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1606_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_cap_ff),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_show_cap_sw")]
extern "C" fn input_dev_show_cap_sw(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let len: i32 = input_print_bitmap(
        buf,
        (_AC!() << 12i32) as i32,
        unsafe { (*input_dev).swbit.as_mut_ptr() as *const u64 },
        SW_MAX,
        1i32,
    );
    min_t!(i32, len, _AC!() << 12i32) as i64
}

static mut dev_attr_sw: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"sw".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_input_c_1607>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1607_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1607_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1607_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1607_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_input_c_1607_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(input_dev_show_cap_sw),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut input_dev_caps_attrs: __SlateAlign16<[*mut attribute; 10]> = __SlateAlign16(
    unsafe {
        [
            core::ptr::addr_of_mut!(dev_attr_ev.attr),
            core::ptr::addr_of_mut!(dev_attr_key.attr),
            core::ptr::addr_of_mut!(dev_attr_rel.attr),
            core::ptr::addr_of_mut!(dev_attr_abs.attr),
            core::ptr::addr_of_mut!(dev_attr_msc.attr),
            core::ptr::addr_of_mut!(dev_attr_led.attr),
            core::ptr::addr_of_mut!(dev_attr_snd.attr),
            core::ptr::addr_of_mut!(dev_attr_ff.attr),
            core::ptr::addr_of_mut!(dev_attr_sw.attr),
            core::ptr::null_mut::<attribute>(),
        ]
    },
);

static input_dev_caps_attr_group: __SlateConst<attribute_group> = __SlateConst(
    {
        let mut __t0: attribute_group = unsafe { core::mem::zeroed() };
        __t0.name = c"capabilities".as_ptr() as *const u8;
        __t0.__slate_anon_4 = __SlateRecord_sysfs_h_118 {
            attrs: unsafe {
                core::ptr::addr_of_mut!(input_dev_caps_attrs.0) as *mut *mut attribute
            },
        };
        __t0
    },
);

static mut input_dev_attr_groups: __SlateAlign16<[*const attribute_group; 5]> = __SlateAlign16(
    [
        core::ptr::addr_of!(input_dev_attr_group.0),
        core::ptr::addr_of!(input_dev_id_attr_group.0),
        core::ptr::addr_of!(input_dev_caps_attr_group.0),
        core::ptr::addr_of_mut!(input_poller_attribute_group) as *const attribute_group,
        core::ptr::null::<attribute_group>(),
    ],
);

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_release")]
extern "C" fn input_dev_release(device: *mut device) {
    let dev: *mut input_dev = to_input_dev!(device);
    unsafe { input_ff_destroy(dev) };
    unsafe { input_mt_destroy_slots(dev) };
    unsafe { kfree((*dev).poller as *const ()) };
    unsafe { kfree((*dev).absinfo as *const ()) };
    unsafe { kfree((*dev).vals as *const ()) };
    unsafe { kfree(dev as *const ()) };
    unsafe { module_put(core::ptr::null_mut::<module>()) };
}

/// Input uevent interface - loading event handlers based on
/// device bitfields.
fn input_add_uevent_bm_var(
    env: *mut kobj_uevent_env,
    name: *const u8,
    bitmap: *const u64,
    max: i32,
) -> i32 {
    let mut len: i32 = 0;
    if (unsafe { add_uevent_var(env, c"%s".as_ptr() as *const u8, name) }) != 0 {
        return ENOMEM.wrapping_neg();
    }
    len = input_print_bitmap(
        unsafe {
            (*env).buf
                .as_mut_ptr()
                .wrapping_offset((*env).buflen.wrapping_sub(1) as isize)
        },
        (core::mem::size_of::<[u8; 2048]>() as u64)
            .wrapping_sub(unsafe { (*env).buflen as u64 }) as i32,
        bitmap,
        max,
        0i32,
    );
    if (len as u64)
        >= (core::mem::size_of::<[u8; 2048]>() as u64)
            .wrapping_sub(unsafe { (*env).buflen as u64 }) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*env).buflen = (*env).buflen.wrapping_add(len);
    }
    0
}

fn input_add_uevent_modalias_var(
    env: *mut kobj_uevent_env,
    dev: *const input_dev,
) -> i32 {
    let mut len: i32 = 0;
    if (unsafe { add_uevent_var(env, c"MODALIAS=".as_ptr() as *const u8) }) != 0 {
        return ENOMEM.wrapping_neg();
    }
    len = input_print_modalias(
        unsafe {
            (*env).buf
                .as_mut_ptr()
                .wrapping_offset((*env).buflen.wrapping_sub(1) as isize)
        },
        (core::mem::size_of::<[u8; 2048]>() as i32)
            .wrapping_sub(unsafe { (*env).buflen })
            .wrapping_sub(UEVENT_ENV_EXTRA_LEN),
        dev,
    );
    if len
        >= (core::mem::size_of::<[u8; 2048]>() as i32)
            .wrapping_sub(unsafe { (*env).buflen })
            .wrapping_sub(UEVENT_ENV_EXTRA_LEN) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*env).buflen = (*env).buflen.wrapping_add(len);
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_uevent")]
extern "C" fn input_dev_uevent(
    device: *const device,
    mut env: *mut kobj_uevent_env,
) -> i32 {
    let dev: *const input_dev = to_input_dev!(device) as *const input_dev;
    unsafe {
        INPUT_ADD_HOTPLUG_VAR!(
            c"PRODUCT=%x/%x/%x/%x".as_ptr() as *mut u8,
            env,
            (*dev).id.bustype as i32,
            (*dev).id.vendor as i32,
            (*dev).id.product as i32,
            (*dev).id.version as i32
        );
    }
    if !::slate_support::opaque_is_null(unsafe { (*dev).name }) {
        unsafe {
            INPUT_ADD_HOTPLUG_VAR!(c"NAME=\"%s\"".as_ptr() as *mut u8, env, (*dev).name);
        }
    }
    if !::slate_support::opaque_is_null(unsafe { (*dev).phys }) {
        unsafe {
            INPUT_ADD_HOTPLUG_VAR!(c"PHYS=\"%s\"".as_ptr() as *mut u8, env, (*dev).phys);
        }
    }
    if !::slate_support::opaque_is_null(unsafe { (*dev).uniq }) {
        unsafe {
            INPUT_ADD_HOTPLUG_VAR!(c"UNIQ=\"%s\"".as_ptr() as *mut u8, env, (*dev).uniq);
        }
    }
    unsafe {
        INPUT_ADD_HOTPLUG_BM_VAR!(
            c"PROP=".as_ptr() as *mut u8,
            (*dev).propbit.as_ptr(),
            INPUT_PROP_MAX,
            env
        );
        INPUT_ADD_HOTPLUG_BM_VAR!(
            c"EV=".as_ptr() as *mut u8,
            (*dev).evbit.as_ptr(),
            EV_MAX,
            env
        );
    }
    if (unsafe { test_bit__5!(0x01i32, (*dev).evbit.as_ptr()) }) != 0 {
        unsafe {
            INPUT_ADD_HOTPLUG_BM_VAR!(
                c"KEY=".as_ptr() as *mut u8,
                (*dev).keybit.as_ptr(),
                KEY_MAX,
                env
            );
        }
    }
    if (unsafe { test_bit__5!(0x02i32, (*dev).evbit.as_ptr()) }) != 0 {
        unsafe {
            INPUT_ADD_HOTPLUG_BM_VAR!(
                c"REL=".as_ptr() as *mut u8,
                (*dev).relbit.as_ptr(),
                REL_MAX,
                env
            );
        }
    }
    if (unsafe { test_bit__5!(0x03i32, (*dev).evbit.as_ptr()) }) != 0 {
        unsafe {
            INPUT_ADD_HOTPLUG_BM_VAR!(
                c"ABS=".as_ptr() as *mut u8,
                (*dev).absbit.as_ptr(),
                ABS_MAX,
                env
            );
        }
    }
    if (unsafe { test_bit__5!(0x04i32, (*dev).evbit.as_ptr()) }) != 0 {
        unsafe {
            INPUT_ADD_HOTPLUG_BM_VAR!(
                c"MSC=".as_ptr() as *mut u8,
                (*dev).mscbit.as_ptr(),
                MSC_MAX,
                env
            );
        }
    }
    if (unsafe { test_bit__5!(0x11i32, (*dev).evbit.as_ptr()) }) != 0 {
        unsafe {
            INPUT_ADD_HOTPLUG_BM_VAR!(
                c"LED=".as_ptr() as *mut u8,
                (*dev).ledbit.as_ptr(),
                LED_MAX,
                env
            );
        }
    }
    if (unsafe { test_bit__5!(0x12i32, (*dev).evbit.as_ptr()) }) != 0 {
        unsafe {
            INPUT_ADD_HOTPLUG_BM_VAR!(
                c"SND=".as_ptr() as *mut u8,
                (*dev).sndbit.as_ptr(),
                SND_MAX,
                env
            );
        }
    }
    if (unsafe { test_bit__5!(0x15i32, (*dev).evbit.as_ptr()) }) != 0 {
        unsafe {
            INPUT_ADD_HOTPLUG_BM_VAR!(
                c"FF=".as_ptr() as *mut u8,
                (*dev).ffbit.as_ptr(),
                FF_MAX,
                env
            );
        }
    }
    if (unsafe { test_bit__5!(0x05i32, (*dev).evbit.as_ptr()) }) != 0 {
        unsafe {
            INPUT_ADD_HOTPLUG_BM_VAR!(
                c"SW=".as_ptr() as *mut u8,
                (*dev).swbit.as_ptr(),
                SW_MAX,
                env
            );
        }
    }
    INPUT_ADD_HOTPLUG_MODALIAS_VAR!(dev, env);
    0
}

/// input_reset_device() - reset/restore the state of input device
/// @dev: input device whose state needs to be reset
///
/// This function tries to reset the state of an opened input device and
/// bring internal state and state if the hardware in sync with each other.
/// We mark all keys as released, restore LED state, repeat rate, etc.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_reset_device")]
extern "C" fn input_reset_device(dev: *mut input_dev) {
    let mut __UNIQUE_ID_guard_568: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_568) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_569: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*dev).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_569)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __UNIQUE_ID_guard_570: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
    );
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_570) as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_2 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_571: *mut __SlateRecord_spinlock_h_642 = unsafe {
        ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_642
    };
    let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_571)
        as *mut _;
    let __slate_cleanup_3 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_3 as *mut _),
    );
    input_dev_toggle(dev, true);
    if input_dev_release_keys(dev) {
        input_handle_event(dev, EV_SYN as u32, SYN_REPORT as u32, 1i32);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_reset_device_572: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev)>, *mut ()>(
        Some(input_reset_device),
    )
};

fn input_inhibit_device(dev: *mut input_dev) -> i32 {
    let mut __UNIQUE_ID_guard_573: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_573) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_574: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*dev).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_574)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    if unsafe { (*dev).going_away } {
        return ENODEV.wrapping_neg();
    }
    if unsafe { (*dev).inhibited } {
        return 0;
    }
    if (unsafe { (*dev).users }) != 0 {
        if !::slate_support::opaque_is_null(unsafe { (*dev).poller }) {
            unsafe { input_dev_poller_stop((*dev).poller) };
        }
        {
            let mut scope: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
                unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
            );
            let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(scope) as *mut _;
            let __slate_cleanup_2 = ::slate_support::Guard(
                &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_2 as *mut _),
            );
            let mut __UNIQUE_ID_unlock_576: *mut __SlateRecord_spinlock_h_620 = unsafe {
                ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
                    as *mut __SlateRecord_spinlock_h_620
            };
            let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_576)
                as *mut _;
            let __slate_cleanup_3 = ::slate_support::Guard(
                &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_3 as *mut _),
            );
            while !::slate_support::opaque_is_null(class_spinlock_irq_lock_ptr(&scope))
                || !__is_cond_ptr__2!() {
                if false {
                    break;
                } else {
                    input_dev_toggle(dev, false);
                    unsafe {
                        (*dev).ready = false;
                    }
                }
                break;
            }
        }
        if (unsafe { (*dev).close }) != None {
            unsafe { (*dev).close.unwrap()(dev) };
        }
    }
    {
        let mut scope: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
        );
        let __slate_cleanup_ptr_5 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_5 = ::slate_support::Guard(
            &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_5 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_578: *mut __SlateRecord_spinlock_h_620 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
                as *mut __SlateRecord_spinlock_h_620
        };
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_578)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_6 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_spinlock_irq_lock_ptr(&scope))
            || !__is_cond_ptr__2!() {
            if false {
                break;
            } else {
                unsafe { input_mt_release_slots(dev) };
                input_dev_release_keys(dev);
                input_handle_event(dev, EV_SYN as u32, SYN_REPORT as u32, 1i32);
                unsafe {
                    (*dev).inhibited = true;
                }
            }
            break;
        }
    }
    0
}

fn input_uninhibit_device(dev: *mut input_dev) -> i32 {
    let mut handle: *mut input_handle = core::ptr::null_mut();
    let mut error: i32 = 0;
    let mut __UNIQUE_ID_guard_579: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_579) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_580: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*dev).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_580)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    if unsafe { (*dev).going_away } {
        return ENODEV.wrapping_neg();
    }
    if !unsafe { (*dev).inhibited } {
        return 0;
    }
    unsafe {
        (*dev).inhibited = false;
    }
    if (unsafe { (*dev).users }) != 0 {
        if (unsafe { (*dev).open }) != None {
            error = unsafe { (*dev).open.unwrap()(dev) };
            if error != 0 {
                unsafe {
                    (*dev).inhibited = true;
                }
                return error;
            }
        }
        let mut scope: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
        );
        let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_2 = ::slate_support::Guard(
            &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_2 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_582: *mut __SlateRecord_spinlock_h_620 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
                as *mut __SlateRecord_spinlock_h_620
        };
        let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_582)
            as *mut _;
        let __slate_cleanup_3 = ::slate_support::Guard(
            &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_3 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_spinlock_irq_lock_ptr(&scope))
            || !__is_cond_ptr__2!() {
            if false {
                break;
            } else {
                unsafe {
                    (*dev).ready = true;
                }
            }
            break;
        }
    }
    {
        let mut scope: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
        );
        let __slate_cleanup_ptr_5 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_5 = ::slate_support::Guard(
            &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_5 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_584: *mut __SlateRecord_spinlock_h_620 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
                as *mut __SlateRecord_spinlock_h_620
        };
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_584)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_6 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_spinlock_irq_lock_ptr(&scope))
            || !__is_cond_ptr__2!() {
            if false {
                break;
            } else {
                input_dev_toggle(dev, true);
            }
            break;
        }
    }
    if (unsafe { (*dev).users }) != 0
        && !::slate_support::opaque_is_null(unsafe { (*dev).poller }) {
        unsafe { input_dev_poller_start((*dev).poller) };
    }
    handle = unsafe { list_first_entry__14!(core::ptr::addr_of_mut!((*dev).h_list)) };
    while (unsafe {
        list_entry_is_head!(handle, core::ptr::addr_of_mut!((*dev).h_list), d_node)
    }) == 0 {
        if (unsafe { (*handle).open }) != 0
            && (unsafe { (*(*handle).handler).start }) != None {
            unsafe { (*(*handle).handler).start.unwrap()(handle) };
        }
        handle = list_next_entry__13!(handle, d_node);
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_suspend")]
extern "C" fn input_dev_suspend(dev: *mut device) -> i32 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let mut __UNIQUE_ID_guard_585: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
        unsafe { core::ptr::addr_of_mut!((*input_dev).event_lock) },
    );
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_585) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_586: *mut __SlateRecord_spinlock_h_620 = unsafe {
        ((core::ptr::addr_of_mut!((*input_dev).event_lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_620
    };
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_586)
        as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_2 as *mut _),
    );
    // Keys that are pressed now are unlikely to be
    // still pressed when we resume.
    if input_dev_release_keys(input_dev) {
        input_handle_event(input_dev, EV_SYN as u32, SYN_REPORT as u32, 1i32);
    }
    // Turn off LEDs and sounds, if any are active.
    input_dev_toggle(input_dev, false);
    0
}

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_resume")]
extern "C" fn input_dev_resume(dev: *mut device) -> i32 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let mut __UNIQUE_ID_guard_587: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
        unsafe { core::ptr::addr_of_mut!((*input_dev).event_lock) },
    );
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_587) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_588: *mut __SlateRecord_spinlock_h_620 = unsafe {
        ((core::ptr::addr_of_mut!((*input_dev).event_lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_620
    };
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_588)
        as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_2 as *mut _),
    );
    // Restore state of LEDs and sounds, if any were active.
    input_dev_toggle(input_dev, true);
    0
}

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_freeze")]
extern "C" fn input_dev_freeze(dev: *mut device) -> i32 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let mut __UNIQUE_ID_guard_589: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
        unsafe { core::ptr::addr_of_mut!((*input_dev).event_lock) },
    );
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_589) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_590: *mut __SlateRecord_spinlock_h_620 = unsafe {
        ((core::ptr::addr_of_mut!((*input_dev).event_lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_620
    };
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_590)
        as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_2 as *mut _),
    );
    // Keys that are pressed now are unlikely to be
    // still pressed when we resume.
    if input_dev_release_keys(input_dev) {
        input_handle_event(input_dev, EV_SYN as u32, SYN_REPORT as u32, 1i32);
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.input.input_dev_poweroff")]
extern "C" fn input_dev_poweroff(dev: *mut device) -> i32 {
    let input_dev: *mut input_dev = to_input_dev!(dev);
    let mut __UNIQUE_ID_guard_591: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
        unsafe { core::ptr::addr_of_mut!((*input_dev).event_lock) },
    );
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_591) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_592: *mut __SlateRecord_spinlock_h_620 = unsafe {
        ((core::ptr::addr_of_mut!((*input_dev).event_lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_620
    };
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_592)
        as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_2 as *mut _),
    );
    // Turn off LEDs and sounds, if any are active.
    input_dev_toggle(input_dev, false);
    0
}

static input_dev_pm_ops: __SlateConst<dev_pm_ops> = __SlateConst(
    dev_pm_ops {
        suspend: Some(input_dev_suspend),
        resume: Some(input_dev_resume),
        freeze: Some(input_dev_freeze),
        poweroff: Some(input_dev_poweroff),
        restore: Some(input_dev_resume),
        ..dev_pm_ops::ZERO
    },
);

static input_dev_type: __SlateConst<device_type> = __SlateConst(
    device_type {
        groups: unsafe {
            core::ptr::addr_of_mut!(input_dev_attr_groups.0)
                as *mut *const attribute_group
        },
        uevent: Some(input_dev_uevent),
        release: Some(input_dev_release),
        pm: core::ptr::addr_of!(input_dev_pm_ops.0),
        ..device_type::ZERO
    },
);

#[unsafe(link_section = ".text.slate_distinct.input.input_devnode")]
extern "C" fn input_devnode(dev: *const device, mode: *mut u16) -> *mut u8 {
    unsafe { kasprintf(GFP_KERNEL!(), c"input/%s".as_ptr() as *const u8, dev_name(dev)) }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_class_593: *mut () = core::ptr::addr_of!(input_class.0)
    as *mut ();

/// input_allocate_device - allocate memory for new input device
///
/// Returns prepared struct input_dev or %NULL.
///
/// NOTE: Use input_free_device() to free devices that have not been
/// registered; input_unregister_device() should be used for already
/// registered devices.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_allocate_device")]
extern "C" fn input_allocate_device() -> *mut input_dev {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_8: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_9: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_10: spinlock = unsafe { core::mem::zeroed() };
    let mut dev: *mut input_dev = core::ptr::null_mut();
    let mut __v0: *mut input_dev;
    let __obj_size: u64 = size_mul(core::mem::size_of::<input_dev>() as u64, 1u64);
    let mut __v1: *mut ();
    let mut __v2: *mut ();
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
                    __slate_compound_3 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_3)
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
                    __slate_compound_4 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_4)
                }
            },
        );
    }
    __v2 = _res;
    __v1 = __v2;
    __v0 = __v1 as *mut input_dev;
    dev = __v0;
    if ::slate_support::opaque_is_null(dev) {
        return core::ptr::null_mut::<input_dev>();
    }
    // Start with space for SYN_REPORT + 7 EV_KEY/EV_MSC events + 2 spare,
    // see input_estimate_events_per_packet(). We will tune the number
    // when we register the device.
    unsafe {
        (*dev).max_vals = 10;
    }
    let mut __v5: *mut input_value;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<input_value>() as u64,
        unsafe { (*dev).max_vals as u64 },
    );
    let mut __v6: *mut ();
    let mut __v7: *mut ();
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
                    __slate_compound_8 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_8)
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
                    __slate_compound_9 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_9)
                }
            },
        );
    }
    __v7 = _res;
    __v6 = __v7;
    __v5 = __v6 as *mut input_value;
    unsafe {
        (*dev).vals = __v5;
    }
    if ::slate_support::opaque_is_null(unsafe { (*dev).vals }) {
        unsafe { kfree(dev as *const ()) };
        return core::ptr::null_mut::<input_dev>();
    }
    __mutex_init(
        unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
        c"&dev->mutex".as_ptr() as *const u8,
        core::ptr::addr_of_mut!(__key),
    );
    spinlock_check(unsafe { core::ptr::addr_of_mut!((*dev).event_lock) });
    unsafe {
        *core::ptr::addr_of_mut!((*dev).event_lock) = *{
            __slate_compound_10 = spinlock {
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
            core::ptr::addr_of_mut!(__slate_compound_10)
        };
        timer_setup__2!(core::ptr::addr_of_mut!((*dev).timer), 0i32);
    }
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*dev).h_list) });
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*dev).node) });
    unsafe {
        (*dev).dev.r#type = core::ptr::addr_of!(input_dev_type.0);
        (*dev).dev.class = core::ptr::addr_of!(input_class.0);
    }
    unsafe { device_initialize(core::ptr::addr_of_mut!((*dev).dev)) };
    // From this point on we can no longer simply "kfree(dev)", we need
    // to use input_free_device() so that device core properly frees its
    // resources associated with the input device.
    unsafe {
        dev_set_name(
            core::ptr::addr_of_mut!((*dev).dev),
            c"input%lu".as_ptr() as *const u8,
            atomic_inc_return(core::ptr::addr_of_mut!(input_no)) as u64,
        )
    };
    unsafe { __module_get(core::ptr::null_mut::<module>()) };
    dev
}

static mut input_no: __SlateRecord_types_h_188 = __SlateRecord_types_h_188 {
    counter: -1i32,
};

static mut __key: lock_class_key = lock_class_key::ZERO;

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_allocate_device_594: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> *mut input_dev>, *mut ()>(
        Some(input_allocate_device),
    )
};

#[repr(C)]
#[derive(Clone, Copy)]
struct input_devres {
    input: *mut input_dev,
}

#[unsafe(link_section = ".text.slate_distinct.input.devm_input_device_match")]
extern "C" fn devm_input_device_match(
    dev: *mut device,
    res: *mut (),
    data: *mut (),
) -> i32 {
    let devres: *mut input_devres = res as *mut input_devres;
    ((unsafe { (*devres).input }) == (data as *mut input_dev)) as i32
}

#[unsafe(link_section = ".text.slate_distinct.input.devm_input_device_release")]
extern "C" fn devm_input_device_release(dev: *mut device, res: *mut ()) {
    let devres: *mut input_devres = res as *mut input_devres;
    let input: *mut input_dev = unsafe { (*devres).input };
    dev_dbg!(
        dev,
        c"%s: dropping reference to %s\n".as_ptr() as *mut u8,
        c"devm_input_device_release".as_ptr() as *mut u8,
        dev_name(unsafe { core::ptr::addr_of_mut!((*input).dev) as *const device })
    );
    input_put_device(input);
}

/// devm_input_allocate_device - allocate managed input device
/// @dev: device owning the input device being created
///
/// Returns prepared struct input_dev or %NULL.
///
/// Managed input devices do not need to be explicitly unregistered or
/// freed as it will be done automatically when owner device unbinds from
/// its driver (or binding fails). Once managed input device is allocated,
/// it is ready to be set up and registered in the same fashion as regular
/// input device. There are no special devm_input_device_[un]register()
/// variants, regular ones work with both managed and unmanaged devices,
/// should you need them. In most cases however, managed input device need
/// not be explicitly unregistered or freed.
///
/// NOTE: the owner device is set up as parent of input device and users
/// should not override it.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.devm_input_allocate_device")]
extern "C" fn devm_input_allocate_device(dev: *mut device) -> *mut input_dev {
    let mut input: *mut input_dev = core::ptr::null_mut();
    let mut devres: *mut input_devres = core::ptr::null_mut();
    devres = devres_alloc__6!(
        Some(devm_input_device_release),
        core::mem::size_of::<input_devres>() as u64,
        GFP_KERNEL!()
    ) as *mut input_devres;
    if ::slate_support::opaque_is_null(devres) {
        return core::ptr::null_mut::<input_dev>();
    }
    input = input_allocate_device();
    if ::slate_support::opaque_is_null(input) {
        unsafe { devres_free(devres as *mut ()) };
        return core::ptr::null_mut::<input_dev>();
    }
    unsafe {
        (*input).dev.parent = dev;
        (*input).devres_managed = true;
        (*devres).input = input;
    }
    unsafe { devres_add(dev, devres as *mut ()) };
    input
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_devm_input_allocate_device_595: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut device) -> *mut input_dev>, *mut ()>(
        Some(devm_input_allocate_device),
    )
};

/// input_free_device - free memory occupied by input_dev structure
/// @dev: input device to free
///
/// This function should only be used if input_register_device()
/// was not called yet or if it failed. Once device was registered
/// use input_unregister_device() and memory will be freed once last
/// reference to the device is dropped.
///
/// Device should be allocated by input_allocate_device().
///
/// NOTE: If there are references to the input device then memory
/// will not be freed until last reference is dropped.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_free_device")]
extern "C" fn input_free_device(dev: *mut input_dev) {
    if !::slate_support::opaque_is_null(dev) {
        if unsafe { (*dev).devres_managed } {
            let __ret_warn_on: i32 = ((unsafe {
                devres_destroy(
                    (*dev).dev.parent,
                    Some(devm_input_device_release),
                    Some(devm_input_device_match),
                    dev as *mut (),
                )
            }) != 0) as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                unsafe {
                    core::arch::asm!(
                        "596: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 596b - ., 3; .popsection\n# {0}",
                        const 596i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_input_free_device_0,
                        sym __slate_asm_string_input_free_device_1,
                        const 2086i32,
                        const 2305i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "597: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 597b - ., 4; .popsection\n# {0}",
                        const 597i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            (__ret_warn_on != 0) as i64;
        }
        input_put_device(dev);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_free_device_598: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev)>, *mut ()>(
        Some(input_free_device),
    )
};

/// input_set_timestamp - set timestamp for input events
/// @dev: input device to set timestamp for
/// @timestamp: the time at which the event has occurred
///   in CLOCK_MONOTONIC
///
/// This function is intended to provide to the input system a more
/// accurate time of when an event actually occurred. The driver should
/// call this function as soon as a timestamp is acquired ensuring
/// clock conversions in input_set_timestamp are done correctly.
///
/// The system entering suspend state between timestamp acquisition and
/// calling input_set_timestamp can result in inaccurate conversions.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_set_timestamp")]
extern "C" fn input_set_timestamp(dev: *mut input_dev, timestamp: i64) {
    unsafe {
        *(*dev).timestamp
            .as_mut_ptr()
            .wrapping_offset((INPUT_CLK_MONO as i32) as isize) = timestamp;
        *(*dev).timestamp
            .as_mut_ptr()
            .wrapping_offset((INPUT_CLK_REAL as i32) as isize) = ktime_mono_to_real(
            timestamp,
        );
        *(*dev).timestamp
            .as_mut_ptr()
            .wrapping_offset((INPUT_CLK_BOOT as i32) as isize) = ktime_mono_to_any(
            timestamp,
            TK_OFFS_BOOT,
        );
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_set_timestamp_599: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev, i64)>, *mut ()>(
        Some(input_set_timestamp),
    )
};

/// input_get_timestamp - get timestamp for input events
/// @dev: input device to get timestamp from
///
/// A valid timestamp is a timestamp of non-zero value.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_get_timestamp")]
extern "C" fn input_get_timestamp(dev: *mut input_dev) -> *mut i64 {
    let invalid_timestamp: i64 = ktime_set(0i64, 0u64);
    if ktime_compare(
        unsafe {
            *(*dev).timestamp
                .as_mut_ptr()
                .wrapping_offset((INPUT_CLK_MONO as i32) as isize)
        },
        invalid_timestamp,
    ) == 0 {
        input_set_timestamp(dev, unsafe { ktime_get() });
    }
    unsafe { (*dev).timestamp.as_mut_ptr() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_get_timestamp_600: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev) -> *mut i64>, *mut ()>(
        Some(input_get_timestamp),
    )
};

/// input_set_capability - mark device as capable of a certain event
/// @dev: device that is capable of emitting or accepting event
/// @type: type of the event (EV_KEY, EV_REL, etc...)
/// @code: event code
///
/// In addition to setting up corresponding bit in appropriate capability
/// bitmap the function also adjusts dev->evbit.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_set_capability")]
extern "C" fn input_set_capability(dev: *mut input_dev, r#type: u32, code: u32) {
    if r#type < (EV_CNT!() as u32) && input_max_code.0[r#type as usize] != 0
        && code > input_max_code.0[r#type as usize] {
        printk__4!(
            c"\x013input: %s: invalid code %u for type %u\n".as_ptr() as *mut u8,
            c"input_set_capability".as_ptr() as *mut u8,
            code,
            r#type
        );
        unsafe { dump_stack() };
        return;
    }
    '__slate_break_1: {
        match r#type {
            0x01 => {
                unsafe {
                    __set_bit__2!(code, (*dev).keybit.as_mut_ptr());
                }
            }
            0x02 => {
                unsafe {
                    __set_bit__2!(code, (*dev).relbit.as_mut_ptr());
                }
            }
            0x03 => {
                input_alloc_absinfo(dev);
                unsafe {
                    __set_bit__2!(code, (*dev).absbit.as_mut_ptr());
                }
            }
            0x04 => {
                unsafe {
                    __set_bit__2!(code, (*dev).mscbit.as_mut_ptr());
                }
            }
            0x05 => {
                unsafe {
                    __set_bit__2!(code, (*dev).swbit.as_mut_ptr());
                }
            }
            0x11 => {
                unsafe {
                    __set_bit__2!(code, (*dev).ledbit.as_mut_ptr());
                }
            }
            0x12 => {
                unsafe {
                    __set_bit__2!(code, (*dev).sndbit.as_mut_ptr());
                }
            }
            0x15 => {
                unsafe {
                    __set_bit__2!(code, (*dev).ffbit.as_mut_ptr());
                }
            }
            0x16 => {
                break '__slate_break_1; // do nothing
            }
            _ => {
                printk__4!(
                    c"\x013input: %s: unknown type %u (code %u)\n".as_ptr() as *mut u8,
                    c"input_set_capability".as_ptr() as *mut u8,
                    r#type,
                    code
                );
                unsafe { dump_stack() };
                return;
            }
        }
    }
    unsafe {
        __set_bit__2!(r#type, (*dev).evbit.as_mut_ptr());
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_set_capability_601: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev, u32, u32)>, *mut ()>(
        Some(input_set_capability),
    )
};

fn input_estimate_events_per_packet(dev: *mut input_dev) -> u32 {
    let mut mt_slots: i32 = 0;
    let mut i: i32 = 0;
    let mut events: u32 = 0;
    if !::slate_support::opaque_is_null(unsafe { (*dev).mt }) {
        mt_slots = unsafe { (*(*dev).mt).num_slots };
    } else {
        if (unsafe { test_bit!(0x39i32, (*dev).absbit.as_mut_ptr()) }) != 0 {
            mt_slots = unsafe {
                (*(*dev).absinfo.wrapping_offset(ABS_MT_TRACKING_ID as isize)).maximum
                    .wrapping_sub(
                        (*(*dev).absinfo
                            .wrapping_offset(ABS_MT_TRACKING_ID as isize)).minimum,
                    )
                    .wrapping_add(1)
            };
            let mut __v1: i32;
            let __UNIQUE_ID_v__602: i32 = mt_slots;
            let __UNIQUE_ID_l__603: i32 = 2;
            let __UNIQUE_ID_h__604: i32 = 32;
            if statically_true!(__UNIQUE_ID_l__603 > __UNIQUE_ID_h__604) {
                unsafe { __compiletime_assert_605() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if __types_ok3!(__UNIQUE_ID_v__602, __UNIQUE_ID_l__603, __UNIQUE_ID_h__604)
                == 0 {
                unsafe { __compiletime_assert_606() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_v__602 >= __UNIQUE_ID_h__604 {
                __UNIQUE_ID_h__604
            } else if __UNIQUE_ID_v__602 <= __UNIQUE_ID_l__603 {
                __UNIQUE_ID_l__603
            } else {
                __UNIQUE_ID_v__602
            };
            mt_slots = __v1;
        } else {
            if (unsafe { test_bit!(0x35i32, (*dev).absbit.as_mut_ptr()) }) != 0 {
                mt_slots = 2;
            } else {
                mt_slots = 0;
            }
        }
    }
    events = mt_slots.wrapping_add(1) as u32; // count SYN_MT_REPORT and SYN_REPORT
    if (unsafe { test_bit!(0x03i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        i = 0;
        loop {
            i = find_next_bit(
                unsafe { (*dev).absbit.as_mut_ptr() as *const u64 },
                0x3fi32.wrapping_add(1i32) as u64,
                i as u64,
            ) as i32;
            if i >= 0x3fi32.wrapping_add(1i32) {
                break;
            }
            events = events
                .wrapping_add(
                    (if input_is_mt_axis(i) { mt_slots } else { 1i32 }) as u32,
                );
            i = i.wrapping_add(1);
        }
    }
    if (unsafe { test_bit!(0x02i32, (*dev).evbit.as_mut_ptr()) }) != 0 {
        events = events
            .wrapping_add(
                bitmap_weight(
                    unsafe { (*dev).relbit.as_mut_ptr() as *const u64 },
                    REL_CNT!() as u32,
                ),
            );
    }
    // Make room for KEY and MSC events
    events = events.wrapping_add(7);
    events
}

fn input_cleanse_bitmasks(dev: *mut input_dev) {
    INPUT_CLEANSE_BITMASK__8!(dev);
    INPUT_CLEANSE_BITMASK__7!(dev);
    INPUT_CLEANSE_BITMASK__4!(dev);
    INPUT_CLEANSE_BITMASK__2!(dev);
    INPUT_CLEANSE_BITMASK__6!(dev);
    INPUT_CLEANSE_BITMASK!(dev);
    INPUT_CLEANSE_BITMASK__3!(dev);
    INPUT_CLEANSE_BITMASK__5!(dev);
}

fn __input_unregister_device(dev: *mut input_dev) {
    let mut handle: *mut input_handle = core::ptr::null_mut();
    let mut next: *mut input_handle = core::ptr::null_mut();
    input_disconnect_device(dev);
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_constructor(
            core::ptr::addr_of_mut!(input_mutex),
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_608: *mut __SlateRecord_mutex_h_253 = ((core::ptr::addr_of_mut!(input_mutex)
            as u64) as *mut ()) as *mut __SlateRecord_mutex_h_253;
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_608)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_mutex_lock_ptr(&scope))
            || !__is_cond_ptr!() {
            if false {
                break;
            } else {
                handle = unsafe {
                    list_first_entry__14!(core::ptr::addr_of_mut!((*dev).h_list))
                };
                next = list_next_entry__13!(handle, d_node);
                while (unsafe {
                    list_entry_is_head!(
                        handle,
                        core::ptr::addr_of_mut!((*dev).h_list),
                        d_node
                    )
                }) == 0 {
                    unsafe { (*(*handle).handler).disconnect.unwrap()(handle) };
                    handle = next;
                    next = list_next_entry__13!(next, d_node);
                }
                let __ret_warn_on: i32 = (list_empty(
                    unsafe { core::ptr::addr_of_mut!((*dev).h_list) as *const list_head },
                ) == 0) as i32;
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
                            sym __slate_asm_string___input_unregister_device_7,
                            sym __slate_asm_string___input_unregister_device_8,
                            const 2260i32,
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
                unsafe { timer_delete_sync(core::ptr::addr_of_mut!((*dev).timer)) };
                list_del_init(unsafe { core::ptr::addr_of_mut!((*dev).node) });
                input_wakeup_procfs_readers();
            }
            break;
        }
    }
    if !::slate_support::opaque_is_null(unsafe { (*dev).ff })
        && (unsafe { (*(*dev).ff).stop }) != None {
        unsafe { (*(*dev).ff).stop.unwrap()((*dev).ff) };
    }
    unsafe { device_del(core::ptr::addr_of_mut!((*dev).dev)) };
}

#[unsafe(link_section = ".text.slate_distinct.input.devm_input_device_unregister")]
extern "C" fn devm_input_device_unregister(dev: *mut device, res: *mut ()) {
    let devres: *mut input_devres = res as *mut input_devres;
    let input: *mut input_dev = unsafe { (*devres).input };
    dev_dbg!(
        dev,
        c"%s: unregistering device %s\n".as_ptr() as *mut u8,
        c"devm_input_device_unregister".as_ptr() as *mut u8,
        dev_name(unsafe { core::ptr::addr_of_mut!((*input).dev) as *const device })
    );
    __input_unregister_device(input);
}

/// Generate software autorepeat event. Note that we take
/// dev->event_lock here to avoid racing with input_event
/// which may cause keys get "stuck".
#[unsafe(link_section = ".text.slate_distinct.input.input_repeat_key")]
extern "C" fn input_repeat_key(t: *mut timer_list) {
    let dev: *mut input_dev = timer_container_of__6!(t);
    let mut __UNIQUE_ID_guard_611: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
    );
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_611) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_612: *mut __SlateRecord_spinlock_h_642 = unsafe {
        ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_642
    };
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_612)
        as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_2 as *mut _),
    );
    let __v3: bool = !unsafe { (*dev).inhibited }
        && (unsafe { test_bit__3!((*dev).repeat_key, (*dev).key.as_mut_ptr()) }) != 0;
    if __v3
        && (unsafe {
            is_event_supported(
                (*dev).repeat_key,
                (*dev).keybit.as_mut_ptr(),
                KEY_MAX as u32,
            )
        }) != 0 {
        input_set_timestamp(dev, unsafe { ktime_get() });
        input_handle_event(dev, EV_KEY as u32, unsafe { (*dev).repeat_key }, 2i32);
        input_handle_event(dev, EV_SYN as u32, SYN_REPORT as u32, 1i32);
        if (unsafe { *(*dev).rep.as_mut_ptr().wrapping_offset(REP_PERIOD as isize) })
            != 0 {
            unsafe {
                mod_timer(
                    core::ptr::addr_of_mut!((*dev).timer),
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                        .wrapping_add(
                            msecs_to_jiffies(
                                *(*dev).rep
                                    .as_mut_ptr()
                                    .wrapping_offset(REP_PERIOD as isize) as u32,
                            ),
                        ),
                )
            };
        }
    }
}

/// input_enable_softrepeat - enable software autorepeat
/// @dev: input device
/// @delay: repeat delay
/// @period: repeat period
///
/// Enable software autorepeat on the input device.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_enable_softrepeat")]
extern "C" fn input_enable_softrepeat(dev: *mut input_dev, delay: i32, period: i32) {
    unsafe {
        (*dev).timer.function = Some(input_repeat_key);
        *(*dev).rep.as_mut_ptr().wrapping_offset(REP_DELAY as isize) = delay;
        *(*dev).rep.as_mut_ptr().wrapping_offset(REP_PERIOD as isize) = period;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_enable_softrepeat_613: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev, i32, i32)>, *mut ()>(
        Some(input_enable_softrepeat),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_device_enabled")]
extern "C" fn input_device_enabled(dev: *mut input_dev) -> bool {
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*dev).mutex));
    }
    !unsafe { (*dev).inhibited } && (unsafe { (*dev).users }) > 0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_device_enabled_614: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev) -> bool>, *mut ()>(
        Some(input_device_enabled),
    )
};

fn input_device_tune_vals(dev: *mut input_dev) -> i32 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut vals: *mut input_value = core::ptr::null_mut();
    let mut packet_size: u32 = 0;
    let mut max_vals: u32 = 0;
    packet_size = input_estimate_events_per_packet(dev);
    if (unsafe { (*dev).hint_events_per_packet }) < packet_size {
        unsafe {
            (*dev).hint_events_per_packet = packet_size;
        }
    }
    max_vals = unsafe { (*dev).hint_events_per_packet.wrapping_add(2) };
    if (unsafe { (*dev).max_vals }) >= max_vals {
        return 0;
    }
    let mut __v0: *mut input_value;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<input_value>() as u64,
        max_vals as u64,
    );
    let mut __v1: *mut ();
    let mut __v2: *mut ();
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
                    __slate_compound_3 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_3)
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
                    __slate_compound_4 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_4)
                }
            },
        );
    }
    __v2 = _res;
    __v1 = __v2;
    __v0 = __v1 as *mut input_value;
    vals = __v0;
    if ::slate_support::opaque_is_null(vals) {
        return ENOMEM.wrapping_neg();
    }
    {
        let mut scope: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).event_lock) },
        );
        let __slate_cleanup_ptr_5 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_5 = ::slate_support::Guard(
            &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_5 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_616: *mut __SlateRecord_spinlock_h_620 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).event_lock) as u64) as *mut ())
                as *mut __SlateRecord_spinlock_h_620
        };
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_616)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_6 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_spinlock_irq_lock_ptr(&scope))
            || !__is_cond_ptr__2!() {
            if false {
                break;
            } else {
                unsafe {
                    (*dev).max_vals = max_vals;
                    swap__4!((*dev).vals, vals);
                }
            }
            break;
        }
    }
    // Because of swap() above, this frees the old vals memory
    unsafe { kfree(vals as *const ()) };
    0
}

// input_register_device - register device with input core
// @dev: device to be registered
//
// This function registers device with input core. The device must be
// allocated with input_allocate_device() and all it's capabilities
// set up before registering.
// If function fails the device must be freed with input_free_device().
// Once device has been successfully registered it can be unregistered
// with input_unregister_device(); input_free_device() should not be
// called in this case.
//
// Note that this function is also used to register managed input devices
// (ones allocated with devm_input_allocate_device()). Such managed input
// devices need not be explicitly unregistered or freed, their tear down
// is controlled by the devres infrastructure. It is also worth noting
// that tear down of managed input devices is internally a 2-step process:
// registered managed input device is first unregistered, but stays in
// memory and can still handle input_event() calls (although events will
// not be delivered anywhere). The freeing of managed input device will
// happen later, when devres stack is unwound to the point where device
// allocation was made.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_register_device_620: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev) -> i32>, *mut ()>(
        Some(input_register_device),
    )
};

/// input_unregister_device - unregister previously registered device
/// @dev: device to be unregistered
///
/// This function unregisters an input device. Once device is unregistered
/// the caller should not try to access it as it may get freed at any moment.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_unregister_device")]
extern "C" fn input_unregister_device(dev: *mut input_dev) {
    if unsafe { (*dev).devres_managed } {
        let __ret_warn_on: i32 = ((unsafe {
            devres_destroy(
                (*dev).dev.parent,
                Some(devm_input_device_unregister),
                Some(devm_input_device_match),
                dev as *mut (),
            )
        }) != 0) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
            unsafe {
                core::arch::asm!(
                    "621: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 621b - ., 3; .popsection\n# {0}",
                    const 621i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_input_unregister_device_0,
                    sym __slate_asm_string_input_unregister_device_1,
                    const 2484i32,
                    const 2305i32,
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
        __input_unregister_device(dev);
        // We do not do input_put_device() here because it will be done
        // when 2nd devres fires up.
    } else {
        __input_unregister_device(dev);
        input_put_device(dev);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_unregister_device_623: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_dev)>, *mut ()>(
        Some(input_unregister_device),
    )
};

fn input_handler_check_methods(handler: *const input_handler) -> i32 {
    let mut count: i32 = 0;
    if (unsafe { (*handler).filter }) != None {
        count = count.wrapping_add(1);
    }
    if (unsafe { (*handler).events }) != None {
        count = count.wrapping_add(1);
    }
    if (unsafe { (*handler).event }) != None {
        count = count.wrapping_add(1);
    }
    if count > 1 {
        unsafe {
            printk__3!(
                c"\x013input: %s: only one event processing method can be defined (%s)\n"
                    .as_ptr() as *mut u8,
                c"input_handler_check_methods".as_ptr() as *mut u8,
                (*handler).name
            );
        }
        return EINVAL.wrapping_neg();
    }
    0
}

// input_register_handler - register a new input handler
// @handler: handler to be registered
//
// This function registers a new input handler (interface) for input
// devices in the system and attaches it to all input devices that
// are compatible with the handler.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_register_handler_627: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_handler) -> i32>, *mut ()>(
        Some(input_register_handler),
    )
};

/// input_unregister_handler - unregisters an input handler
/// @handler: handler to be unregistered
///
/// This function disconnects a handler from its input devices and
/// removes it from lists of known handlers.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_unregister_handler")]
extern "C" fn input_unregister_handler(handler: *mut input_handler) {
    let mut handle: *mut input_handle = core::ptr::null_mut();
    let mut next: *mut input_handle = core::ptr::null_mut();
    let mut __UNIQUE_ID_guard_628: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        core::ptr::addr_of_mut!(input_mutex),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_628) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_629: *mut __SlateRecord_mutex_h_253 = ((core::ptr::addr_of_mut!(input_mutex)
        as u64) as *mut ()) as *mut __SlateRecord_mutex_h_253;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_629)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    handle = unsafe {
        list_first_entry__62!(core::ptr::addr_of_mut!((*handler).h_list))
    };
    next = list_next_entry__42!(handle, h_node);
    while (unsafe {
        list_entry_is_head!(handle, core::ptr::addr_of_mut!((*handler).h_list), h_node)
    }) == 0 {
        unsafe { (*handler).disconnect.unwrap()(handle) };
        handle = next;
        next = list_next_entry__42!(next, h_node);
    }
    let __ret_warn_on: i32 = (list_empty(
        unsafe { core::ptr::addr_of_mut!((*handler).h_list) as *const list_head },
    ) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "630: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 630b - ., 3; .popsection\n# {0}",
                const 630i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_input_unregister_handler_6,
                sym __slate_asm_string_input_unregister_handler_7,
                const 2564i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "631: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 631b - ., 4; .popsection\n# {0}",
                const 631i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    list_del_init(unsafe { core::ptr::addr_of_mut!((*handler).node) });
    input_wakeup_procfs_readers();
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_unregister_handler_632: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_handler)>, *mut ()>(
        Some(input_unregister_handler),
    )
};

// input_handler_for_each_handle - handle iterator
// @handler: input handler to iterate
// @data: data for the callback
// @fn: function to be called for each handle
//
// Iterate over @bus's list of devices, and call @fn for each, passing
// it @data and stop when @fn returns a non-zero value. The function is
// using RCU to traverse the list and therefore may be using in atomic
// contexts. The @fn callback is invoked from RCU critical section and
// thus must not sleep.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_handler_for_each_handle_636: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_handler, *mut (), Option<unsafe extern "C" fn(*mut input_handle, *mut ()) -> i32>) -> i32>, *mut ()>(
        Some(input_handler_for_each_handle),
    )
};

/// An implementation of input_handle's handle_events() method that simply
/// invokes handler->event() method for each event one by one.
#[unsafe(link_section = ".text.slate_distinct.input.input_handle_events_default")]
extern "C" fn input_handle_events_default(
    handle: *mut input_handle,
    vals: *mut input_value,
    count: u32,
) -> u32 {
    let handler: *mut input_handler = unsafe { (*handle).handler };
    let mut v: *mut input_value = core::ptr::null_mut();
    v = vals;
    while v != vals.wrapping_offset(count as isize) {
        unsafe {
            (*handler).event
                .unwrap()(handle, (*v).r#type as u32, (*v).code as u32, (*v).value)
        };
        v = v.wrapping_offset(1 as isize);
    }
    count
}

/// An implementation of input_handle's handle_events() method that invokes
/// handler->filter() method for each event one by one and removes events
/// that were filtered out from the "vals" array.
#[unsafe(link_section = ".text.slate_distinct.input.input_handle_events_filter")]
extern "C" fn input_handle_events_filter(
    handle: *mut input_handle,
    vals: *mut input_value,
    count: u32,
) -> u32 {
    let handler: *mut input_handler = unsafe { (*handle).handler };
    let mut end: *mut input_value = vals;
    let mut v: *mut input_value = core::ptr::null_mut();
    v = vals;
    while v != vals.wrapping_offset(count as isize) {
        if !unsafe {
            (*handler).filter
                .unwrap()(handle, (*v).r#type as u32, (*v).code as u32, (*v).value)
        } {
            if end != v {
                unsafe {
                    *end = *v;
                }
            }
            end = end.wrapping_offset(1 as isize);
        }
        v = v.wrapping_offset(1 as isize);
    }
    unsafe { (end.offset_from(vals as *mut input_value) as i64) as u32 }
}

/// An implementation of input_handle's handle_events() method that does nothing.
#[unsafe(link_section = ".text.slate_distinct.input.input_handle_events_null")]
extern "C" fn input_handle_events_null(
    handle: *mut input_handle,
    vals: *mut input_value,
    count: u32,
) -> u32 {
    count
}

/// Sets up appropriate handle->event_handler based on the input_handler
/// associated with the handle.
fn input_handle_setup_event_handler(handle: *mut input_handle) {
    let handler: *mut input_handler = unsafe { (*handle).handler };
    if (unsafe { (*handler).filter }) != None {
        unsafe {
            (*handle).handle_events = Some(input_handle_events_filter);
        }
    } else {
        if (unsafe { (*handler).event }) != None {
            unsafe {
                (*handle).handle_events = Some(input_handle_events_default);
            }
        } else {
            if (unsafe { (*handler).events }) != None {
                unsafe {
                    (*handle).handle_events = (*handler).events;
                }
            } else {
                unsafe {
                    (*handle).handle_events = Some(input_handle_events_null);
                }
            }
        }
    }
}

// input_register_handle - register a new input handle
// @handle: handle to register
//
// This function puts a new input handle onto device's
// and handler's lists so that events can flow through
// it once it is opened using input_open_device().
//
// This function is supposed to be called from handler's
// connect() method.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_register_handle_640: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_handle) -> i32>, *mut ()>(
        Some(input_register_handle),
    )
};

/// input_unregister_handle - unregister an input handle
/// @handle: handle to unregister
///
/// This function removes input handle from device's
/// and handler's lists.
///
/// This function is supposed to be called from handler's
/// disconnect() method.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_unregister_handle")]
extern "C" fn input_unregister_handle(handle: *mut input_handle) {
    let dev: *mut input_dev = unsafe { (*handle).dev };
    list_del_rcu(unsafe { core::ptr::addr_of_mut!((*handle).h_node) });
    // Take dev->mutex to prevent race with input_release_device().
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_constructor(
            unsafe { core::ptr::addr_of_mut!((*dev).mutex) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_642: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*dev).mutex) as u64) as *mut ())
                as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_642)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_mutex_lock_ptr(&scope))
            || !__is_cond_ptr!() {
            if false {
                break;
            } else {
                list_del_rcu(unsafe { core::ptr::addr_of_mut!((*handle).d_node) });
            }
            break;
        }
    }
    unsafe { synchronize_rcu() };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_unregister_handle_643: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut input_handle)>, *mut ()>(
        Some(input_unregister_handle),
    )
};

/// input_get_new_minor - allocates a new input minor number
/// @legacy_base: beginning or the legacy range to be searched
/// @legacy_num: size of legacy range
/// @allow_dynamic: whether we can also take ID from the dynamic range
///
/// This function allocates a new device minor for from input major namespace.
/// Caller can request legacy minor by specifying @legacy_base and @legacy_num
/// parameters and whether ID can be allocated from dynamic range if there are
/// no free IDs in legacy range.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_get_new_minor")]
extern "C" fn input_get_new_minor(
    legacy_base: i32,
    legacy_num: u32,
    allow_dynamic: bool,
) -> i32 {
    // This function should be called from input handler's ->connect()
    // methods, which are serialized with input_mutex, so no additional
    // locking is needed here.
    if legacy_base >= 0 {
        let minor: i32 = unsafe {
            ida_alloc_range(
                core::ptr::addr_of_mut!(input_ida),
                legacy_base as u32,
                (legacy_base as u32).wrapping_add(legacy_num).wrapping_sub(1),
                GFP_KERNEL!(),
            )
        };
        if minor >= 0 || !allow_dynamic {
            return minor;
        }
    }
    unsafe {
        ida_alloc_range(
            core::ptr::addr_of_mut!(input_ida),
            INPUT_FIRST_DYNAMIC_DEV as u32,
            INPUT_MAX_CHAR_DEVICES.wrapping_sub(1) as u32,
            GFP_KERNEL!(),
        )
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_get_new_minor_644: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(i32, u32, bool) -> i32>, *mut ()>(
        Some(input_get_new_minor),
    )
};

/// input_free_minor - release previously allocated minor
/// @minor: minor to be released
///
/// This function releases previously allocated input minor so that it can be
/// reused later.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.input.input_free_minor")]
extern "C" fn input_free_minor(minor: u32) {
    unsafe { ida_free(core::ptr::addr_of_mut!(input_ida), minor) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_free_minor_645: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32)>, *mut ()>(
        Some(input_free_minor),
    )
};

#[unsafe(link_section = ".init.text")]
extern "C" fn input_init() -> i32 {
    let mut err: i32 = 0;
    err = unsafe { class_register(core::ptr::addr_of!(input_class.0)) };
    if err != 0 {
        printk!(c"\x013input: unable to register input_dev class\n".as_ptr() as *mut u8);
        return err;
    }
    err = input_proc_init();
    if err == 0 {
        err = unsafe {
            register_chrdev_region(
                MKDEV!(INPUT_MAJOR, 0i32) as u32,
                INPUT_MAX_CHAR_DEVICES as u32,
                c"input".as_ptr() as *const u8,
            )
        };
        if err != 0 {
            printk__2!(
                c"\x013input: unable to register char major %d".as_ptr() as *mut u8,
                INPUT_MAJOR
            );
        } else {
            return 0;
        }
        input_proc_exit();
    }
    unsafe { class_unregister(core::ptr::addr_of!(input_class.0)) };
    err
}

#[unsafe(link_section = ".exit.text")]
extern "C" fn input_exit() {
    input_proc_exit();
    unsafe {
        unregister_chrdev_region(
            MKDEV!(INPUT_MAJOR, 0i32) as u32,
            INPUT_MAX_CHAR_DEVICES as u32,
        )
    };
    unsafe { class_unregister(core::ptr::addr_of!(input_class.0)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_input_init_647: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(input_init),
    )
};

#[unsafe(link_section = ".exitcall.exit")]
static mut __exitcall_input_exit: Option<unsafe extern "C" fn()> = Some(input_exit);

static __slate_asm_string___input_unregister_device_7: [u8; 1] = *b"\0";

static __slate_asm_string___input_unregister_device_8: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/input/input.c\0";

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_input_copy_abs_3: [u8; 1] = *b"\0";

static __slate_asm_string_input_copy_abs_4: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/input/input.c\0";

static __slate_asm_string_input_free_device_0: [u8; 1] = *b"\0";

static __slate_asm_string_input_free_device_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/input/input.c\0";

static __slate_asm_string_input_unregister_device_0: [u8; 1] = *b"\0";

static __slate_asm_string_input_unregister_device_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/input/input.c\0";

static __slate_asm_string_input_unregister_handler_6: [u8; 1] = *b"\0";

static __slate_asm_string_input_unregister_handler_7: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/input/input.c\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";
