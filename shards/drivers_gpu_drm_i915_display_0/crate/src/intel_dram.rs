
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
//! SPDX-License-Identifier: MIT
//!
//! Copyright © 2020 Intel Corporation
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
//! kcsan_check_read - check regular read access for races
//!
//! @ptr: address of access
//! @size: size of access
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
//! This counts to 15. Any more, it will return 16th argument.
//! Operation not permitted
//! This error code is special: arch syscall entry code will return
//! -ENOSYS if users try to call a syscall that doesn't exist.  To keep
//! failures of syscalls that really do exist distinguishable from
//! failures due to attempts to use a nonexistent syscall, syscall
//! implementations should refrain from returning -ENOSYS.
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
//! restart by calling sys_restart_syscall
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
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
//! Check at compile time that something is of a particular type.
//! Always evaluates to 1 so you may use it easily in comparisons.
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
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
//! We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
//! Sign Flag
//! These are for everybody (although not all archs will actually
//! discard it in modules)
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
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! warning conditions
//! Internal kernel timer frequency
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! issue num suppressed message on exit
//! strlen("ratelimit") + 1
//! label
//! Defines x86 CPU feature bits
//! 64bit FS base
//! Bit size and mask of CPU number stored in the per CPU data (and TSC_AUX)
//! PAGE_SHIFT determines the page size.
//!
//! Note: This definition is required because PAGE_SHIFT is used
//! in several places throughout the codebase.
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
//! An exchange-type operation, which takes a value and a pointer, and
//! returns the old value.
//! Prevent speculative execution past this barrier.
//! instrument_get_user() - add instrumentation to get_user()-like macros
//! @to: destination variable, may not be address-taken
//!
//! get_user() and friends are fragile, so it may depend on the implementation
//! whether the instrumentation happens before or after the data is copied from
//! the userspace.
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
//! for_each_set_bit_wrap - iterate over all set bits starting from @start, and
//! wrapping around the end of bitmap.
//! @bit: offset for current iteration
//! @addr: bitmap address to base the search on
//! @size: bitmap size in number of bits
//! @start: Starting bit for bitmap traversing, wrapping around the bitmap end
//! __sign_use for integer expressions:
//!   bit #0 set if ok for unsigned comparisons
//!   bit #1 set if ok for signed comparisons
//!
//! In particular, statically non-negative signed integer expressions
//! are ok for both.
//!
//! NOTE! Unsigned types smaller than 'int' are implicitly converted to 'int'
//! in expressions, and are accepted for signed conversions for now.
//! This is debatable.
//!
//! Note that 'x' is the original expression, and 'ux' is the unique variable
//! that contains the value.
//!
//! We use 'ux' for pure type checking, and 'x' for when we need to look at the
//! value (but without evaluating it for side effects!
//! Careful to only ever evaluate it with sizeof() or __builtin_constant_p() etc).
//!
//! Pointers end up being checked by the normal C type rules at the actual
//! comparison, and these expressions only need to be careful to not cause
//! warnings for pointer use.
//! container_of - cast a member of a structure out to the containing structure
//! @ptr:	the pointer to the member.
//! @type:	the type of the container struct this is embedded in.
//! @member:	the name of the member within the struct.
//!
//! WARNING: any const qualifier of @ptr is lost.
//! Do not use container_of() in new code.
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
//! This function is needed by all SMP systems. It must _always_ be valid
//! from the initial startup.
//! If !LOCKDEP, the value is meaningless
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
//! New user namespace
//! These constants are defined in the MSan LLVM instrumentation pass.
//! ignore signal
//! bit-flags
//! Convenience macros for the sake of set_current_state:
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
//! GFP_ZONE_BAD is a bitmap for all combinations of __GFP_DMA, __GFP_DMA32
//! __GFP_HIGHMEM and __GFP_MOVABLE that are not permitted. One flag per
//! entry starting with bit 0. Bit is set if the combination is not
//! allowed.
//! Keep unconverted code working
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
//! kmem_cache_alloc and friends return pointers aligned to ARCH_SLAB_MINALIGN.
//! kmalloc and friends return pointers aligned to both ARCH_KMALLOC_MINALIGN
//! and ARCH_SLAB_MINALIGN, but here we only assume the former alignment.
//! per-IO O_SYNC
//! File supports atomic writes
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
//! Link Status options
//! Number of bits in the handle that stack depot doesn't use. Users may store
//! information in them via stack_depot_set/get_extra_bits.
//! Must be a compile-time constant, so implement it as a macro
//! Bits set in the VMA until the stack is in its final location
//! modes for vm.memfd_noexec sysctl
//! These values are stored in task->ptrace_message
//! by ptrace_stop to describe the current syscall-stop.
//! SEIZE used, enable new behavior
//! Currently, the max observed size in the kernel code is
//! JUMP_LABEL_NOP_SIZE/RELATIVEJUMP_SIZE, which are 5.
//! Raise it if needed.
//! Legacy last prefixes
//! REX2 M0
//! Kprobe status flags
//! Display platforms and subplatforms. Keep platforms in display version based
//! order, chronological order within a version, and subplatforms next to the
//! platform.
//! Invoke param, a function-like macro, for each intel display param, with
//! arguments:
//!
//! param(type, name, value, mode)
//!
//! type: parameter type, one of {bool, int, unsigned int, unsigned long, char *}
//! name: name of the parameter
//! value: initial/default value of the parameter
//! mode: debugfs file permissions, one of {0400, 0600, 0}, use 0 to not create
//!       debugfs file
//! -ENOENT means we got the ref, but there's no tracking
//! FIELD_MAX() - produce the maximum value representable by a field
//! @_mask: shifted mask defining the field's length and position
//!
//! FIELD_MAX() returns the maximum value that can be held in the field
//! specified by @_mask.
//! including 0
//! Let people know that we have them
//! See the comment in asm-generic/io.h about ioremap_np().
//! Number of standard BARs
//! Number of reset methods used in pci_reset_fn_methods array in pci.c
//! These macros should be used after a dma_map_sg call has been done
//! to get bus addresses of each of the SG entries and their lengths.
//! You should only work with the number of sg entries dma_map_sg
//! returns, or alternatively stop on the first sg_dma_len(sg) which
//! is 0.
//! DMA_ATTR_WRITE_COMBINE: Specifies that writes to the mapping may be
//! buffered to improve performance.
//! Amount of SAGV/QGV points, BSpec precisely defines this
//! Pineview MCH register contains DDR3 setting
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
// __must_not_hold() - function attribute, caller must not hold context lock
//
// Function attribute declaring that the caller must not hold the given context
// lock instance(s).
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
// __acquire_shared() - function to acquire context lock shared
// @x: context lock instance pointer
//
// No-op function that acquires the given context lock instance @x with shared
// access.
// __release_shared() - function to release context lock shared
// @x: context lock instance pointer
//
// No-op function that releases the given context lock instance @x with shared
// access.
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
// Useful shorthand for "is this condition known at compile-time?"
//
// Note that the condition may involve non-constant values,
// but the compiler may know enough about the details of the
// values to determine that the condition is statically true.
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
// Force a compilation error if a constant expression is not a power of 2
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
// Fixed-type variants of BIT(), with additional checks like GENMASK_TYPE(). The
// following examples generate compiler warnings due to -Wshift-count-overflow:
//
// - BIT_U8(8)
// - BIT_U32(-1)
// - BIT_U32(40)
// Concatenate two parameters, but allow them to be expanded beforehand.
// No such file or directory
// I/O error
// No such device or address
// Argument list too long
// Try again
// Bad address
// Device or resource busy
// No such device
// Not a typewriter
// Text file busy
// No space left on device
// Math result not representable
// Invalid system call number
// Value too large for defined data type
// Operation not supported on transport endpoint
// Memory page has hardware error
// IS_ERR_VALUE - Detect an error pointer.
// @x: The pointer to check.
//
// Like IS_ERR(), but does not generate a compiler warning if result is unused.
// Operation is not supported
// objtool annotation to ignore the alternatives and only consider the original
// instruction(s).
// This should be used to refer to an instruction that is considered
// terminating, like a noreturn CALL or UD2 when we know they are not -- eg
// WARN using UD2.
// Annotate a special section entry.  This emables livepatch module generation
// to find and extract individual special section entries as needed.
// reg := -EIO
// reg := -EIO
// Physical address zone modifiers (see linux/mmzone.h - low four bits)
//
// Do not put any conditional on these. If necessary modify the definitions
// without the underscores and use them consistently. The definitions here may
// be used in bit comparisons.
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
// Are we running in atomic context?  WARNING: this macro cannot
// always detect atomic context; in particular, it cannot know about
// held spinlocks in non-preemptible kernels.  Thus it should not be
// used in the general case to determine whether sleeping is possible.
// Do not use in_atomic() in driver code.
// Overflow Flag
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
// Atomic operations are already serializing on x86
// The following macros are non-atomic versions of their non-underscored
// counterparts.
// __ffs - find first set bit in word
// @word: The word to search
//
// Undefined if no bit exists, so code should check against 0 first.
// ffz - find first zero bit in word
// @word: The word to search
//
// Undefined if no zero exists, so code should check against ~0UL first.
// Check that the bitops prototypes are sane
// assign_bit - Assign value to a bit in memory
// @nr: the bit to set
// @addr: the address to start counting from
// @value: the value to assign
// min - return minimum of two values of the same or compatible types
// @x: first value
// @y: second value
// max - return maximum of two values of the same or compatible types
// @x: first value
// @y: second value
// in_range - Determine if a value lies within a range.
// @val: Value to test.
// @start: First value in range.
// @len: Number of values in range.
//
// This is more efficient than "if (start <= val && val < (start + len))".
// It also gives a different answer if @start + @len overflows the size of
// the type by a sufficient amount to encompass @val.  Decide for yourself
// which behaviour you want, or prove that start + len never overflow.
// Do not blindly replace one form with the other.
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
// for_each_cpu_wrap - iterate over every cpu in a mask, starting at a specified location
// @cpu: the (optionally unsigned) integer iterator
// @mask: the cpumask pointer
// @start: the start location
//
// The implementation does not assume any bit in @mask is set (including @start).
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
// idle is polling for TIF_NEED_RESCHED
// re-arm the timer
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
// SCHED_ISO: reserved but not implemented yet
// disable sas during sighandling
// Same as rb_first(), but O(1)
// srcu_read_lock().
// srcu_read_lock_nmisafe().
// 					0x4		// SRCU-lite is no longer with us.
// srcu_read_lock_fast(), also NMI-safe.
// srcu_read_lock_fast_updown().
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
// Generate SD flag bits
// PCI/ISA I/O ports
// Resource extended types
// Userland may not map this resource
// No address assigned yet
// Implementation specific max size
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
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// PT_TRACE_* event enable flags
// 0x66
//
// LPFX1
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
// Escape opcodes
// Group opcodes (1-16)
// Immediates
// VEX bit flags
// VEX3 Byte2
// VEX bit fields
// EVEX Byte1
// VEX3 Byte1
// VEX2.M always 1
// VEX3 Byte2, VEX2 Byte1
// XOP Byte2
// XOP Byte3
// breakpoint has already gone
// probe is temporarily disabled
// probe is really optimized.
// NOTE:
// this flag is only for optimized_kprobe.
// probe is using ftrace
// FIELD_GET() - extract a bitfield element
// @_mask: shifted mask defining the field's length and position
// @_reg:  value of entire bitfield
//
// FIELD_GET() extracts the field specified by @_mask from the
// bitfield passed in as @_reg by masking and shifting it down.
// Local integer constant expression version of is_power_of_2().
// REG_FIELD_PREP() - Prepare a u32 bitfield value
// @__mask: shifted mask defining the field's length and position
// @__val: value to put in the field
//
// Local copy of FIELD_PREP() to generate an integer constant expression, force
// u32 and for consistency with REG_FIELD_GET(), REG_BIT() and REG_GENMASK().
//
// @return: @__val masked and shifted into the field defined by @__mask.
// REG_FIELD_GET() - Extract a u32 bitfield value
// @__mask: shifted mask defining the field's length and position
// @__val: value to extract the bitfield value from
//
// Local wrapper for FIELD_GET() to force u32 and for consistency with
// REG_FIELD_PREP(), REG_BIT() and REG_GENMASK().
//
// @return: Masked and shifted value of the field defined by @__mask in @__val.
// REG_FIELD_MAX() - produce the maximum value representable by a field
// @__mask: shifted mask defining the field's length and position
//
// Local wrapper for FIELD_MAX() to return the maximum bit value that can
// be held in the field specified by @_mask, cast to u32 for consistency
// with other macros.
// Device/Port type
// Root Port
// Link Control
// Root Control
// Link Control 2
// The PCI interface treats multi-function devices as independent
// devices.  The slot/function address of each device is encoded
// in a single byte as follows:
//
// 	7:3 = slot
// 	2:0 = function
//
// PCI_DEVFN(), PCI_SLOT(), and PCI_FUNC() are defined in uapi/linux/pci.h.
// In the interest of not exposing interfaces to user-space unnecessarily,
// the following kernel-only defines are being added here.
// Error values that may be returned by PCI functions
// Allow INTx interrupts
// Allow MSI interrupts
// Allow MSI-X interrupts
// We overload the LSB of the page pointer to indicate whether it's
// a valid sg entry, or whether it points to the start of a new scatterlist.
// Those low bits are there for everyone! (thanks mason :-)
// These helpers provide future and backwards compatibility
// for accessing popular PCI BAR info
// DMA_ATTR_NO_WARN: This tells the DMA-mapping subsystem to suppress
// allocation failure reports (similarly to __GFP_NOWARN).
// A dma_addr_t can hold any valid DMA or bus address for the platform.  It can
// be given to a device to use as a DMA source or target.  It is specific to a
// given device and there may be a translation between the CPU physical address
// space and the bus address space.
//
// DMA_MAPPING_ERROR is the magic error code if a mapping failed.  It should not
// be used directly in drivers, but checked for using dma_mapping_error()
// instead.
// Use the high bit to mark if we used swiotlb for one or more ranges.
// Clocking configuration register
// hrawclk 100
// hrawclk 100
// hrawclk 133
// hrawclk 166
// hrawclk 200
// hrawclk 266
// hrawclk 266
// hrawclk 333
// hrawclk 333
// hrawclk 400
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
/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__5 {
    () => {
        ((core::mem::size_of::<[*const u8; 10]>() as u64)
                / (core::mem::size_of::<*const u8>() as u64))
            .wrapping_add(__must_be_array__140!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__19 {
    () => {
        (((const { core::mem::size_of::<[*const u8; 10]>() }) as u64)
                / ((const { core::mem::size_of::<*const u8>() }) as u64))
            .wrapping_add(__must_be_array__21!() as u64)
    };
}

macro_rules! BITS_PER_TYPE {
    ($type:ty) => {
        (core::mem::size_of::<$type>() as u64).wrapping_mul(8)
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
macro_rules! BUILD_BUG_ON_ZERO__758 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_dram_c_344>() as i32
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__1057 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_dram_c_529>() as i32
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__1833 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_dram_c_301>() as i32
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__3520 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_dram_c_360>() as i32
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__3933 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_dram_c_285>() as i32
    };
}

const BXT_DRAM_RANK_MASK: i32 = 0x3i32;

const BXT_DRAM_SIZE_MASK: i32 = 0x7i32 << 6i32;

const BXT_DRAM_TYPE_MASK: i32 = 0x7i32 << 22i32;

const BXT_DRAM_WIDTH_MASK: i32 = 0x3i32 << 4i32;

const BXT_DRAM_WIDTH_SHIFT: i32 = 4i32;

const BXT_D_CR_DRP0_DUNIT_END: i32 = 11i32;

const BXT_D_CR_DRP0_DUNIT_START: i32 = 8i32;

const CCK_FUSE_REG: i32 = 0x8i32;

const CLKCFG_FSB_MASK: i32 = 7i32 << 0i32;

const CLKCFG_MEM_MASK: i32 = 7i32 << 4i32;

const CSHRDDR3CTL_DDR3: i32 = 1i32 << 2i32;

macro_rules! DISPLAY_RUNTIME_INFO {
    ($__display:expr) => {
        unsafe { core::ptr::addr_of_mut!((*$__display).info.__runtime_info) }
    };
}

macro_rules! DISPLAY_VER {
    ($__display:expr) => {
        unsafe { (*DISPLAY_RUNTIME_INFO!($__display)).ip.ver }
    };
}

const EINVAL: i32 = 22i32;

const ENOMEM: i32 = 12i32;

macro_rules! GENMASK_INPUT_CHECK__53 {
    () => {
        BUILD_BUG_ON_ZERO__3520!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__72 {
    () => {
        BUILD_BUG_ON_ZERO__758!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__111 {
    () => {
        BUILD_BUG_ON_ZERO__1833!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__233 {
    () => {
        BUILD_BUG_ON_ZERO__3933!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__285 {
    () => {
        BUILD_BUG_ON_ZERO__1057!()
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
macro_rules! GENMASK_TYPE__22 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__72!() as $t)
            .wrapping_add(
                type_max!() << $l
                    & type_max!()
                        >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub(($h) as u64),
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
macro_rules! GENMASK_TYPE__103 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__53!() as $t)
            .wrapping_add(
                type_max!() << $l
                    & type_max!()
                        >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub(($h) as u64),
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
macro_rules! GENMASK_TYPE__109 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__233!() as $t)
            .wrapping_add(
                type_max!() << $l
                    & type_max!()
                        >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub(($h) as u64),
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
macro_rules! GENMASK_TYPE__112 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__285!() as $t)
            .wrapping_add(
                type_max!() << $l
                    & type_max!()
                        >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub(($h) as u64),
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
macro_rules! GENMASK_TYPE__242 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__111!() as $t)
            .wrapping_add(
                type_max!() << $l
                    & type_max!()
                        >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub(($h) as u64),
            ) as $t
    };
}

macro_rules! GENMASK_U32__63 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__22!(u32, $h, $l)
    };
}

macro_rules! GENMASK_U32__87 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__109!(u32, $h, $l)
    };
}

macro_rules! GENMASK_U32__205 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__112!(u32, $h, $l)
    };
}

macro_rules! GENMASK_U32__217 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__242!(u32, $h, $l)
    };
}

macro_rules! GENMASK_U32__231 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__103!(u32, $h, $l)
    };
}

macro_rules! GFP_KERNEL {
    () => {
        ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32)
            | BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
            | (BIT!(___GFP_IO_BIT as i32) as u32) | (BIT!(___GFP_FS_BIT as i32) as u32)
    };
}

macro_rules! HAS_DISPLAY {
    ($__display:expr) => {
        (unsafe { (*DISPLAY_RUNTIME_INFO!($__display)).pipe_mask as i32 }) != 0
    };
}

const ICL_PCODE_MEM_SS_READ_GLOBAL_INFO: i32 = 0x0i32 << 8i32;

const ICL_PCODE_MEM_SUBSYSYSTEM_INFO: i32 = 0xdi32;

macro_rules! IS_DISPLAY_VER {
    ($__display:expr, $from:expr, $until:expr) => {
        (DISPLAY_VER!($__display) as i32) >= $from
            && (DISPLAY_VER!($__display) as i32) <= $until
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

const PUNIT_REG_GPU_FREQ_STS: i32 = 0xd8i32;

/// Wrappers over the generic fixed width BIT_U*() and GENMASK_U*()
/// implementations, for compatibility reasons with previous implementation.
macro_rules! REG_GENMASK__137 {
    ($high:expr, $low:expr) => {
        GENMASK_U32__217!($high, $low)
    };
}

/// Wrappers over the generic fixed width BIT_U*() and GENMASK_U*()
/// implementations, for compatibility reasons with previous implementation.
macro_rules! REG_GENMASK__207 {
    ($high:expr, $low:expr) => {
        GENMASK_U32__231!($high, $low)
    };
}

/// Wrappers over the generic fixed width BIT_U*() and GENMASK_U*()
/// implementations, for compatibility reasons with previous implementation.
macro_rules! REG_GENMASK__208 {
    ($high:expr, $low:expr) => {
        GENMASK_U32__205!($high, $low)
    };
}

/// Wrappers over the generic fixed width BIT_U*() and GENMASK_U*()
/// implementations, for compatibility reasons with previous implementation.
macro_rules! REG_GENMASK__210 {
    ($high:expr, $low:expr) => {
        GENMASK_U32__87!($high, $low)
    };
}

/// Wrappers over the generic fixed width BIT_U*() and GENMASK_U*()
/// implementations, for compatibility reasons with previous implementation.
macro_rules! REG_GENMASK__275 {
    ($high:expr, $low:expr) => {
        GENMASK_U32__63!($high, $low)
    };
}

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

/// Given the first two numbers __a and __b of arbitrarily many evenly spaced
/// numbers, pick the 0-based __index'th value.
///
/// Always prefer this over _PICK() if the numbers are evenly spaced.
macro_rules! _PICK_EVEN {
    ($__index:expr, $__a:expr, $__b:expr) => {
        $__a.wrapping_add($__index.wrapping_mul($__b.wrapping_sub($__a)))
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

macro_rules! __GFP_ZERO {
    () => {
        BIT!(___GFP_ZERO_BIT as i32) as u32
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

macro_rules! __bf_cast_unsigned {
    ($x:expr) => {
        ($x) as u32
    };
}

macro_rules! __bf_cast_unsigned__3 {
    ($x:expr) => {
        ($x) as u64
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

macro_rules! __must_be_array__21 {
    () => {
        (const { core::mem::size_of::<__SlateRecord_intel_dram_c_50>() }) as i32
    };
}

macro_rules! __must_be_array__140 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_dram_c_52>() as i32
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word {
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
macro_rules! __native_word__2 {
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

macro_rules! __printk_index_emit {
    () => {};
}

macro_rules! __stringify_1 {
    () => {
        c"INTEL_DISPLAY_WA_16030862157".as_ptr() as *mut u8
    };
}

macro_rules! __stringify__2 {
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
        (1i32 as u32)
            << 8u64
                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                .wrapping_sub(1)
                .wrapping_sub((is_signed_type!() as i32) as u64)
    };
}

macro_rules! __type_max {
    () => {
        __type_half_max!().wrapping_sub(1).wrapping_add(__type_half_max!())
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

/// Need to take variadic arguments even though we don't use them, as dev_fmt()
/// may only just have been expanded and may result in multiple arguments.
macro_rules! dev_printk_index_emit {
    () => {
        printk_index_subsys_emit!();
    };
}

macro_rules! dev_printk_index_wrap__4 {
    ($dev:expr, $fmt:expr) => {
        dev_printk_index_emit!();
        unsafe { _dev_info(($dev) as *const device, ($fmt) as *const u8) };
    };
}

macro_rules! drm_dbg_kms__5 {
    ($drm:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr) => {
        drm_dev_dbg!(
            __drm_to_dev(($drm) as *const drm_device),
            DRM_UT_KMS as i32,
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3
        );
    };
}

macro_rules! drm_dbg_kms__2 {
    ($drm:expr, $fmt:expr, $__VA_ARGS____0:expr) => {
        drm_dev_dbg!(
            __drm_to_dev(($drm) as *const drm_device),
            DRM_UT_KMS as i32,
            $fmt,
            $__VA_ARGS____0
        );
    };
}

macro_rules! drm_dbg_kms__4 {
    ($drm:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr) => {
        drm_dev_dbg!(
            __drm_to_dev(($drm) as *const drm_device),
            DRM_UT_KMS as i32,
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2
        );
    };
}

macro_rules! drm_dbg_kms__7 {
    ($drm:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr) => {
        drm_dev_dbg!(
            __drm_to_dev(($drm) as *const drm_device),
            DRM_UT_KMS as i32,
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

macro_rules! drm_dev_dbg {
    ($dev:expr, $cat:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        unsafe {
            __drm_dev_dbg(
                core::ptr::null_mut::<_ddebug>(),
                ($dev) as *const device,
                ($cat) as u32,
                ($fmt) as *const u8,
                $($__VA_ARGS__,)*
            )
        };
    };
}

macro_rules! intel_display_wa__8 {
    ($__display:expr, $__wa:expr) => {
        unsafe {
            __intel_display_wa(
                $__display,
                ($__wa) as u32,
                __stringify__2!() as *const u8,
            )
        }
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type {
    () => {
        (1i32.wrapping_neg() as u32) < (1i32 as u32)
    };
}

/// Subtract two ktime_t variables. rem = lhs -rhs:
macro_rules! ktime_sub {
    ($lhs:expr, $rhs:expr) => {
        $lhs.wrapping_sub($rhs)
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

unsafe extern "C" {
    static mut __SCK__WARN_trap: static_call_key;
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut sighand_cachep: *mut kmem_cache;
    fn memcmp(arg0: *const (), arg1: *const (), arg2: u64) -> i32;
    fn __bad_size_call_parameter();
    fn __WARN_trap(arg0: *mut bug_entry, ...);
    fn __SCT__WARN_trap(arg0: *mut bug_entry, ...);
    fn __compiletime_assert_57();
    fn drmm_kmalloc(arg0: *mut drm_device, arg1: u64, arg2: u32) -> *mut ();
    fn _dev_info(arg0: *const device, arg1: *const u8, ...);
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_388();
    fn __compiletime_assert_409();
    fn dev_driver_string(arg0: *const device) -> *const u8;
    fn drm_modeset_lock(
        arg0: *mut drm_modeset_lock,
        arg1: *mut drm_modeset_acquire_ctx,
    ) -> i32;
    fn __drm_dev_dbg(
        arg0: *mut _ddebug,
        arg1: *const device,
        arg2: u32,
        arg3: *const u8,
        ...
    );
    fn intel_dmc_wl_get(
        arg0: *mut intel_display,
        arg1: __SlateRecord_i915_reg_defs_h_12,
    );
    fn intel_dmc_wl_put(
        arg0: *mut intel_display,
        arg1: __SlateRecord_i915_reg_defs_h_12,
    );
    fn to_intel_uncore(arg0: *mut drm_device) -> *mut intel_uncore;
    fn __intel_display_wa(arg0: *mut intel_display, arg1: u32, arg2: *const u8) -> bool;
    fn intel_mchbar_read16(
        arg0: *mut intel_display,
        arg1: __SlateRecord_i915_reg_defs_h_12,
    ) -> u16;
    fn intel_mchbar_read(
        arg0: *mut intel_display,
        arg1: __SlateRecord_i915_reg_defs_h_12,
    ) -> u32;
    fn intel_parent_pcode_read(
        arg0: *mut intel_display,
        arg1: u32,
        arg2: *mut u32,
        arg3: *mut u32,
    ) -> i32;
    fn vlv_cck_get(arg0: *mut intel_display);
    fn vlv_cck_read(arg0: *mut intel_display, arg1: u32) -> u32;
    fn vlv_cck_put(arg0: *mut intel_display);
    fn vlv_punit_get(arg0: *mut intel_display);
    fn vlv_punit_read(arg0: *mut intel_display, arg1: u32) -> u32;
    fn vlv_punit_put(arg0: *mut intel_display);
    fn __compiletime_assert_556();
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __compiletime_assert_559();
    fn __compiletime_assert_560();
    fn __compiletime_assert_561();
    fn __compiletime_assert_562();
    fn __compiletime_assert_563();
    fn __compiletime_assert_564();
    fn __compiletime_assert_565();
    fn __compiletime_assert_566();
    fn __compiletime_assert_567();
    fn __compiletime_assert_568();
    fn __compiletime_assert_569();
    fn __compiletime_assert_570();
    fn __compiletime_assert_571();
    fn __compiletime_assert_572();
    fn __compiletime_assert_573();
    fn __compiletime_assert_575();
    fn __compiletime_assert_576();
    fn __compiletime_assert_577();
    fn __compiletime_assert_578();
    fn __compiletime_assert_579();
    fn __compiletime_assert_581();
    fn __compiletime_assert_582();
    fn __compiletime_assert_583();
    fn __compiletime_assert_584();
    fn __compiletime_assert_585();
    fn __compiletime_assert_586();
    fn __compiletime_assert_587();
    fn __compiletime_assert_588();
    fn __compiletime_assert_589();
    fn __compiletime_assert_590();
    fn __compiletime_assert_591();
    fn __compiletime_assert_592();
    fn __compiletime_assert_593();
    fn __compiletime_assert_594();
    fn __compiletime_assert_595();
    fn __compiletime_assert_596();
    fn __compiletime_assert_597();
    fn __compiletime_assert_598();
    fn __compiletime_assert_599();
    fn __compiletime_assert_600();
    fn __compiletime_assert_601();
    fn __compiletime_assert_602();
    fn __compiletime_assert_603();
    fn __compiletime_assert_604();
    fn __compiletime_assert_605();
    fn __compiletime_assert_607();
    fn __compiletime_assert_608();
    fn __compiletime_assert_609();
    fn __compiletime_assert_610();
    fn __compiletime_assert_611();
    fn __compiletime_assert_613();
    fn __compiletime_assert_614();
    fn __compiletime_assert_615();
    fn __compiletime_assert_616();
    fn __compiletime_assert_617();
    fn __compiletime_assert_618();
    fn __compiletime_assert_619();
    fn __compiletime_assert_620();
    fn __compiletime_assert_621();
    fn __compiletime_assert_622();
    fn __compiletime_assert_630();
    fn __compiletime_assert_631();
    fn __compiletime_assert_632();
    fn __compiletime_assert_633();
    fn __compiletime_assert_634();
    fn __compiletime_assert_638();
    fn __compiletime_assert_639();
    fn __compiletime_assert_640();
    fn __compiletime_assert_641();
    fn __compiletime_assert_642();
    fn __compiletime_assert_643();
    fn __compiletime_assert_644();
    fn __compiletime_assert_645();
    fn __compiletime_assert_646();
    fn __compiletime_assert_647();
    fn __compiletime_assert_648();
    fn __compiletime_assert_649();
    fn __compiletime_assert_650();
    fn __compiletime_assert_651();
    fn __compiletime_assert_652();
    fn __compiletime_assert_653();
    fn __compiletime_assert_654();
    fn __compiletime_assert_655();
    fn __compiletime_assert_656();
    fn __compiletime_assert_657();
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

fn str_yes_no(v: bool) -> *const u8 {
    (if v { c"yes".as_ptr() as *mut u8 } else { c"no".as_ptr() as *mut u8 }) as *const u8
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key {
    enabled: __SlateRecord_types_h_188,
    __slate_anon_1: __SlateRecord_jump_label_h_95,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_jump_label_h_95 {
    r#type: u64,
    entries: *mut jump_entry,
    next: *mut static_key_mod,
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
struct static_key_mod {}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_true {
    key: static_key,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_false {
    key: static_key,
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
union __SlateRecord_static_call_types_h_65 {
    r#type: u64,
    mods: *mut static_call_mod,
    sites: *mut static_call_site,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct lock_class_key {}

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
struct bug_entry {
    bug_addr_disp: i32,
    format_disp: i32,
    file_disp: i32,
    line: u16,
    flags: u16,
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

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct orc_entry {
    sp_offset: i16,
    bp_offset: i16,
    __slate_bits_0: __slate_bits::__SlateBits102U0,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits103U0,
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

#[inline(always)]
fn get_current() -> *mut task_struct {
    if IS_ENABLED!() != 0 {
        let mut __v0: *mut task_struct;
        if true {
            unsafe { __compiletime_assert_57() };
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
    __slate_bits_0: __slate_bits::__SlateBits121U0,
    pkru: u32,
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
struct timespec64 {
    tv_sec: i64,
    tv_nsec: i64,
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
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwlock {
    raw_lock: qrwlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct optimistic_spin_queue {
    tail: __SlateRecord_types_h_188,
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
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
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
struct pollfd {}

#[repr(C)]
#[derive(Clone, Copy)]
struct arch_tlbflush_unmap_batch {
    cpumask: cpumask,
    unmapped_pages: bool,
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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct refcount_struct {
    refs: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kref {
    refcount: refcount_struct,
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
struct mutex_waiter {}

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
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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
struct futex_private_hash {}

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
struct sem_undo_list {}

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
struct k_sigaction {
    sa: sigaction,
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
struct hrtimer_clock_base {}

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
struct seccomp_filter {}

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
struct rseq_ids {
    __slate_anon_0: __SlateRecord_rseq_types_h_74,
    node_id: u32,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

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
struct rseq {}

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
struct load_weight {
    weight: u64,
    inv_weight: u32,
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
    __slate_bits_0: __slate_bits::__SlateBits280U0,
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_ipi_mask {
    __slate_anon_0: __SlateRecord_sched_h_826,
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
    __slate_bits_0: __slate_bits::__SlateBits68U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits68U1,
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
    __slate_bits_2: __slate_bits::__SlateBits68U2,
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
struct io_uring_task {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mempolicy {}

#[repr(C)]
#[derive(Clone, Copy)]
struct nameidata {}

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
struct seq_file {}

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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
struct rq_flags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct srcu_ctr {
    srcu_locks: __SlateRecord_types_h_195,
    srcu_unlocks: __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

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
struct notifier_block {
    notifier_call: Option<unsafe extern "C" fn(*mut notifier_block, u64, *mut ()) -> i32>,
    next: *mut notifier_block,
    priority: i32,
}

// Suits me
// Don't call further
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
struct hprobe {
    state: u32,
    srcu_scp: *mut srcu_ctr,
    uprobe: *mut uprobe,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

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
struct vm_struct {}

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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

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
struct uprobe {}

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
    __slate_bits_0: __slate_bits::__SlateBits397U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe_xol_ops {}

// Opaque type representing current VMA (vm_area_struct) flag state. Must be
// accessed via vma_flags_xxx() helper functions.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_869 {
    __vma_flags: [u64; 1],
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
struct xol_area {}

fn drmm_kzalloc(dev: *mut drm_device, size: u64, gfp: u32) -> *mut () {
    unsafe { drmm_kmalloc(dev, size, gfp | __GFP_ZERO!()) }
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
struct idr {
    idr_rt: xarray,
    idr_base: u32,
    idr_next: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ldt_struct {}

// The IDR API does not expose the tagging functionality of the radix tree
// to users.  Use tag 0 to track whether a node has free space below it.
// Set the IDR flag and the IDR_FREE tag
#[repr(C)]
#[derive(Clone, Copy)]
struct ida {
    xa: xarray,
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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_elem_symlink {
    target_kn: *mut kernfs_node,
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
    __slate_bits_0: __slate_bits::__SlateBits447U0,
    vm_ops: *const vm_operations_struct,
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
struct attribute {
    name: *const u8,
    mode: u16,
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
    __slate_bits_0: __slate_bits::__SlateBits449U0,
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
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {}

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
    __slate_bits_0: __slate_bits::__SlateBits474U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits474U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits474U2,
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
    __slate_bits_3: __slate_bits::__SlateBits474U3,
}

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
struct poll_table_struct {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_table_poll {
    event: __SlateRecord_types_h_188,
    wait: wait_queue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_table {
    procname: *const u8,
    data: *mut (),
    maxlen: i32,
    mode: u16,
    proc_handler: Option<unsafe extern "C" fn(*const ctl_table, i32, *mut (), *mut u64, *mut i64) -> i32>,
    poll: *mut ctl_table_poll,
    extra1: *mut (),
    extra2: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_node {
    node: rb_node,
    header: *mut ctl_table_header,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_table_header {
    __slate_anon_0: __SlateRecord_sysctl_h_254,
    unregistering: *mut completion,
    ctl_table_arg: *const ctl_table,
    root: *mut ctl_table_root,
    set: *mut ctl_table_set,
    parent: *mut ctl_dir,
    node: *mut ctl_node,
    inodes: hlist_head,
    r#type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_dir {
    header: ctl_table_header,
    root: rb_root,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sock {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_table_set {
    is_seen: Option<unsafe extern "C" fn(*mut ctl_table_set) -> i32>,
    dir: ctl_dir,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_table_root {
    default_set: ctl_table_set,
    lookup: Option<unsafe extern "C" fn(*mut ctl_table_root) -> *mut ctl_table_set>,
    set_ownership: Option<unsafe extern "C" fn(*mut ctl_table_header, *mut __SlateRecord_uidgid_types_h_7, *mut __SlateRecord_uidgid_types_h_11)>,
    permissions: Option<unsafe extern "C" fn(*mut ctl_table_header, *const ctl_table) -> i32>,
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
struct exception_table_entry {
    insn: i32,
    fixup: i32,
    data: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wake_irq {}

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
struct dev_pm_qos {}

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

fn hrtimer_get_expires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer).node.expires }
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_sysctl_h_254 {
    __slate_anon_0: __SlateRecord_sysctl_h_255,
    rcu: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_sysctl_h_255 {
    ctl_table: *const ctl_table,
    ctl_table_size: i32,
    used: i32,
    count: i32,
    nreg: i32,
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
struct folio_queue {}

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
    __slate_bits_0: __slate_bits::__SlateBits283U0,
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
struct kmem_cache {}

// group exit in progress
fn task_rlimit(task: *const task_struct, limit: u32) -> u64 {
    let mut __v0: u64;
    if !(__native_word__2!()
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
struct mnt_idmap {}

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
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct net {}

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
struct key_type {}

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
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
    rcu: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pidfs_attr {}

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
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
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
struct tty_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct taskstats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
}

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
    if !(__native_word!()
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
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

#[repr(C)]
#[derive(Clone, Copy)]
struct percpu_ref_data {
    count: __SlateRecord_types_h_195,
    release: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    confirm_switch: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    __slate_bits_0: __slate_bits::__SlateBits612U0,
    rcu: callback_head,
    r#ref: *mut percpu_ref,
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
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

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
struct io_uring_cmd {}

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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct latch_tree_node {
    node: [rb_node; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct _ddebug {
    modname: *const u8,
    function: *const u8,
    filename: *const u8,
    format: *const u8,
    __slate_bits_0: __slate_bits::__SlateBits668U0,
    key: __SlateRecord_dynamic_debug_h_55,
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
union __SlateRecord_dynamic_debug_h_55 {
    dd_key_true: static_key_true,
    dd_key_false: static_key_false,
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
struct module_param_attrs {}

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
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
}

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
    __slate_bits_0: __slate_bits::__SlateBits471U0,
}

fn dev_name(dev: *const device) -> *const u8 {
    // Use the init name until the kobject becomes available
    if !::slate_support::opaque_is_null(unsafe { (*dev).init_name }) {
        return unsafe { (*dev).init_name };
    }
    kobject_name(unsafe { core::ptr::addr_of!((*dev).kobj) })
}

// extended-types: rather than continue to consume a bit per type,
// grab a chunk of the bits to use as integer type id.
#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_fb_cmd2 {
    fb_id: u32,
    width: u32,
    height: u32,
    pixel_format: u32,
    flags: u32,
    handles: [u32; 4],
    pitches: [u32; 4],
    offsets: [u32; 4],
    modifier: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ww_mutex {
    base: mutex,
    ctx: *mut ww_acquire_ctx,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_file {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_atomic_commit {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_format_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_display_mode {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ww_acquire_ctx {
    task: *mut task_struct,
    stamp: u64,
    acquired: u32,
    wounded: u16,
    is_wait_die: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_framebuffer {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_modeset_acquire_ctx {
    ww_ctx: ww_acquire_ctx,
    contended: *mut drm_modeset_lock,
    stack_depot: u32,
    locked: list_head,
    trylock_only: bool,
    interruptible: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_modeset_lock {
    mutex: ww_mutex,
    head: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_config_helper_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_driver {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_minor {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_master {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_vblank_crtc {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_vma_offset_manager {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_vram_mm {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_fb_helper {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_device_h_113 {
    resources: list_head,
    final_kfree: *mut (),
    lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_config_funcs {
    fb_create: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_file, *const drm_format_info, *const drm_mode_fb_cmd2) -> *mut drm_framebuffer>,
    get_format_info: Option<unsafe extern "C" fn(u32, u64) -> *const drm_format_info>,
    mode_valid: Option<unsafe extern "C" fn(*mut drm_device, *const drm_display_mode) -> i32>,
    atomic_check: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_atomic_commit) -> i32>,
    atomic_commit: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_atomic_commit, bool) -> i32>,
    atomic_state_alloc: Option<unsafe extern "C" fn(*mut drm_device) -> *mut drm_atomic_commit>,
    atomic_state_clear: Option<unsafe extern "C" fn(*mut drm_atomic_commit)>,
    atomic_state_free: Option<unsafe extern "C" fn(*mut drm_atomic_commit)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_config {
    mutex: mutex,
    connection_mutex: drm_modeset_lock,
    acquire_ctx: *mut drm_modeset_acquire_ctx,
    idr_mutex: mutex,
    object_idr: idr,
    tile_idr: idr,
    fb_lock: mutex,
    num_fb: i32,
    fb_list: list_head,
    connector_list_lock: spinlock,
    num_connector: i32,
    connector_ida: ida,
    connector_list: list_head,
    connector_free_list: llist_head,
    connector_free_work: work_struct,
    num_encoder: i32,
    encoder_list: list_head,
    num_total_plane: i32,
    plane_list: list_head,
    panic_lock: raw_spinlock,
    num_colorop: i32,
    colorop_list: list_head,
    num_crtc: i32,
    crtc_list: list_head,
    property_list: list_head,
    privobj_list: list_head,
    min_width: u32,
    min_height: u32,
    max_width: u32,
    max_height: u32,
    funcs: *const drm_mode_config_funcs,
    poll_enabled: bool,
    poll_running: bool,
    delayed_event: bool,
    output_poll_work: delayed_work,
    blob_lock: mutex,
    property_blob_list: list_head,
    edid_property: *mut drm_property,
    dpms_property: *mut drm_property,
    path_property: *mut drm_property,
    tile_property: *mut drm_property,
    panel_type_property: *mut drm_property,
    link_status_property: *mut drm_property,
    plane_type_property: *mut drm_property,
    prop_src_x: *mut drm_property,
    prop_src_y: *mut drm_property,
    prop_src_w: *mut drm_property,
    prop_src_h: *mut drm_property,
    prop_crtc_x: *mut drm_property,
    prop_crtc_y: *mut drm_property,
    prop_crtc_w: *mut drm_property,
    prop_crtc_h: *mut drm_property,
    prop_fb_id: *mut drm_property,
    prop_in_fence_fd: *mut drm_property,
    prop_out_fence_ptr: *mut drm_property,
    prop_crtc_id: *mut drm_property,
    prop_fb_damage_clips: *mut drm_property,
    prop_active: *mut drm_property,
    prop_mode_id: *mut drm_property,
    prop_vrr_enabled: *mut drm_property,
    dvi_i_subconnector_property: *mut drm_property,
    dvi_i_select_subconnector_property: *mut drm_property,
    dp_subconnector_property: *mut drm_property,
    tv_subconnector_property: *mut drm_property,
    tv_select_subconnector_property: *mut drm_property,
    legacy_tv_mode_property: *mut drm_property,
    tv_mode_property: *mut drm_property,
    tv_left_margin_property: *mut drm_property,
    tv_right_margin_property: *mut drm_property,
    tv_top_margin_property: *mut drm_property,
    tv_bottom_margin_property: *mut drm_property,
    tv_brightness_property: *mut drm_property,
    tv_contrast_property: *mut drm_property,
    tv_flicker_reduction_property: *mut drm_property,
    tv_overscan_property: *mut drm_property,
    tv_saturation_property: *mut drm_property,
    tv_hue_property: *mut drm_property,
    scaling_mode_property: *mut drm_property,
    aspect_ratio_property: *mut drm_property,
    content_type_property: *mut drm_property,
    degamma_lut_property: *mut drm_property,
    degamma_lut_size_property: *mut drm_property,
    ctm_property: *mut drm_property,
    gamma_lut_property: *mut drm_property,
    gamma_lut_size_property: *mut drm_property,
    background_color_property: *mut drm_property,
    suggested_x_property: *mut drm_property,
    suggested_y_property: *mut drm_property,
    non_desktop_property: *mut drm_property,
    panel_orientation_property: *mut drm_property,
    writeback_fb_id_property: *mut drm_property,
    writeback_pixel_formats_property: *mut drm_property,
    writeback_out_fence_ptr_property: *mut drm_property,
    hdr_output_metadata_property: *mut drm_property,
    content_protection_property: *mut drm_property,
    hdcp_content_type_property: *mut drm_property,
    preferred_depth: u32,
    prefer_shadow: u32,
    quirk_addfb_prefer_xbgr_30bpp: bool,
    quirk_addfb_prefer_host_byte_order: bool,
    async_page_flip: bool,
    fb_modifiers_not_supported: bool,
    normalize_zpos: bool,
    modifiers_property: *mut drm_property,
    async_modifiers_property: *mut drm_property,
    size_hints_property: *mut drm_property,
    cursor_width: u32,
    cursor_height: u32,
    suspend_state: *mut drm_atomic_commit,
    helper_private: *const drm_mode_config_helper_funcs,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_device {
    if_version: i32,
    r#ref: kref,
    dev: *mut device,
    dma_dev: *mut device,
    managed: __SlateRecord_drm_device_h_113,
    driver: *const drm_driver,
    dev_private: *mut (),
    primary: *mut drm_minor,
    render: *mut drm_minor,
    accel: *mut drm_minor,
    registered: bool,
    master: *mut drm_master,
    driver_features: u32,
    unplugged: bool,
    anon_inode: *mut inode,
    unique: *mut u8,
    master_mutex: mutex,
    open_count: __SlateRecord_types_h_188,
    filelist_mutex: mutex,
    filelist: list_head,
    filelist_internal: list_head,
    clientlist_mutex: mutex,
    clientlist: list_head,
    client_sysrq_list: list_head,
    vblank_disable_immediate: bool,
    vblank: *mut drm_vblank_crtc,
    vblank_time_lock: spinlock,
    vbl_lock: spinlock,
    max_vblank_count: u32,
    vblank_event_list: list_head,
    event_lock: spinlock,
    num_crtcs: u32,
    mode_config: drm_mode_config,
    object_name_lock: mutex,
    object_name_idr: idr,
    vma_offset_manager: *mut drm_vma_offset_manager,
    vram_mm: *mut drm_vram_mm,
    switch_power_state: u32,
    fb_helper: *mut drm_fb_helper,
    debugfs_root: *mut dentry,
    gem_lru_mutex: mutex,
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
struct mnt_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct uts_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ipc_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct time_namespace {}

fn __drm_to_dev(drm: *const drm_device) -> *mut device {
    if !::slate_support::opaque_is_null(drm) {
        unsafe { (*drm).dev }
    } else {
        core::ptr::null_mut::<device>()
    }
}

// Helper for struct drm_device based logging.
// Helper for struct drm_device based WARNs
#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_object {
    id: u32,
    r#type: u32,
    properties: *mut drm_object_properties,
    refcount: kref,
    free_cb: Option<unsafe extern "C" fn(*mut kref)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_object_properties {
    count: i32,
    properties: [*mut drm_property; 64],
    values: [u64; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct proc_ns_operations {}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct __SlateRecord_ns_common_types_h_112 {
    __ns_ref: refcount_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_pin {}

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
struct platform_device {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_atomic_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_crtc {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_crtc_state {}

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
struct intel_display_parent_interface {}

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
union __SlateRecord_intel_display_device_h_117 {
    __slate_anon_0: __SlateRecord_intel_display_device_h_118,
    bitmap: [u64; 2],
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_device_h_118 {
    __slate_bits_0: __slate_bits::__SlateBits856U0,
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
struct intel_display_ip_ver {
    ver: u16,
    rel: u16,
    step: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct nsproxy {
    count: refcount_struct,
    uts_ns: *mut uts_namespace,
    ipc_ns: *mut ipc_namespace,
    mnt_ns: *mut mnt_namespace,
    pid_ns_for_children: *mut pid_namespace,
    net_ns: *mut net,
    time_ns: *mut time_namespace,
    time_ns_for_children: *mut time_namespace,
    cgroup_ns: *mut cgroup_namespace,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_device_h_320 {
    size: u16,
    slice_mask: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_device_h_337 {
    degamma_lut_size: u32,
    gamma_lut_size: u32,
    degamma_lut_tests: u32,
    gamma_lut_tests: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ns_tree_root {
    ns_rb: rb_root,
    ns_list_head: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i915_power_well {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_encoder {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ref_tracker {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ns_tree_node {
    ns_node: rb_node,
    ns_list_entry: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ns_tree {
    ns_id: u64,
    __ns_ref_active: __SlateRecord_types_h_188,
    ns_unified_node: ns_tree_node,
    ns_tree_node: ns_tree_node,
    ns_owner_node: ns_tree_node,
    ns_owner_root: ns_tree_root,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ns_common {
    __slate_anon_0: __SlateRecord_ns_common_types_h_112,
    ns_type: u32,
    stashed: *mut dentry,
    ops: *const proc_ns_operations,
    inum: u32,
    __slate_anon_5: ns_tree,
    ns_rcu: callback_head,
}

// MFD_EXEC implied if unset
#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {
    idr: idr,
    rcu: callback_head,
    pid_allocated: u32,
    memfd_noexec_scope: i32,
    set: ctl_table_set,
    sysctls: *mut ctl_table_header,
    child_reaper: *mut task_struct,
    pid_cachep: *mut kmem_cache,
    level: u32,
    pid_max: i32,
    parent: *mut pid_namespace,
    bacct: *mut fs_pin,
    user_ns: *mut user_namespace,
    ucounts: *mut ucounts,
    reboot: i32,
    ns: ns_common,
    work: work_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_property {
    head: list_head,
    base: drm_mode_object,
    flags: u32,
    name: [u8; 32],
    num_values: u32,
    values: *mut u64,
    dev: *mut drm_device,
    enum_list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dpll_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_property_blob {
    base: drm_mode_object,
    dev: *mut drm_device,
    head_global: list_head,
    head_file: list_head,
    length: u64,
    data: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_cdclk_config {
    cdclk: u32,
    vco: u32,
    r#ref: u32,
    bypass: u32,
    voltage_level: u8,
    joined_mbus: bool,
}

// Platform group aliases
// g45 and gm45
// mobile platforms
// discrete graphics
// Display ver 2
// Display ver 3
// Display ver 4
// Display ver 5
// Display ver 6
// Display ver 7
// Display ver 8
// Display ver 9
// Display ver 11
// Display ver 12
// Display ver 13
// Display ver 14 (based on GMD ID)
// Display ver 20 (based on GMD ID)
// Display ver 14.1 (based on GMD ID)
// Display ver 30 (based on GMD ID)
// Display ver 35 (based on GMD ID)
#[repr(C)]
#[derive(Clone, Copy)]
struct intel_display_platforms {
    __slate_anon_0: __SlateRecord_intel_display_device_h_117,
}

// Keep in alphabetical order
#[repr(C)]
#[derive(Clone, Copy)]
struct intel_display_runtime_info {
    ip: intel_display_ip_ver,
    step: i32,
    step_name: [u8; 3],
    rawclk_freq: u32,
    pipe_mask: u8,
    cpu_transcoder_mask: u16,
    port_mask: u16,
    num_sprites: [u8; 4],
    num_scalers: [u8; 4],
    fbc_mask: u8,
    has_hdcp: bool,
    has_dmc: bool,
    has_dsc: bool,
    edp_typec_support: bool,
    has_dbuf_overlap_detection: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_display_device_info {
    __runtime_defaults: intel_display_runtime_info,
    abox_mask: u8,
    dbuf: __SlateRecord_intel_display_device_h_320,
    __slate_bits_0: __slate_bits::__SlateBits859U0,
    mmio_offset: u32,
    pipe_offsets: [u32; 9],
    trans_offsets: [u32; 9],
    cursor_offsets: [u32; 4],
    color: __SlateRecord_intel_display_device_h_337,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_display_params {
    dmc_firmware_path: *mut u8,
    vbt_firmware: *mut u8,
    lvds_channel_mode: i32,
    panel_use_ssc: i32,
    vbt_sdvo_panel_type: i32,
    enable_dc: i32,
    enable_dpt: bool,
    enable_dsb: bool,
    enable_flipq: bool,
    enable_sagv: bool,
    disable_power_well: i32,
    enable_ips: bool,
    invert_brightness: i32,
    edp_vswing: i32,
    enable_dpcd_backlight: i32,
    load_detect_test: bool,
    force_reset_modeset_test: bool,
    disable_display: bool,
    verbose_state_checks: bool,
    nuclear_pageflip: bool,
    enable_dp_mst: bool,
    enable_fbc: i32,
    enable_psr: i32,
    enable_dc_balance: bool,
    enable_panel_replay: i32,
    psr_safest_params: bool,
    enable_psr2_sel_fetch: bool,
    enable_dmc_wl: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_power_domain_mask {
    bits: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dc3co_state {
    lock: mutex,
    allowed: bool,
    trigger: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_intel_dpll_mgr_h_252 {
    mplla: [u16; 10],
    mpllb: [u16; 11],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_c20pll_vdr_state {
    custom_width: u8,
    serdes_rate: u8,
    hdmi_rate: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i915_power_domains {
    initializing: bool,
    display_core_suspended: bool,
    dc3co_to_dc6: bool,
    power_well_count: i32,
    dc_state: u32,
    target_dc_state: u32,
    allowed_dc_mask: u32,
    init_wakeref: *mut ref_tracker,
    disable_wakeref: *mut ref_tracker,
    lock: mutex,
    domain_use_count: [i32; 76],
    async_put_work: delayed_work,
    async_put_wakeref: *mut ref_tracker,
    async_put_domains: [intel_power_domain_mask; 2],
    async_put_next_delay: i32,
    power_wells: *mut i915_power_well,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_intel_dpll_mgr_h_264 {
    c10: intel_c10pll_state,
    c20: intel_c20pll_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i915_reg_defs_h_12 {
    reg: u32,
}

// These macros can be used on either i915_reg_t or i915_mcr_reg_t since they're
// simply operations on the register's offset and don't care about the MCR vs
// non-MCR nature of the register.
#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dmc_wl {
    lock: spinlock,
    enabled: bool,
    taken: bool,
    refcount: refcount_struct,
    dc_state: u32,
    work: delayed_work,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_intel_dpll_mgr_h_285 {
    i9xx: i9xx_dpll_hw_state,
    hsw: hsw_dpll_hw_state,
    skl: skl_dpll_hw_state,
    bxt: bxt_dpll_hw_state,
    icl: icl_dpll_hw_state,
    mpllb: intel_mpllb_state,
    cx0pll: intel_cx0pll_state,
    ltpll: intel_lt_phy_pll_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i9xx_dpll_hw_state {
    dpll: u32,
    dpll_md: u32,
    fp0: u32,
    fp1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hsw_dpll_hw_state {
    wrpll: u32,
    spll: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct skl_dpll_hw_state {
    ctrl1: u32,
    cfgcr1: u32,
    cfgcr2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_fbc {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_global_commit {}

#[repr(C)]
#[derive(Clone, Copy)]
struct bxt_dpll_hw_state {
    ebb0: u32,
    ebb4: u32,
    pll0: u32,
    pll1: u32,
    pll2: u32,
    pll3: u32,
    pll6: u32,
    pll8: u32,
    pll9: u32,
    pll10: u32,
    pcsdw12: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct icl_dpll_hw_state {
    cfgcr0: u32,
    cfgcr1: u32,
    div0: u32,
    mg_refclkin_ctl: u32,
    mg_clktop2_coreclkctl1: u32,
    mg_clktop2_hsclkctl: u32,
    mg_pll_div0: u32,
    mg_pll_div1: u32,
    mg_pll_lf: u32,
    mg_pll_frac_lock: u32,
    mg_pll_ssc: u32,
    mg_pll_bias: u32,
    mg_pll_tdc_coldst_bias: u32,
    mg_pll_bias_mask: u32,
    mg_pll_tdc_coldst_bias_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_mpllb_state {
    clock: u32,
    ref_control: u32,
    mpllb_cp: u32,
    mpllb_div: u32,
    mpllb_div2: u32,
    mpllb_fracn1: u32,
    mpllb_fracn2: u32,
    mpllb_sscen: u32,
    mpllb_sscstep: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_c10pll_state {
    tx: u8,
    cmn: u8,
    pll: [u8; 20],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_c20pll_state {
    tx: [u16; 3],
    cmn: [u16; 4],
    __slate_anon_2: __SlateRecord_intel_dpll_mgr_h_252,
    vdr: intel_c20pll_vdr_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_cx0pll_state {
    __slate_anon_0: __SlateRecord_intel_dpll_mgr_h_264,
    lane_count: i32,
    ssc_enabled: bool,
    use_c10: bool,
    tbt_mode: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_lt_phy_pll_state {
    addr_msb: [u8; 13],
    addr_lsb: [u8; 13],
    data: [[u8; 4]; 13],
    config: [u8; 3],
    ssc_enabled: bool,
    tbt_mode: bool,
    lane_count: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dpll_hw_state {
    __slate_anon_0: __SlateRecord_intel_dpll_mgr_h_285,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dpll_state {
    pipe_mask: u8,
    hw_state: intel_dpll_hw_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dpll_info {
    name: *const u8,
    funcs: *const intel_dpll_funcs,
    id: i32,
    power_domain: u32,
    always_on: bool,
    is_alt_port_dpll: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dpll {
    state: intel_dpll_state,
    index: u8,
    active_mask: u8,
    on: bool,
    info: *const dpll_info,
    wakeref: *mut ref_tracker,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_global_state_funcs {
    atomic_duplicate_state: Option<unsafe extern "C" fn(*mut intel_global_obj) -> *mut intel_global_state>,
    atomic_destroy_state: Option<unsafe extern "C" fn(*mut intel_global_obj, *mut intel_global_state)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i915_audio_component {}

#[repr(C)]
#[derive(Clone, Copy)]
struct i915_hdcp_arbiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_audio_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_cdclk_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_cdclk_vals {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_color_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dmc {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dpll_global_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dpll_mgr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_fbdev {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_fdi_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_hotplug_irq_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_initial_plane_config {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_opregion {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_overlay {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_global_obj {
    head: list_head,
    state: *mut intel_global_state,
    funcs: *const intel_global_state_funcs,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_global_state {
    obj: *mut intel_global_obj,
    state: *mut intel_atomic_state,
    commit: *mut intel_global_commit,
    r#ref: kref,
    changed: bool,
    serialized: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fwnode_handle {
    secondary: *mut fwnode_handle,
    ops: *const fwnode_operations,
    dev: *mut device,
    suppliers: list_head,
    consumers: list_head,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fwnode_endpoint {
    port: u32,
    id: u32,
    local_fwnode: *const fwnode_handle,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_120 {
    platdev: *mut platform_device,
    irq: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fwnode_reference_args {
    fwnode: *mut fwnode_handle,
    nargs: u32,
    args: [u64; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_141 {
    nssc: i32,
    ssc: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fwnode_operations {
    get: Option<unsafe extern "C" fn(*mut fwnode_handle) -> *mut fwnode_handle>,
    put: Option<unsafe extern "C" fn(*mut fwnode_handle)>,
    device_is_available: Option<unsafe extern "C" fn(*const fwnode_handle) -> bool>,
    device_get_match_data: Option<unsafe extern "C" fn(*const fwnode_handle, *const device) -> *const ()>,
    device_dma_supported: Option<unsafe extern "C" fn(*const fwnode_handle) -> bool>,
    device_get_dma_attr: Option<unsafe extern "C" fn(*const fwnode_handle) -> u32>,
    property_present: Option<unsafe extern "C" fn(*const fwnode_handle, *const u8) -> bool>,
    property_read_bool: Option<unsafe extern "C" fn(*const fwnode_handle, *const u8) -> bool>,
    property_read_int_array: Option<unsafe extern "C" fn(*const fwnode_handle, *const u8, u32, *mut (), u64) -> i32>,
    property_read_string_array: Option<unsafe extern "C" fn(*const fwnode_handle, *const u8, *mut *const u8, u64) -> i32>,
    get_name: Option<unsafe extern "C" fn(*const fwnode_handle) -> *const u8>,
    get_name_prefix: Option<unsafe extern "C" fn(*const fwnode_handle) -> *const u8>,
    get_parent: Option<unsafe extern "C" fn(*const fwnode_handle) -> *mut fwnode_handle>,
    get_next_child_node: Option<unsafe extern "C" fn(*const fwnode_handle, *mut fwnode_handle) -> *mut fwnode_handle>,
    get_named_child_node: Option<unsafe extern "C" fn(*const fwnode_handle, *const u8) -> *mut fwnode_handle>,
    get_reference_args: Option<unsafe extern "C" fn(*const fwnode_handle, *const u8, *const u8, u32, u32, *mut fwnode_reference_args) -> i32>,
    graph_get_next_endpoint: Option<unsafe extern "C" fn(*const fwnode_handle, *mut fwnode_handle) -> *mut fwnode_handle>,
    graph_get_remote_endpoint: Option<unsafe extern "C" fn(*const fwnode_handle) -> *mut fwnode_handle>,
    graph_get_port_parent: Option<unsafe extern "C" fn(*mut fwnode_handle) -> *mut fwnode_handle>,
    graph_parse_endpoint: Option<unsafe extern "C" fn(*const fwnode_handle, *mut fwnode_endpoint) -> i32>,
    iomap: Option<unsafe extern "C" fn(*mut fwnode_handle, i32) -> *mut ()>,
    irq_get: Option<unsafe extern "C" fn(*const fwnode_handle, u32) -> i32>,
    add_links: Option<unsafe extern "C" fn(*mut fwnode_handle) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ilk_wm_values {
    wm_pipe: [u32; 3],
    wm_lp: [u32; 3],
    wm_lp_spr: [u32; 3],
    enable_fbc_wm: bool,
    partitioning: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_170 {
    last_jiffies: u64,
    count: i32,
    blocked_count: i32,
    state: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct g4x_pipe_wm {
    plane: [u16; 8],
    fbc: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sdvo_device_mapping {
    initialized: u8,
    dvo_port: u8,
    target_addr: u8,
    dvo_wiring: u8,
    i2c_pin: u8,
    ddc_pin: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct g4x_sr_wm {
    plane: u16,
    cursor: u16,
    fbc: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_intel_display_core_h_280 {
    hw: ilk_wm_values,
    vlv: vlv_wm_values,
    g4x: g4x_wm_values,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_314 {
    any_task_allowed: bool,
    allowed_task: *mut task_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_319 {
    lock: mutex,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_324 {
    obj: intel_global_obj,
    max: [intel_bw_info; 6],
    psf_bw: [u32; 3],
    peakbw: [u32; 8],
    num_qgv_points: u8,
    num_psf_gv_points: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_bw_info {
    deratedbw: [u32; 8],
    num_planes: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_340 {
    funcs: *const intel_cdclk_funcs,
    hw: intel_cdclk_config,
    table: *const intel_cdclk_vals,
    obj: intel_global_obj,
    max_cdclk_freq: u32,
    max_dotclk_freq: u32,
    skl_preferred_vco_freq: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_357 {
    funcs: *const intel_color_funcs,
    glk_linear_degamma_lut: *mut drm_property_blob,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_364 {
    enabled_slices: u8,
    obj: intel_global_obj,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_371 {
    obj: intel_global_obj,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_375 {
    phy_lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_383 {
    dmc: *mut intel_dmc,
    wakeref: *mut ref_tracker,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_388 {
    mmio_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_393 {
    info: *const dram_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vlv_wm_ddl_values {
    plane: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_397 {
    instances: [*mut intel_fbc; 4],
    sys_cache: sys_cache_cfg,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sys_cache_cfg {
    lock: mutex,
    id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_408 {
    fbdev: *mut intel_fbdev,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_413 {
    funcs: *const intel_fdi_funcs,
    pll_freq: u32,
    rx_config: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_421 {
    obj_list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_425 {
    mmio_base: u32,
    mutex: mutex,
    bus: [*mut intel_gmbus; 15],
    wait_queue: wait_queue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_gmbus {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_443 {
    arbiter: *mut i915_hdcp_arbiter,
    comp_added: bool,
    gsc_context: *mut intel_hdcp_gsc_context,
    hdcp_mutex: mutex,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_hdcp_gsc_context {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_457 {
    state: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_467 {
    __device_info: *const intel_display_device_info,
    __runtime_info: intel_display_runtime_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_475 {
    false_color: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_479 {
    funcs: *const intel_display_irq_funcs,
    lock: spinlock,
    vlv_display_irqs_enabled: bool,
    vblank_enabled: u8,
    vblank_enable_count: i32,
    vblank_status_last_notified: bool,
    vblank_notify_work: work_struct,
    vlv_imr_mask: u32,
    ilk_de_imr_mask: u32,
    de_pipe_imr_mask: [u32; 4],
    pipestat_irq_mask: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_display_irq_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_521 {
    funcs: *const intel_modeset_funcs,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_526 {
    linetime: [u16; 4],
    disable: [bool; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_532 {
    waitqueue: wait_queue_head,
    lock: mutex,
    obj: intel_global_obj,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_541 {
    domains: i915_power_domains,
    dc3co: intel_dc3co_state,
    chv_phy_control: u32,
    chv_phy_assert: [bool; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_553 {
    mmio_base: u32,
    mutex: mutex,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_560 {
    broadcast_rgb: *mut drm_property,
    force_audio: *mut drm_property,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_565 {
    mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_569 {
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_573 {
    modeset_state: *mut drm_atomic_commit,
    reset_ctx: drm_modeset_acquire_ctx,
    saveDSPARB: u32,
    saveSWF0: [u32; 16],
    saveSWF1: [u32; 16],
    saveSWF3: [u32; 3],
    saveGCDGMBUS: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_585 {
    status: u32,
    block_time_us: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_596 {
    lock: mutex,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_601 {
    phy_failed_calibration: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_609 {
    chv_dpll_md: [u32; 4],
    bxt_phy_grc: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_619 {
    hpll_freq: u32,
    czclk_freq: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_core_h_624 {
    modeset: *mut workqueue_struct,
    flip: *mut workqueue_struct,
    cleanup: *mut workqueue_struct,
    unordered: *mut workqueue_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_tunnel_mgr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_i915_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_runtime_pm {}

#[repr(C)]
#[derive(Clone, Copy)]
struct vlv_wm_values {
    pipe: [g4x_pipe_wm; 3],
    sr: g4x_sr_wm,
    ddl: [vlv_wm_ddl_values; 3],
    level: u8,
    cxsr: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_gt {}

#[repr(C)]
#[derive(Clone, Copy)]
struct g4x_wm_values {
    pipe: [g4x_pipe_wm; 2],
    sr: g4x_sr_wm,
    hpll: g4x_sr_wm,
    cxsr: bool,
    hpll_en: bool,
    fbc_en: bool,
}

// Amount of PSF GV points, BSpec precisely defines this
#[repr(C)]
#[derive(Clone, Copy)]
struct intel_modeset_funcs {
    get_pipe_config: Option<unsafe extern "C" fn(*mut intel_crtc, *mut intel_crtc_state) -> bool>,
    get_initial_plane_config: Option<unsafe extern "C" fn(*mut intel_crtc, *mut intel_initial_plane_config)>,
    fixup_initial_plane_config: Option<unsafe extern "C" fn(*mut intel_crtc, *const intel_initial_plane_config) -> bool>,
    crtc_enable: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_crtc)>,
    crtc_disable: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_crtc)>,
    commit_modeset_enables: Option<unsafe extern "C" fn(*mut intel_atomic_state)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_wm_funcs {
    update_wm: Option<unsafe extern "C" fn(*mut intel_display)>,
    compute_watermarks: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_crtc) -> i32>,
    initial_watermarks: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_crtc)>,
    atomic_update_watermarks: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_crtc)>,
    optimize_watermarks: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_crtc)>,
    compute_global_watermarks: Option<unsafe extern "C" fn(*mut intel_atomic_state) -> i32>,
    get_hw_state: Option<unsafe extern "C" fn(*mut intel_display)>,
    sanitize: Option<unsafe extern "C" fn(*mut intel_display)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_audio_state {
    encoder: *mut intel_encoder,
    eld: [u8; 128],
    needs_cpu_transcoder_id: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i915_mmio_range {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_uncore_forcewake_domain {
    uncore: *mut intel_uncore,
    id: u32,
    mask: u32,
    wake_count: u32,
    active: bool,
    timer: hrtimer,
    reg_set: *mut u32,
    reg_ack: *mut u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_audio {
    funcs: *const intel_audio_funcs,
    component: *mut i915_audio_component,
    component_registered: bool,
    mutex: mutex,
    power_refcount: i32,
    freq_cntrl: u32,
    state: [intel_audio_state; 9],
    lpe: __SlateRecord_intel_display_core_h_120,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dpll_global {
    funcs: *const intel_dpll_global_funcs,
    lock: mutex,
    num_dpll: i32,
    dplls: [intel_dpll; 9],
    mgr: *const intel_dpll_mgr,
    ref_clks: __SlateRecord_intel_display_core_h_141,
    pch_ssc_use: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_50 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_52 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_272_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_272_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_272_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_272_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_272_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_272_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_272_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_272_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_272_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_272_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_277_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_277_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_277_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_277_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_277_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_277_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_277_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_277_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_277_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_277_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_285 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_289_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_289_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_289_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_289_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_289_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_289_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_289_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_289_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_289_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_289_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_301 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_305_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_305_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_305_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_305_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_305_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_305_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_305_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_305_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_305_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_305_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_317_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_317_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_317_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_317_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_317_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_317_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_317_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_317_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_317_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_317_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_325_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_325_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_325_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_325_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_325_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_325_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_325_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_325_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_325_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_325_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_331_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_331_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_331_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_331_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_331_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_331_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_331_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_331_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_331_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_331_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_336_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_336_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_336_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_336_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_336_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_336_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_336_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_336_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_336_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_336_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_344 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_348_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_348_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_348_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_348_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_348_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_348_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_348_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_348_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_348_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_348_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_360 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_364_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_364_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_364_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_364_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_364_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_364_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_364_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_364_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_364_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_364_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_376_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_376_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_376_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_376_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_376_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_376_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_376_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_376_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_376_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_376_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_384_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_384_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_384_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_384_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_384_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_384_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_384_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_384_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_384_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_384_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_529 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_764_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_764_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_764_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_764_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_764_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_764_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_764_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_764_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_764_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_764_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_796_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_796_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_796_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_796_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_796_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_796_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_796_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_796_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_796_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_796_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_797_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_797_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_797_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_797_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_797_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_797_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_797_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_797_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_797_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_797_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_808_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_808_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_808_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_808_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_808_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_808_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_808_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_808_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_808_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_808_14 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_812_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_812_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_812_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_812_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_812_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_812_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_812_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_812_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_812_13 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dram_c_812_14 {}

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const HRTIMER_MODE_ABS: u32 = 0;

const DRM_UT_KMS: u32 = 2;

const INTEL_DISPLAY_WA_16030862157: u32 = 27;

const INTEL_DRAM_UNKNOWN: u32 = 0;

const INTEL_DRAM_DDR2: u32 = 1;

const INTEL_DRAM_DDR3: u32 = 2;

const INTEL_DRAM_DDR4: u32 = 3;

const INTEL_DRAM_LPDDR3: u32 = 4;

const INTEL_DRAM_LPDDR4: u32 = 5;

const INTEL_DRAM_DDR5: u32 = 6;

const INTEL_DRAM_LPDDR5: u32 = 7;

const INTEL_DRAM_GDDR: u32 = 8;

const INTEL_DRAM_GDDR_ECC: u32 = 9;

const __INTEL_DRAM_TYPE_MAX: u32 = 10;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits280U0 {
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
    pub struct __SlateBits68U0 {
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
    pub struct __SlateBits68U1 {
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
    pub struct __SlateBits283U0 {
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
    pub struct __SlateBits68U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits103U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits121U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits397U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits612U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits447U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits449U0 {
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
    pub struct __SlateBits102U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits474U0 {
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
    pub struct __SlateBits471U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits474U1 {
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
    pub struct __SlateBits474U2 {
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
    pub struct __SlateBits474U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u32, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits668U0 {
        #[bits(18)]
        pub lineno: u32,
        #[bits(6)]
        pub class_id: u32,
        #[bits(8)]
        pub flags: u32,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits856U0 {
        pub bytes: [u8; 9],
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits859U0 {
        #[bits(1)]
        pub cursor_needs_physical: u8,
        #[bits(1)]
        pub has_cdclk_crawl: u8,
        #[bits(1)]
        pub has_cdclk_squash: u8,
        #[bits(1)]
        pub has_ddi: u8,
        #[bits(1)]
        pub has_dp_mst: u8,
        #[bits(1)]
        pub has_dsb: u8,
        #[bits(1)]
        pub has_fpga_dbg: u8,
        #[bits(1)]
        pub has_gmch: u8,
        #[bits(1)]
        pub has_hotplug: u8,
        #[bits(1)]
        pub has_hti: u8,
        #[bits(1)]
        pub has_ipc: u8,
        #[bits(1)]
        pub has_overlay: u8,
        #[bits(1)]
        pub has_psr: u8,
        #[bits(1)]
        pub has_psr_hw_tracking: u8,
        #[bits(1)]
        pub overlay_needs_physical: u8,
        #[bits(1)]
        pub supports_tv: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits939U0 {
        #[bits(1)]
        pub int_tv_support: u32,
        #[bits(1)]
        pub int_crt_support: u32,
        #[bits(1)]
        pub lvds_use_ssc: u32,
        #[bits(1)]
        pub int_lvds_support: u32,
        #[bits(1)]
        pub display_clock_mode: u32,
        #[bits(1)]
        pub fdi_rx_polarity_inverted: u32,
        #[bits(2, access = na)]
        pub __slate_pad_6: u8,
    }
}

impl __slate_bits::__SlateBits103U0 {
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

impl __slate_bits::__SlateBits102U0 {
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

impl __slate_bits::__SlateBits856U0 {
    const fn __get_g4x(&self) -> u64 {
        bitint::load_bits(&self.bytes, 0, 1) as u64
    }
    const fn __set_g4x(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 0, 1, value as u128)
    }
    const fn __get_mobile(&self) -> u64 {
        bitint::load_bits(&self.bytes, 1, 1) as u64
    }
    const fn __set_mobile(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 1, 1, value as u128)
    }
    const fn __get_dgfx(&self) -> u64 {
        bitint::load_bits(&self.bytes, 2, 1) as u64
    }
    const fn __set_dgfx(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 2, 1, value as u128)
    }
    const fn __get_i830(&self) -> u64 {
        bitint::load_bits(&self.bytes, 3, 1) as u64
    }
    const fn __set_i830(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 3, 1, value as u128)
    }
    const fn __get_i845g(&self) -> u64 {
        bitint::load_bits(&self.bytes, 4, 1) as u64
    }
    const fn __set_i845g(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 4, 1, value as u128)
    }
    const fn __get_i85x(&self) -> u64 {
        bitint::load_bits(&self.bytes, 5, 1) as u64
    }
    const fn __set_i85x(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 5, 1, value as u128)
    }
    const fn __get_i865g(&self) -> u64 {
        bitint::load_bits(&self.bytes, 6, 1) as u64
    }
    const fn __set_i865g(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 6, 1, value as u128)
    }
    const fn __get_i915g(&self) -> u64 {
        bitint::load_bits(&self.bytes, 7, 1) as u64
    }
    const fn __set_i915g(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 7, 1, value as u128)
    }
    const fn __get_i915gm(&self) -> u64 {
        bitint::load_bits(&self.bytes, 8, 1) as u64
    }
    const fn __set_i915gm(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 8, 1, value as u128)
    }
    const fn __get_i945g(&self) -> u64 {
        bitint::load_bits(&self.bytes, 9, 1) as u64
    }
    const fn __set_i945g(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 9, 1, value as u128)
    }
    const fn __get_i945gm(&self) -> u64 {
        bitint::load_bits(&self.bytes, 10, 1) as u64
    }
    const fn __set_i945gm(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 10, 1, value as u128)
    }
    const fn __get_g33(&self) -> u64 {
        bitint::load_bits(&self.bytes, 11, 1) as u64
    }
    const fn __set_g33(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 11, 1, value as u128)
    }
    const fn __get_pineview(&self) -> u64 {
        bitint::load_bits(&self.bytes, 12, 1) as u64
    }
    const fn __set_pineview(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 12, 1, value as u128)
    }
    const fn __get_i965g(&self) -> u64 {
        bitint::load_bits(&self.bytes, 13, 1) as u64
    }
    const fn __set_i965g(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 13, 1, value as u128)
    }
    const fn __get_i965gm(&self) -> u64 {
        bitint::load_bits(&self.bytes, 14, 1) as u64
    }
    const fn __set_i965gm(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 14, 1, value as u128)
    }
    const fn __get_g45(&self) -> u64 {
        bitint::load_bits(&self.bytes, 15, 1) as u64
    }
    const fn __set_g45(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 15, 1, value as u128)
    }
    const fn __get_gm45(&self) -> u64 {
        bitint::load_bits(&self.bytes, 16, 1) as u64
    }
    const fn __set_gm45(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 16, 1, value as u128)
    }
    const fn __get_ironlake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 17, 1) as u64
    }
    const fn __set_ironlake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 17, 1, value as u128)
    }
    const fn __get_sandybridge(&self) -> u64 {
        bitint::load_bits(&self.bytes, 18, 1) as u64
    }
    const fn __set_sandybridge(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 18, 1, value as u128)
    }
    const fn __get_ivybridge(&self) -> u64 {
        bitint::load_bits(&self.bytes, 19, 1) as u64
    }
    const fn __set_ivybridge(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 19, 1, value as u128)
    }
    const fn __get_valleyview(&self) -> u64 {
        bitint::load_bits(&self.bytes, 20, 1) as u64
    }
    const fn __set_valleyview(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 20, 1, value as u128)
    }
    const fn __get_haswell(&self) -> u64 {
        bitint::load_bits(&self.bytes, 21, 1) as u64
    }
    const fn __set_haswell(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 21, 1, value as u128)
    }
    const fn __get_haswell_ult(&self) -> u64 {
        bitint::load_bits(&self.bytes, 22, 1) as u64
    }
    const fn __set_haswell_ult(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 22, 1, value as u128)
    }
    const fn __get_haswell_ulx(&self) -> u64 {
        bitint::load_bits(&self.bytes, 23, 1) as u64
    }
    const fn __set_haswell_ulx(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 23, 1, value as u128)
    }
    const fn __get_broadwell(&self) -> u64 {
        bitint::load_bits(&self.bytes, 24, 1) as u64
    }
    const fn __set_broadwell(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 24, 1, value as u128)
    }
    const fn __get_broadwell_ult(&self) -> u64 {
        bitint::load_bits(&self.bytes, 25, 1) as u64
    }
    const fn __set_broadwell_ult(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 25, 1, value as u128)
    }
    const fn __get_broadwell_ulx(&self) -> u64 {
        bitint::load_bits(&self.bytes, 26, 1) as u64
    }
    const fn __set_broadwell_ulx(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 26, 1, value as u128)
    }
    const fn __get_cherryview(&self) -> u64 {
        bitint::load_bits(&self.bytes, 27, 1) as u64
    }
    const fn __set_cherryview(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 27, 1, value as u128)
    }
    const fn __get_skylake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 28, 1) as u64
    }
    const fn __set_skylake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 28, 1, value as u128)
    }
    const fn __get_skylake_ult(&self) -> u64 {
        bitint::load_bits(&self.bytes, 29, 1) as u64
    }
    const fn __set_skylake_ult(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 29, 1, value as u128)
    }
    const fn __get_skylake_ulx(&self) -> u64 {
        bitint::load_bits(&self.bytes, 30, 1) as u64
    }
    const fn __set_skylake_ulx(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 30, 1, value as u128)
    }
    const fn __get_broxton(&self) -> u64 {
        bitint::load_bits(&self.bytes, 31, 1) as u64
    }
    const fn __set_broxton(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 31, 1, value as u128)
    }
    const fn __get_kabylake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 32, 1) as u64
    }
    const fn __set_kabylake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 32, 1, value as u128)
    }
    const fn __get_kabylake_ult(&self) -> u64 {
        bitint::load_bits(&self.bytes, 33, 1) as u64
    }
    const fn __set_kabylake_ult(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 33, 1, value as u128)
    }
    const fn __get_kabylake_ulx(&self) -> u64 {
        bitint::load_bits(&self.bytes, 34, 1) as u64
    }
    const fn __set_kabylake_ulx(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 34, 1, value as u128)
    }
    const fn __get_geminilake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 35, 1) as u64
    }
    const fn __set_geminilake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 35, 1, value as u128)
    }
    const fn __get_coffeelake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 36, 1) as u64
    }
    const fn __set_coffeelake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 36, 1, value as u128)
    }
    const fn __get_coffeelake_ult(&self) -> u64 {
        bitint::load_bits(&self.bytes, 37, 1) as u64
    }
    const fn __set_coffeelake_ult(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 37, 1, value as u128)
    }
    const fn __get_coffeelake_ulx(&self) -> u64 {
        bitint::load_bits(&self.bytes, 38, 1) as u64
    }
    const fn __set_coffeelake_ulx(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 38, 1, value as u128)
    }
    const fn __get_cometlake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 39, 1) as u64
    }
    const fn __set_cometlake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 39, 1, value as u128)
    }
    const fn __get_cometlake_ult(&self) -> u64 {
        bitint::load_bits(&self.bytes, 40, 1) as u64
    }
    const fn __set_cometlake_ult(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 40, 1, value as u128)
    }
    const fn __get_cometlake_ulx(&self) -> u64 {
        bitint::load_bits(&self.bytes, 41, 1) as u64
    }
    const fn __set_cometlake_ulx(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 41, 1, value as u128)
    }
    const fn __get_icelake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 42, 1) as u64
    }
    const fn __set_icelake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 42, 1, value as u128)
    }
    const fn __get_icelake_port_f(&self) -> u64 {
        bitint::load_bits(&self.bytes, 43, 1) as u64
    }
    const fn __set_icelake_port_f(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 43, 1, value as u128)
    }
    const fn __get_jasperlake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 44, 1) as u64
    }
    const fn __set_jasperlake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 44, 1, value as u128)
    }
    const fn __get_elkhartlake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 45, 1) as u64
    }
    const fn __set_elkhartlake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 45, 1, value as u128)
    }
    const fn __get_tigerlake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 46, 1) as u64
    }
    const fn __set_tigerlake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 46, 1, value as u128)
    }
    const fn __get_tigerlake_uy(&self) -> u64 {
        bitint::load_bits(&self.bytes, 47, 1) as u64
    }
    const fn __set_tigerlake_uy(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 47, 1, value as u128)
    }
    const fn __get_rocketlake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 48, 1) as u64
    }
    const fn __set_rocketlake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 48, 1, value as u128)
    }
    const fn __get_dg1(&self) -> u64 {
        bitint::load_bits(&self.bytes, 49, 1) as u64
    }
    const fn __set_dg1(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 49, 1, value as u128)
    }
    const fn __get_alderlake_s(&self) -> u64 {
        bitint::load_bits(&self.bytes, 50, 1) as u64
    }
    const fn __set_alderlake_s(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 50, 1, value as u128)
    }
    const fn __get_alderlake_s_raptorlake_s(&self) -> u64 {
        bitint::load_bits(&self.bytes, 51, 1) as u64
    }
    const fn __set_alderlake_s_raptorlake_s(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 51, 1, value as u128)
    }
    const fn __get_alderlake_p(&self) -> u64 {
        bitint::load_bits(&self.bytes, 52, 1) as u64
    }
    const fn __set_alderlake_p(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 52, 1, value as u128)
    }
    const fn __get_alderlake_p_alderlake_n(&self) -> u64 {
        bitint::load_bits(&self.bytes, 53, 1) as u64
    }
    const fn __set_alderlake_p_alderlake_n(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 53, 1, value as u128)
    }
    const fn __get_alderlake_p_raptorlake_p(&self) -> u64 {
        bitint::load_bits(&self.bytes, 54, 1) as u64
    }
    const fn __set_alderlake_p_raptorlake_p(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 54, 1, value as u128)
    }
    const fn __get_alderlake_p_raptorlake_u(&self) -> u64 {
        bitint::load_bits(&self.bytes, 55, 1) as u64
    }
    const fn __set_alderlake_p_raptorlake_u(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 55, 1, value as u128)
    }
    const fn __get_dg2(&self) -> u64 {
        bitint::load_bits(&self.bytes, 56, 1) as u64
    }
    const fn __set_dg2(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 56, 1, value as u128)
    }
    const fn __get_dg2_g10(&self) -> u64 {
        bitint::load_bits(&self.bytes, 57, 1) as u64
    }
    const fn __set_dg2_g10(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 57, 1, value as u128)
    }
    const fn __get_dg2_g11(&self) -> u64 {
        bitint::load_bits(&self.bytes, 58, 1) as u64
    }
    const fn __set_dg2_g11(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 58, 1, value as u128)
    }
    const fn __get_dg2_g12(&self) -> u64 {
        bitint::load_bits(&self.bytes, 59, 1) as u64
    }
    const fn __set_dg2_g12(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 59, 1, value as u128)
    }
    const fn __get_meteorlake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 60, 1) as u64
    }
    const fn __set_meteorlake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 60, 1, value as u128)
    }
    const fn __get_meteorlake_u(&self) -> u64 {
        bitint::load_bits(&self.bytes, 61, 1) as u64
    }
    const fn __set_meteorlake_u(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 61, 1, value as u128)
    }
    const fn __get_lunarlake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 62, 1) as u64
    }
    const fn __set_lunarlake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 62, 1, value as u128)
    }
    const fn __get_battlemage(&self) -> u64 {
        bitint::load_bits(&self.bytes, 63, 1) as u64
    }
    const fn __set_battlemage(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 63, 1, value as u128)
    }
    const fn __get_pantherlake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 64, 1) as u64
    }
    const fn __set_pantherlake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 64, 1, value as u128)
    }
    const fn __get_pantherlake_wildcatlake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 65, 1) as u64
    }
    const fn __set_pantherlake_wildcatlake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 65, 1, value as u128)
    }
    const fn __get_novalake(&self) -> u64 {
        bitint::load_bits(&self.bytes, 66, 1) as u64
    }
    const fn __set_novalake(&mut self, value: u64) {
        bitint::store_bits(&mut self.bytes, 66, 1, value as u128)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_frontbuffer_tracking {
    lock: spinlock,
    busy_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_hotplug {
    funcs: *const intel_hotplug_irq_funcs,
    hotplug_work: delayed_work,
    hpd: *const u32,
    pch_hpd: *const u32,
    stats: [__SlateRecord_intel_display_core_h_170; 15],
    event_bits: u32,
    retry_bits: u32,
    reenable_work: delayed_work,
    long_hpd_pin_mask: u32,
    short_hpd_pin_mask: u32,
    dig_port_work: work_struct,
    poll_init_work: work_struct,
    poll_enabled: bool,
    detection_work_enabled: bool,
    hpd_storm_threshold: u32,
    hpd_short_storm_enabled: u8,
    oob_hotplug_last_state: u64,
    dp_wq: *mut workqueue_struct,
    ignore_long_hpd: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_vbt_data {
    version: u16,
    __slate_bits_0: __slate_bits::__SlateBits939U0,
    lvds_ssc_freq: i32,
    orientation: i32,
    override_afc_startup: bool,
    override_afc_startup_val: u8,
    crt_ddc_pin: i32,
    display_devices: list_head,
    bdb_blocks: list_head,
    sdvo_mappings: [sdvo_device_mapping; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_wm {
    funcs: *const intel_wm_funcs,
    pri_latency: [u16; 5],
    spr_latency: [u16; 5],
    cur_latency: [u16; 5],
    skl_latency: [u16; 8],
    __slate_anon_5: __SlateRecord_intel_display_core_h_280,
    num_levels: u8,
    wm_mutex: mutex,
    ipc_enabled: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_display {
    drm: *mut drm_device,
    platform: intel_display_platforms,
    pch_type: i32,
    parent: *const intel_display_parent_interface,
    pipe_list: list_head,
    access: __SlateRecord_intel_display_core_h_314,
    backlight: __SlateRecord_intel_display_core_h_319,
    bw: __SlateRecord_intel_display_core_h_324,
    cdclk: __SlateRecord_intel_display_core_h_340,
    color: __SlateRecord_intel_display_core_h_357,
    dbuf: __SlateRecord_intel_display_core_h_364,
    dbuf_bw: __SlateRecord_intel_display_core_h_371,
    dkl: __SlateRecord_intel_display_core_h_375,
    dmc: __SlateRecord_intel_display_core_h_383,
    dsi: __SlateRecord_intel_display_core_h_388,
    dram: __SlateRecord_intel_display_core_h_393,
    fbc: __SlateRecord_intel_display_core_h_397,
    fbdev: __SlateRecord_intel_display_core_h_408,
    fdi: __SlateRecord_intel_display_core_h_413,
    global: __SlateRecord_intel_display_core_h_421,
    gmbus: __SlateRecord_intel_display_core_h_425,
    hdcp: __SlateRecord_intel_display_core_h_443,
    hti: __SlateRecord_intel_display_core_h_457,
    info: __SlateRecord_intel_display_core_h_467,
    ips: __SlateRecord_intel_display_core_h_475,
    irq: __SlateRecord_intel_display_core_h_479,
    modeset: __SlateRecord_intel_display_core_h_521,
    pkgc: __SlateRecord_intel_display_core_h_526,
    pmdemand: __SlateRecord_intel_display_core_h_532,
    power: __SlateRecord_intel_display_core_h_541,
    pps: __SlateRecord_intel_display_core_h_553,
    properties: __SlateRecord_intel_display_core_h_560,
    quirks: __SlateRecord_intel_display_core_h_565,
    reset: __SlateRecord_intel_display_core_h_569,
    restore: __SlateRecord_intel_display_core_h_573,
    sagv: __SlateRecord_intel_display_core_h_585,
    sbi: __SlateRecord_intel_display_core_h_596,
    snps: __SlateRecord_intel_display_core_h_601,
    state: __SlateRecord_intel_display_core_h_609,
    vlv_clock: __SlateRecord_intel_display_core_h_619,
    wq: __SlateRecord_intel_display_core_h_624,
    dp_tunnel_mgr: *mut drm_dp_tunnel_mgr,
    audio: intel_audio,
    dpll: intel_dpll_global,
    fb_tracking: intel_frontbuffer_tracking,
    hotplug: intel_hotplug,
    opregion: *mut intel_opregion,
    overlay: *mut intel_overlay,
    params: intel_display_params,
    vbt: intel_vbt_data,
    wl: intel_dmc_wl,
    wm: intel_wm,
    psr_dc5_dc6_wa_work: work_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_uncore_mmio_debug {
    lock: spinlock,
    unclaimed_mmio_check: i32,
    saved_mmio_check: i32,
    suspend_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_uncore_fw_get {
    force_wake_get: Option<unsafe extern "C" fn(*mut intel_uncore, u32)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_uncore_funcs {
    read_fw_domains: Option<unsafe extern "C" fn(*mut intel_uncore, __SlateRecord_i915_reg_defs_h_12) -> u32>,
    write_fw_domains: Option<unsafe extern "C" fn(*mut intel_uncore, __SlateRecord_i915_reg_defs_h_12) -> u32>,
    mmio_readb: Option<unsafe extern "C" fn(*mut intel_uncore, __SlateRecord_i915_reg_defs_h_12, bool) -> u8>,
    mmio_readw: Option<unsafe extern "C" fn(*mut intel_uncore, __SlateRecord_i915_reg_defs_h_12, bool) -> u16>,
    mmio_readl: Option<unsafe extern "C" fn(*mut intel_uncore, __SlateRecord_i915_reg_defs_h_12, bool) -> u32>,
    mmio_readq: Option<unsafe extern "C" fn(*mut intel_uncore, __SlateRecord_i915_reg_defs_h_12, bool) -> u64>,
    mmio_writeb: Option<unsafe extern "C" fn(*mut intel_uncore, __SlateRecord_i915_reg_defs_h_12, u8, bool)>,
    mmio_writew: Option<unsafe extern "C" fn(*mut intel_uncore, __SlateRecord_i915_reg_defs_h_12, u16, bool)>,
    mmio_writel: Option<unsafe extern "C" fn(*mut intel_uncore, __SlateRecord_i915_reg_defs_h_12, u32, bool)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_forcewake_range {
    start: u32,
    end: u32,
    domains: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_uncore {
    regs: *mut (),
    i915: *mut drm_i915_private,
    gt: *mut intel_gt,
    rpm: *mut intel_runtime_pm,
    lock: spinlock,
    gsi_offset: u32,
    flags: u32,
    fw_domains_table: *const intel_forcewake_range,
    fw_domains_table_entries: u32,
    shadowed_reg_table: *const i915_mmio_range,
    shadowed_reg_table_entries: u32,
    pmic_bus_access_nb: notifier_block,
    fw_get_funcs: *const intel_uncore_fw_get,
    funcs: intel_uncore_funcs,
    fifo_count: u32,
    fw_domains: u32,
    fw_domains_active: u32,
    fw_domains_timer: u32,
    fw_domains_saved: u32,
    fw_domain: [*mut intel_uncore_forcewake_domain; 16],
    user_forcewake_count: u32,
    debug: *mut intel_uncore_mmio_debug,
}

// register access functions
fn intel_uncore_read(
    uncore: *mut intel_uncore,
    reg: __SlateRecord_i915_reg_defs_h_12,
) -> u32 {
    unsafe { (*uncore).funcs.mmio_readl.unwrap()(uncore, reg, true) }
}

// These are untraced mmio-accessors that are only valid to be used inside
// critical sections, such as inside IRQ handlers, where forcewake is explicitly
// controlled.
//
// Think twice, and think again, before using these.
//
// As an example, these accessors can possibly be used between:
//
// spin_lock_irq(&uncore->lock);
// intel_uncore_forcewake_get__locked();
//
// and
//
// intel_uncore_forcewake_put__locked();
// spin_unlock_irq(&uncore->lock);
//
//
// Note: some registers may not need forcewake held, so
// intel_uncore_forcewake_{get,put} can be omitted, see
// intel_uncore_forcewake_for_reg().
//
// Certain architectures will die if the same cacheline is concurrently accessed
// by different clients (e.g. on Ivybridge). Access to registers should
// therefore generally be serialised, by either the dev_priv->uncore.lock or
// a more localised lock guarding all access to that bank of registers.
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
fn __to_uncore(display: *mut intel_display) -> *mut intel_uncore {
    unsafe { to_intel_uncore((*display).drm) }
}

fn intel_de_read(
    display: *mut intel_display,
    reg: __SlateRecord_i915_reg_defs_h_12,
) -> u32 {
    let mut val: u32 = 0;
    unsafe { intel_dmc_wl_get(display, reg) };
    val = intel_uncore_read(__to_uncore(display), reg);
    unsafe { intel_dmc_wl_put(display, reg) };
    val
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dram_info {
    r#type: u32,
    fsb_freq: u32,
    mem_freq: u32,
    num_channels: u8,
    num_qgv_points: u8,
    num_psf_gv_points: u8,
    ecc_impacting_de_bw: bool,
    symmetric_memory: bool,
    has_16gb_dimms: bool,
}

#[unsafe(no_mangle)]
extern "C" fn intel_dram_type_str(mut r#type: u32) -> *const u8 {
    if ARRAY_SIZE__19!() != (__INTEL_DRAM_TYPE_MAX as u64) {
        unsafe { __compiletime_assert_556() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (r#type as u64) >= ARRAY_SIZE__5!() {
        r#type = INTEL_DRAM_UNKNOWN;
    }
    str.0[r#type as usize]
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dram_dimm_info {
    size: u16,
    width: u8,
    ranks: u8,
}

impl dram_dimm_info {
    const ZERO: Self = Self {
        size: 0u16,
        width: 0u8,
        ranks: 0u8,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dram_channel_info {
    dimm_l: dram_dimm_info,
    dimm_s: dram_dimm_info,
    ranks: u8,
    is_16gb_dimm: bool,
}

static str: __SlateAlign16<[*const u8; 10]> = __SlateAlign16(
    [
        c"UNKNOWN".as_ptr() as *const u8,
        c"DDR2".as_ptr() as *const u8,
        c"DDR3".as_ptr() as *const u8,
        c"DDR4".as_ptr() as *const u8,
        c"LPDDR3".as_ptr() as *const u8,
        c"LPDDR4".as_ptr() as *const u8,
        c"DDR5".as_ptr() as *const u8,
        c"LPDDR5".as_ptr() as *const u8,
        c"GDDR".as_ptr() as *const u8,
        c"GDDR_ECC".as_ptr() as *const u8,
    ],
);

fn pnv_dram_type(display: *mut intel_display) -> u32 {
    let mut __slate_compound_0: __SlateRecord_i915_reg_defs_h_12 = unsafe {
        core::mem::zeroed()
    };
    (if (unsafe {
        intel_mchbar_read(
            display,
            *{
                __slate_compound_0 = __SlateRecord_i915_reg_defs_h_12 {
                    reg: 0x10000i32.wrapping_add(0x1a8i32) as u32,
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            },
        )
    }) & (CSHRDDR3CTL_DDR3 as u32) != 0 {
        INTEL_DRAM_DDR3 as i32
    } else {
        INTEL_DRAM_DDR2 as i32
    }) as u32
}

fn pnv_mem_freq(display: *mut intel_display) -> u32 {
    let mut __slate_compound_0: __SlateRecord_i915_reg_defs_h_12 = unsafe {
        core::mem::zeroed()
    };
    let mut tmp: u32 = 0;
    tmp = unsafe {
        intel_mchbar_read(
            display,
            *{
                __slate_compound_0 = __SlateRecord_i915_reg_defs_h_12 {
                    reg: 0x10000i32.wrapping_add(0xc00i32) as u32,
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            },
        )
    };
    match tmp & (CLKCFG_MEM_MASK as u32) {
        16 => {
            return 533333;
        }
        32 => {
            return 666667;
        }
        48 => {
            return 800000;
        }
        _ => {}
    }
    0
}

fn ilk_mem_freq(display: *mut intel_display) -> u32 {
    let mut __slate_compound_0: __SlateRecord_i915_reg_defs_h_12 = unsafe {
        core::mem::zeroed()
    };
    let mut ddrpll: u16 = 0;
    ddrpll = unsafe {
        intel_mchbar_read16(
            display,
            *{
                __slate_compound_0 = __SlateRecord_i915_reg_defs_h_12 {
                    reg: 0x10000i32.wrapping_add(0x2c20i32) as u32,
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            },
        )
    };
    match (ddrpll as i32) & 0xff {
        0xc => {
            return 800000;
        }
        0x10 => {
            return 1066667;
        }
        0x14 => {
            return 1333333;
        }
        0x18 => {
            return 1600000;
        }
        _ => {
            unsafe {
                drm_dbg_kms__2!(
                    (*display).drm,
                    c"unknown memory frequency 0x%02x\n".as_ptr() as *mut u8,
                    (ddrpll as i32) & 0xff
                );
            }
            return 0;
        }
    }
    unsafe { core::mem::zeroed() }
}

fn chv_mem_freq(display: *mut intel_display) -> u32 {
    let mut val: u32 = 0;
    unsafe { vlv_cck_get(display) };
    val = unsafe { vlv_cck_read(display, CCK_FUSE_REG as u32) };
    unsafe { vlv_cck_put(display) };
    match val >> 2i32 & 0x7 {
        3 => {
            return 2000000;
        }
        _ => {
            return 1600000;
        }
    }
    unsafe { core::mem::zeroed() }
}

fn vlv_mem_freq(display: *mut intel_display) -> u32 {
    let mut val: u32 = 0;
    unsafe { vlv_punit_get(display) };
    val = unsafe { vlv_punit_read(display, PUNIT_REG_GPU_FREQ_STS as u32) };
    unsafe { vlv_punit_put(display) };
    match val >> 6i32 & 3 {
        0 | 1 => {
            return 800000;
        }
        2 => {
            return 1066667;
        }
        3 => {
            return 1333333;
        }
        _ => {}
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn intel_mem_freq(display: *mut intel_display) -> u32 {
    if (unsafe {
        (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0.__get_pineview()
            as i32
    }) != 0 {
        return pnv_mem_freq(display);
    } else {
        if (DISPLAY_VER!(display) as i32) == 5 {
            return ilk_mem_freq(display);
        } else {
            if (unsafe {
                (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                    .__get_cherryview() as i32
            }) != 0 {
                return chv_mem_freq(display);
            } else {
                if (unsafe {
                    (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                        .__get_valleyview() as i32
                }) != 0 {
                    return vlv_mem_freq(display);
                } else {
                    return 0;
                }
            }
        }
    }
}

fn i9xx_fsb_freq(display: *mut intel_display) -> u32 {
    let mut __slate_compound_0: __SlateRecord_i915_reg_defs_h_12 = unsafe {
        core::mem::zeroed()
    };
    let mut fsb: u32 = 0;
    // Note that this only reads the state of the FSB
    // straps, not the actual FSB frequency. Some BIOSen
    // let you configure each independently. Ideally we'd
    // read out the actual FSB frequency but sadly we
    // don't know which registers have that information,
    // and all the relevant docs have gone to bit heaven :(
    fsb = (unsafe {
        intel_mchbar_read(
            display,
            *{
                __slate_compound_0 = __SlateRecord_i915_reg_defs_h_12 {
                    reg: 0x10000i32.wrapping_add(0xc00i32) as u32,
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            },
        )
    }) & (CLKCFG_FSB_MASK as u32);
    if (unsafe {
        (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0.__get_pineview()
            as i32
    }) != 0
        || (unsafe {
            (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                .__get_mobile() as i32
        }) != 0 {
        match fsb {
            0 => {
                return 400000;
            }
            1 => {
                return 533333;
            }
            3 => {
                return 666667;
            }
            2 => {
                return 800000;
            }
            6 => {
                return 1066667;
            }
            7 => {
                return 1333333;
            }
            _ => {
                let __ret_warn_on: i32 = true as i32;
                if unlikely!(__ret_warn_on) != 0 {
                    let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                        | 1i32 << 4i32;
                    unsafe {
                        __WARN_validate_printf(
                            c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                            c"fsb".as_ptr() as *mut u8,
                            fsb as i64,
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
                            sym __slate_asm_string_i9xx_fsb_freq_3,
                            sym __slate_asm_string_i9xx_fsb_freq_4,
                            const 185i32,
                            const 2321i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                    }
                    __v2 = bug;
                    unsafe {
                        __v1.unwrap()(__v2, c"fsb".as_ptr() as *mut u8, fsb as i64)
                    };
                    unsafe {
                        core::arch::asm!("", options(att_syntax));
                    }
                }
                (__ret_warn_on != 0) as i64;
                return 1333333;
            }
        }
    } else {
        match fsb {
            5 => {
                return 400000;
            }
            1 => {
                return 533333;
            }
            3 => {
                return 666667;
            }
            2 => {
                return 800000;
            }
            0 => {
                return 1066667;
            }
            4 => {
                return 1333333;
            }
            6 => {
                return 1600000;
            }
            _ => {
                let __ret_warn_on: i32 = true as i32;
                if unlikely!(__ret_warn_on) != 0 {
                    let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                        | 1i32 << 4i32;
                    unsafe {
                        __WARN_validate_printf(
                            c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                            c"fsb".as_ptr() as *mut u8,
                            fsb as i64,
                        )
                    };
                    let mut __v6: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                    __v6 = unsafe {
                        core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                            __SCT__WARN_trap as *const (),
                        )
                    };
                    let mut __v7: *mut bug_entry;
                    let mut bug: *mut bug_entry = core::ptr::null_mut();
                    unsafe {
                        core::arch::asm!(
                            "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                            lateout(reg) bug,
                            sym __slate_asm_string_i9xx_fsb_freq_8,
                            sym __slate_asm_string_i9xx_fsb_freq_9,
                            const 205i32,
                            const 2321i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                    }
                    __v7 = bug;
                    unsafe {
                        __v6.unwrap()(__v7, c"fsb".as_ptr() as *mut u8, fsb as i64)
                    };
                    unsafe {
                        core::arch::asm!("", options(att_syntax));
                    }
                }
                (__ret_warn_on != 0) as i64;
                return 1333333;
            }
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_557: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_558: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn ilk_fsb_freq(display: *mut intel_display) -> u32 {
    let mut __slate_compound_0: __SlateRecord_i915_reg_defs_h_12 = unsafe {
        core::mem::zeroed()
    };
    let mut fsb: u16 = 0;
    fsb = ((unsafe {
        intel_mchbar_read16(
            display,
            *{
                __slate_compound_0 = __SlateRecord_i915_reg_defs_h_12 {
                    reg: 0x10000i32.wrapping_add(0x2c10i32) as u32,
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            },
        ) as i32
    }) & 0x3ff) as u16;
    match fsb as i32 {
        0x00c => {
            return 3200000;
        }
        0x00e => {
            return 3733333;
        }
        0x010 => {
            return 4266667;
        }
        0x012 => {
            return 4800000;
        }
        0x014 => {
            return 5333333;
        }
        0x016 => {
            return 5866667;
        }
        0x018 => {
            return 6400000;
        }
        _ => {
            unsafe {
                drm_dbg_kms__2!(
                    (*display).drm,
                    c"unknown fsb frequency 0x%04x\n".as_ptr() as *mut u8,
                    fsb as i32
                );
            }
            return 0;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[unsafe(no_mangle)]
extern "C" fn intel_fsb_freq(display: *mut intel_display) -> u32 {
    if (DISPLAY_VER!(display) as i32) == 5 {
        return ilk_fsb_freq(display);
    } else {
        if IS_DISPLAY_VER!(display, 3i32, 4i32) {
            return i9xx_fsb_freq(display);
        } else {
            return 0;
        }
    }
}

fn i915_get_dram_info(display: *mut intel_display, dram_info: *mut dram_info) -> i32 {
    unsafe {
        (*dram_info).fsb_freq = intel_fsb_freq(display);
    }
    if (unsafe { (*dram_info).fsb_freq }) != 0 {
        unsafe {
            drm_dbg_kms__2!(
                (*display).drm,
                c"FSB frequency: %d kHz\n".as_ptr() as *mut u8,
                (*dram_info).fsb_freq
            );
        }
    }
    unsafe {
        (*dram_info).mem_freq = intel_mem_freq(display);
    }
    if (unsafe { (*dram_info).mem_freq }) != 0 {
        unsafe {
            drm_dbg_kms__2!(
                (*display).drm,
                c"DDR speed: %d kHz\n".as_ptr() as *mut u8,
                (*dram_info).mem_freq
            );
        }
    }
    if (unsafe {
        (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0.__get_pineview()
            as i32
    }) != 0 {
        unsafe {
            (*dram_info).r#type = pnv_dram_type(display);
        }
    }
    0
}

fn intel_dimm_num_devices(dimm: *const dram_dimm_info) -> i32 {
    let __v0: u8 = unsafe { (*dimm).width };
    (unsafe { ((*dimm).ranks as i32).wrapping_mul(64) })
        / if __v0 != 0 { __v0 as i32 } else { 1 }
}

// Returns total Gb for the whole DIMM
fn skl_get_dimm_s_size(val: u32) -> i32 {
    let mut __v0: u32;
    if __bf_cast_unsigned!(
        (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_272_3>() }) as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                    as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ),
                    ) << 16i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(21),
            ) as u32
    ) > __bf_cast_unsigned!(!0u64) {
        unsafe { __compiletime_assert_559() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v1: u32;
    if false {
        unsafe { __compiletime_assert_560() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_272_5>() }) as i32)
            as u32)
        .wrapping_add(
            ((1i32 as u32)
                    << 8u64
                        .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_sub(1)
                        .wrapping_sub((((-1i32 as u32) < (1i32 as u32)) as i32) as u64))
                .wrapping_sub(1)
                .wrapping_add(
                    (1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ),
                ) << 16i32
                & ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    )
                    >> ((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_mul(8)
                        .wrapping_sub(1)
                        .wrapping_sub(21),
        ) as u32) == 0 {
        unsafe { __compiletime_assert_561() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (if true {
        !((((core::mem::size_of::<__SlateRecord_intel_dram_c_272_6>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 16i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(21),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_272_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 16i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(21),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
    } else {
        0u32
    }) != 0 {
        unsafe { __compiletime_assert_562() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_272_8>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 16i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(21),
            ) as u32) as u64)
        .wrapping_add(
            1u64
                << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_272_9>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 16i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(21),
                        ) as u32) as u64)
                    .trailing_zeros() as i32),
        )
        & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_272_10>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 16i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(21),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_272_11>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 16i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(21),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            .wrapping_sub(1) != 0 {
        unsafe { __compiletime_assert_563() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = ((val
        & (((core::mem::size_of::<__SlateRecord_intel_dram_c_272_13>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 16i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(21),
            ) as u32))
        >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_272_14>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 16i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(21),
                ) as u32) as u64)
            .trailing_zeros() as i32)) as u32;
    __v0 = __v1;
    (__v0 as u32).wrapping_mul(8) as i32
}

fn skl_get_dimm_l_size(val: u32) -> i32 {
    let mut __v0: u32;
    if __bf_cast_unsigned!(
        (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_277_3>() }) as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                    as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(5),
            ) as u32
    ) > __bf_cast_unsigned!(!0u64) {
        unsafe { __compiletime_assert_564() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v1: u32;
    if false {
        unsafe { __compiletime_assert_565() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_277_5>() }) as i32)
            as u32)
        .wrapping_add(
            ((1i32 as u32)
                    << 8u64
                        .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_sub(1)
                        .wrapping_sub((((-1i32 as u32) < (1i32 as u32)) as i32) as u64))
                .wrapping_sub(1)
                .wrapping_add(
                    (1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ),
                ) << 0i32
                & ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    )
                    >> ((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_mul(8)
                        .wrapping_sub(1)
                        .wrapping_sub(5),
        ) as u32) == 0 {
        unsafe { __compiletime_assert_566() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (if true {
        !((((core::mem::size_of::<__SlateRecord_intel_dram_c_277_6>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(5),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_277_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 0i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(5),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
    } else {
        0u32
    }) != 0 {
        unsafe { __compiletime_assert_567() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_277_8>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(5),
            ) as u32) as u64)
        .wrapping_add(
            1u64
                << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_277_9>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 0i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(5),
                        ) as u32) as u64)
                    .trailing_zeros() as i32),
        )
        & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_277_10>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 0i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(5),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_277_11>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 0i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(5),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            .wrapping_sub(1) != 0 {
        unsafe { __compiletime_assert_568() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = ((val
        & (((core::mem::size_of::<__SlateRecord_intel_dram_c_277_13>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(5),
            ) as u32))
        >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_277_14>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 0i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(5),
                ) as u32) as u64)
            .trailing_zeros() as i32)) as u32;
    __v0 = __v1;
    (__v0 as u32).wrapping_mul(8) as i32
}

fn skl_get_dimm_s_width(val: u32) -> i32 {
    if skl_get_dimm_s_size(val) == 0 {
        return 0;
    }
    match val & REG_GENMASK__210!(25i32, 24i32) {
        0 | 16777216 | 33554432 => {
            let mut __v0: u32;
            if __bf_cast_unsigned!(
                (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_289_3>() })
                        as i32) as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                as u64,
                                        ),
                            ) << 24i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(
                                                (const { core::mem::size_of::<u32>() }) as u64,
                                            )
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                    as u64,
                                            ),
                                )
                                >> ((const { core::mem::size_of::<u32>() }) as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(25),
                    ) as u32
            ) > __bf_cast_unsigned!(!0u64) {
                unsafe { __compiletime_assert_569() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            let mut __v1: u32;
            if false {
                unsafe { __compiletime_assert_570() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_289_5>() })
                    as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 24i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> ((const { core::mem::size_of::<u32>() }) as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(25),
                ) as u32) == 0 {
                unsafe { __compiletime_assert_571() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if (if true {
                !((((core::mem::size_of::<__SlateRecord_intel_dram_c_289_6>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 24i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(25),
                    ) as u32)
                    >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_289_7>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 24i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(25),
                            ) as u32) as u64)
                        .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
            } else {
                0u32
            }) != 0 {
                unsafe { __compiletime_assert_572() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_289_8>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 24i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(25),
                    ) as u32) as u64)
                .wrapping_add(
                    1u64
                        << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_289_9>()
                                    as i32) as u32)
                                .wrapping_add(
                                    ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        ) << 24i32
                                        & ((1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ))
                                            .wrapping_sub(1)
                                            .wrapping_add(
                                                (1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ),
                                            )
                                            >> (core::mem::size_of::<u32>() as u64)
                                                .wrapping_mul(8)
                                                .wrapping_sub(1)
                                                .wrapping_sub(25),
                                ) as u32) as u64)
                            .trailing_zeros() as i32),
                )
                & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_289_10>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 24i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(25),
                        ) as u32) as u64)
                    .wrapping_add(
                        1u64
                            << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_289_11>()
                                        as i32) as u32)
                                    .wrapping_add(
                                        ((1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ))
                                            .wrapping_sub(1)
                                            .wrapping_add(
                                                (1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ),
                                            ) << 24i32
                                            & ((1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ))
                                                .wrapping_sub(1)
                                                .wrapping_add(
                                                    (1i32 as u32)
                                                        << 8u64
                                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                            .wrapping_sub(1)
                                                            .wrapping_sub(
                                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                            ),
                                                )
                                                >> (core::mem::size_of::<u32>() as u64)
                                                    .wrapping_mul(8)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(25),
                                    ) as u32) as u64)
                                .trailing_zeros() as i32),
                    )
                    .wrapping_sub(1) != 0 {
                unsafe { __compiletime_assert_573() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = ((val
                & (((core::mem::size_of::<__SlateRecord_intel_dram_c_289_13>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 24i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(25),
                    ) as u32))
                >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_289_14>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 24i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(25),
                        ) as u32) as u64)
                    .trailing_zeros() as i32)) as u32;
            __v0 = __v1;
            return 8i32 << (__v0 as u32);
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                        c"val".as_ptr() as *mut u8,
                        val as i64,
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
                        sym __slate_asm_string_skl_get_dimm_s_width_4,
                        sym __slate_asm_string_skl_get_dimm_s_width_5,
                        const 291i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v3 = bug;
                unsafe { __v2.unwrap()(__v3, c"val".as_ptr() as *mut u8, val as i64) };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            return 0;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_574: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn skl_get_dimm_l_width(val: u32) -> i32 {
    if skl_get_dimm_l_size(val) == 0 {
        return 0;
    }
    match val & REG_GENMASK__137!(9i32, 8i32) {
        0 | 256 | 512 => {
            let mut __v0: u32;
            if __bf_cast_unsigned!(
                (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_305_3>() })
                        as i32) as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                as u64,
                                        ),
                            ) << 8i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(
                                                (const { core::mem::size_of::<u32>() }) as u64,
                                            )
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                    as u64,
                                            ),
                                )
                                >> ((const { core::mem::size_of::<u32>() }) as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(9),
                    ) as u32
            ) > __bf_cast_unsigned!(!0u64) {
                unsafe { __compiletime_assert_575() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            let mut __v1: u32;
            if false {
                unsafe { __compiletime_assert_576() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_305_5>() })
                    as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 8i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> ((const { core::mem::size_of::<u32>() }) as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(9),
                ) as u32) == 0 {
                unsafe { __compiletime_assert_577() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if (if true {
                !((((core::mem::size_of::<__SlateRecord_intel_dram_c_305_6>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 8i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(9),
                    ) as u32)
                    >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_305_7>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 8i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(9),
                            ) as u32) as u64)
                        .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
            } else {
                0u32
            }) != 0 {
                unsafe { __compiletime_assert_578() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_305_8>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 8i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(9),
                    ) as u32) as u64)
                .wrapping_add(
                    1u64
                        << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_305_9>()
                                    as i32) as u32)
                                .wrapping_add(
                                    ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        ) << 8i32
                                        & ((1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ))
                                            .wrapping_sub(1)
                                            .wrapping_add(
                                                (1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ),
                                            )
                                            >> (core::mem::size_of::<u32>() as u64)
                                                .wrapping_mul(8)
                                                .wrapping_sub(1)
                                                .wrapping_sub(9),
                                ) as u32) as u64)
                            .trailing_zeros() as i32),
                )
                & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_305_10>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 8i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(9),
                        ) as u32) as u64)
                    .wrapping_add(
                        1u64
                            << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_305_11>()
                                        as i32) as u32)
                                    .wrapping_add(
                                        ((1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ))
                                            .wrapping_sub(1)
                                            .wrapping_add(
                                                (1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ),
                                            ) << 8i32
                                            & ((1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ))
                                                .wrapping_sub(1)
                                                .wrapping_add(
                                                    (1i32 as u32)
                                                        << 8u64
                                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                            .wrapping_sub(1)
                                                            .wrapping_sub(
                                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                            ),
                                                )
                                                >> (core::mem::size_of::<u32>() as u64)
                                                    .wrapping_mul(8)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(9),
                                    ) as u32) as u64)
                                .trailing_zeros() as i32),
                    )
                    .wrapping_sub(1) != 0 {
                unsafe { __compiletime_assert_579() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = ((val
                & (((core::mem::size_of::<__SlateRecord_intel_dram_c_305_13>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 8i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(9),
                    ) as u32))
                >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_305_14>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 8i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(9),
                        ) as u32) as u64)
                    .trailing_zeros() as i32)) as u32;
            __v0 = __v1;
            return 8i32 << (__v0 as u32);
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                        c"val".as_ptr() as *mut u8,
                        val as i64,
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
                        sym __slate_asm_string_skl_get_dimm_l_width_4,
                        sym __slate_asm_string_skl_get_dimm_l_width_5,
                        const 307i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v3 = bug;
                unsafe { __v2.unwrap()(__v3, c"val".as_ptr() as *mut u8, val as i64) };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            return 0;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_580: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn skl_get_dimm_s_ranks(val: u32) -> i32 {
    if skl_get_dimm_s_size(val) == 0 {
        return 0;
    }
    let mut __v0: u32;
    if __bf_cast_unsigned!(
        (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_317_3>() }) as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                    as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ),
                    ) << 26i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(26),
            ) as u32
    ) > __bf_cast_unsigned!(!0u64) {
        unsafe { __compiletime_assert_581() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v1: u32;
    if false {
        unsafe { __compiletime_assert_582() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_317_5>() }) as i32)
            as u32)
        .wrapping_add(
            ((1i32 as u32)
                    << 8u64
                        .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_sub(1)
                        .wrapping_sub((((-1i32 as u32) < (1i32 as u32)) as i32) as u64))
                .wrapping_sub(1)
                .wrapping_add(
                    (1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ),
                ) << 26i32
                & ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    )
                    >> ((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_mul(8)
                        .wrapping_sub(1)
                        .wrapping_sub(26),
        ) as u32) == 0 {
        unsafe { __compiletime_assert_583() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (if true {
        !((((core::mem::size_of::<__SlateRecord_intel_dram_c_317_6>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 26i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(26),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_317_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 26i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(26),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
    } else {
        0u32
    }) != 0 {
        unsafe { __compiletime_assert_584() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_317_8>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 26i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(26),
            ) as u32) as u64)
        .wrapping_add(
            1u64
                << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_317_9>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 26i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(26),
                        ) as u32) as u64)
                    .trailing_zeros() as i32),
        )
        & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_317_10>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 26i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(26),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_317_11>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 26i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(26),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            .wrapping_sub(1) != 0 {
        unsafe { __compiletime_assert_585() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = ((val
        & (((core::mem::size_of::<__SlateRecord_intel_dram_c_317_13>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 26i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(26),
            ) as u32))
        >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_317_14>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 26i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(26),
                ) as u32) as u64)
            .trailing_zeros() as i32)) as u32;
    __v0 = __v1;
    (__v0 as u32).wrapping_add(1) as i32
}

fn skl_get_dimm_l_ranks(val: u32) -> i32 {
    if skl_get_dimm_l_size(val) == 0 {
        return 0;
    }
    let mut __v0: u32;
    if __bf_cast_unsigned!(
        (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_325_3>() }) as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                    as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ),
                    ) << 10i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(10),
            ) as u32
    ) > __bf_cast_unsigned!(!0u64) {
        unsafe { __compiletime_assert_586() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v1: u32;
    if false {
        unsafe { __compiletime_assert_587() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_325_5>() }) as i32)
            as u32)
        .wrapping_add(
            ((1i32 as u32)
                    << 8u64
                        .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_sub(1)
                        .wrapping_sub((((-1i32 as u32) < (1i32 as u32)) as i32) as u64))
                .wrapping_sub(1)
                .wrapping_add(
                    (1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ),
                ) << 10i32
                & ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    )
                    >> ((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_mul(8)
                        .wrapping_sub(1)
                        .wrapping_sub(10),
        ) as u32) == 0 {
        unsafe { __compiletime_assert_588() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (if true {
        !((((core::mem::size_of::<__SlateRecord_intel_dram_c_325_6>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 10i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(10),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_325_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 10i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(10),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
    } else {
        0u32
    }) != 0 {
        unsafe { __compiletime_assert_589() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_325_8>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 10i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(10),
            ) as u32) as u64)
        .wrapping_add(
            1u64
                << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_325_9>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 10i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(10),
                        ) as u32) as u64)
                    .trailing_zeros() as i32),
        )
        & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_325_10>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 10i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(10),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_325_11>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 10i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(10),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            .wrapping_sub(1) != 0 {
        unsafe { __compiletime_assert_590() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = ((val
        & (((core::mem::size_of::<__SlateRecord_intel_dram_c_325_13>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 10i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(10),
            ) as u32))
        >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_325_14>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 10i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(10),
                ) as u32) as u64)
            .trailing_zeros() as i32)) as u32;
    __v0 = __v1;
    (__v0 as u32).wrapping_add(1) as i32
}

// Returns total Gb for the whole DIMM
fn icl_get_dimm_s_size(val: u32) -> i32 {
    let mut __v0: u32;
    if __bf_cast_unsigned!(
        (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_331_3>() }) as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                    as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ),
                    ) << 16i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(22),
            ) as u32
    ) > __bf_cast_unsigned!(!0u64) {
        unsafe { __compiletime_assert_591() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v1: u32;
    if false {
        unsafe { __compiletime_assert_592() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_331_5>() }) as i32)
            as u32)
        .wrapping_add(
            ((1i32 as u32)
                    << 8u64
                        .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_sub(1)
                        .wrapping_sub((((-1i32 as u32) < (1i32 as u32)) as i32) as u64))
                .wrapping_sub(1)
                .wrapping_add(
                    (1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ),
                ) << 16i32
                & ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    )
                    >> ((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_mul(8)
                        .wrapping_sub(1)
                        .wrapping_sub(22),
        ) as u32) == 0 {
        unsafe { __compiletime_assert_593() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (if true {
        !((((core::mem::size_of::<__SlateRecord_intel_dram_c_331_6>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 16i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(22),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_331_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 16i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(22),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
    } else {
        0u32
    }) != 0 {
        unsafe { __compiletime_assert_594() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_331_8>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 16i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(22),
            ) as u32) as u64)
        .wrapping_add(
            1u64
                << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_331_9>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 16i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(22),
                        ) as u32) as u64)
                    .trailing_zeros() as i32),
        )
        & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_331_10>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 16i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(22),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_331_11>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 16i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(22),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            .wrapping_sub(1) != 0 {
        unsafe { __compiletime_assert_595() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = ((val
        & (((core::mem::size_of::<__SlateRecord_intel_dram_c_331_13>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 16i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(22),
            ) as u32))
        >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_331_14>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 16i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(22),
                ) as u32) as u64)
            .trailing_zeros() as i32)) as u32;
    __v0 = __v1;
    ((__v0 as u32).wrapping_mul(8) / 2) as i32
}

fn icl_get_dimm_l_size(val: u32) -> i32 {
    let mut __v0: u32;
    if __bf_cast_unsigned!(
        (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_336_3>() }) as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                    as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(6),
            ) as u32
    ) > __bf_cast_unsigned!(!0u64) {
        unsafe { __compiletime_assert_596() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v1: u32;
    if false {
        unsafe { __compiletime_assert_597() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_336_5>() }) as i32)
            as u32)
        .wrapping_add(
            ((1i32 as u32)
                    << 8u64
                        .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_sub(1)
                        .wrapping_sub((((-1i32 as u32) < (1i32 as u32)) as i32) as u64))
                .wrapping_sub(1)
                .wrapping_add(
                    (1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ),
                ) << 0i32
                & ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    )
                    >> ((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_mul(8)
                        .wrapping_sub(1)
                        .wrapping_sub(6),
        ) as u32) == 0 {
        unsafe { __compiletime_assert_598() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (if true {
        !((((core::mem::size_of::<__SlateRecord_intel_dram_c_336_6>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(6),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_336_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 0i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(6),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
    } else {
        0u32
    }) != 0 {
        unsafe { __compiletime_assert_599() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_336_8>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(6),
            ) as u32) as u64)
        .wrapping_add(
            1u64
                << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_336_9>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 0i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(6),
                        ) as u32) as u64)
                    .trailing_zeros() as i32),
        )
        & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_336_10>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 0i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(6),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_336_11>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 0i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(6),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            .wrapping_sub(1) != 0 {
        unsafe { __compiletime_assert_600() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = ((val
        & (((core::mem::size_of::<__SlateRecord_intel_dram_c_336_13>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(6),
            ) as u32))
        >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_336_14>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 0i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(6),
                ) as u32) as u64)
            .trailing_zeros() as i32)) as u32;
    __v0 = __v1;
    ((__v0 as u32).wrapping_mul(8) / 2) as i32
}

fn icl_get_dimm_s_width(val: u32) -> i32 {
    if icl_get_dimm_s_size(val) == 0 {
        return 0;
    }
    match val & REG_GENMASK__275!(25i32, 24i32) {
        0 | 16777216 | 33554432 => {
            let mut __v0: u32;
            if __bf_cast_unsigned!(
                (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_348_3>() })
                        as i32) as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                as u64,
                                        ),
                            ) << 24i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(
                                                (const { core::mem::size_of::<u32>() }) as u64,
                                            )
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                    as u64,
                                            ),
                                )
                                >> ((const { core::mem::size_of::<u32>() }) as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(25),
                    ) as u32
            ) > __bf_cast_unsigned!(!0u64) {
                unsafe { __compiletime_assert_601() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            let mut __v1: u32;
            if false {
                unsafe { __compiletime_assert_602() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_348_5>() })
                    as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 24i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> ((const { core::mem::size_of::<u32>() }) as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(25),
                ) as u32) == 0 {
                unsafe { __compiletime_assert_603() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if (if true {
                !((((core::mem::size_of::<__SlateRecord_intel_dram_c_348_6>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 24i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(25),
                    ) as u32)
                    >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_348_7>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 24i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(25),
                            ) as u32) as u64)
                        .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
            } else {
                0u32
            }) != 0 {
                unsafe { __compiletime_assert_604() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_348_8>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 24i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(25),
                    ) as u32) as u64)
                .wrapping_add(
                    1u64
                        << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_348_9>()
                                    as i32) as u32)
                                .wrapping_add(
                                    ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        ) << 24i32
                                        & ((1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ))
                                            .wrapping_sub(1)
                                            .wrapping_add(
                                                (1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ),
                                            )
                                            >> (core::mem::size_of::<u32>() as u64)
                                                .wrapping_mul(8)
                                                .wrapping_sub(1)
                                                .wrapping_sub(25),
                                ) as u32) as u64)
                            .trailing_zeros() as i32),
                )
                & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_348_10>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 24i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(25),
                        ) as u32) as u64)
                    .wrapping_add(
                        1u64
                            << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_348_11>()
                                        as i32) as u32)
                                    .wrapping_add(
                                        ((1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ))
                                            .wrapping_sub(1)
                                            .wrapping_add(
                                                (1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ),
                                            ) << 24i32
                                            & ((1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ))
                                                .wrapping_sub(1)
                                                .wrapping_add(
                                                    (1i32 as u32)
                                                        << 8u64
                                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                            .wrapping_sub(1)
                                                            .wrapping_sub(
                                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                            ),
                                                )
                                                >> (core::mem::size_of::<u32>() as u64)
                                                    .wrapping_mul(8)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(25),
                                    ) as u32) as u64)
                                .trailing_zeros() as i32),
                    )
                    .wrapping_sub(1) != 0 {
                unsafe { __compiletime_assert_605() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = ((val
                & (((core::mem::size_of::<__SlateRecord_intel_dram_c_348_13>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 24i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(25),
                    ) as u32))
                >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_348_14>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 24i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(25),
                        ) as u32) as u64)
                    .trailing_zeros() as i32)) as u32;
            __v0 = __v1;
            return 8i32 << (__v0 as u32);
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                        c"val".as_ptr() as *mut u8,
                        val as i64,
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
                        sym __slate_asm_string_icl_get_dimm_s_width_4,
                        sym __slate_asm_string_icl_get_dimm_s_width_5,
                        const 350i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v3 = bug;
                unsafe { __v2.unwrap()(__v3, c"val".as_ptr() as *mut u8, val as i64) };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            return 0;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_606: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn icl_get_dimm_l_width(val: u32) -> i32 {
    if icl_get_dimm_l_size(val) == 0 {
        return 0;
    }
    match val & REG_GENMASK__207!(8i32, 7i32) {
        0 | 128 | 256 => {
            let mut __v0: u32;
            if __bf_cast_unsigned!(
                (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_364_3>() })
                        as i32) as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                as u64,
                                        ),
                            ) << 7i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(
                                                (const { core::mem::size_of::<u32>() }) as u64,
                                            )
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                    as u64,
                                            ),
                                )
                                >> ((const { core::mem::size_of::<u32>() }) as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(8),
                    ) as u32
            ) > __bf_cast_unsigned!(!0u64) {
                unsafe { __compiletime_assert_607() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            let mut __v1: u32;
            if false {
                unsafe { __compiletime_assert_608() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_364_5>() })
                    as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 7i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> ((const { core::mem::size_of::<u32>() }) as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(8),
                ) as u32) == 0 {
                unsafe { __compiletime_assert_609() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if (if true {
                !((((core::mem::size_of::<__SlateRecord_intel_dram_c_364_6>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 7i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(8),
                    ) as u32)
                    >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_364_7>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 7i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(8),
                            ) as u32) as u64)
                        .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
            } else {
                0u32
            }) != 0 {
                unsafe { __compiletime_assert_610() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_364_8>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 7i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(8),
                    ) as u32) as u64)
                .wrapping_add(
                    1u64
                        << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_364_9>()
                                    as i32) as u32)
                                .wrapping_add(
                                    ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        ) << 7i32
                                        & ((1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ))
                                            .wrapping_sub(1)
                                            .wrapping_add(
                                                (1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ),
                                            )
                                            >> (core::mem::size_of::<u32>() as u64)
                                                .wrapping_mul(8)
                                                .wrapping_sub(1)
                                                .wrapping_sub(8),
                                ) as u32) as u64)
                            .trailing_zeros() as i32),
                )
                & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_364_10>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 7i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(8),
                        ) as u32) as u64)
                    .wrapping_add(
                        1u64
                            << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_364_11>()
                                        as i32) as u32)
                                    .wrapping_add(
                                        ((1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ))
                                            .wrapping_sub(1)
                                            .wrapping_add(
                                                (1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ),
                                            ) << 7i32
                                            & ((1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ))
                                                .wrapping_sub(1)
                                                .wrapping_add(
                                                    (1i32 as u32)
                                                        << 8u64
                                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                            .wrapping_sub(1)
                                                            .wrapping_sub(
                                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                            ),
                                                )
                                                >> (core::mem::size_of::<u32>() as u64)
                                                    .wrapping_mul(8)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(8),
                                    ) as u32) as u64)
                                .trailing_zeros() as i32),
                    )
                    .wrapping_sub(1) != 0 {
                unsafe { __compiletime_assert_611() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = ((val
                & (((core::mem::size_of::<__SlateRecord_intel_dram_c_364_13>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 7i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(8),
                    ) as u32))
                >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_364_14>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 7i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(8),
                        ) as u32) as u64)
                    .trailing_zeros() as i32)) as u32;
            __v0 = __v1;
            return 8i32 << (__v0 as u32);
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                        c"val".as_ptr() as *mut u8,
                        val as i64,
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
                        sym __slate_asm_string_icl_get_dimm_l_width_4,
                        sym __slate_asm_string_icl_get_dimm_l_width_5,
                        const 366i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v3 = bug;
                unsafe { __v2.unwrap()(__v3, c"val".as_ptr() as *mut u8, val as i64) };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            return 0;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_612: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn icl_get_dimm_s_ranks(val: u32) -> i32 {
    if icl_get_dimm_s_size(val) == 0 {
        return 0;
    }
    let mut __v0: u32;
    if __bf_cast_unsigned!(
        (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_376_3>() }) as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                    as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ),
                    ) << 26i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(27),
            ) as u32
    ) > __bf_cast_unsigned!(!0u64) {
        unsafe { __compiletime_assert_613() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v1: u32;
    if false {
        unsafe { __compiletime_assert_614() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_376_5>() }) as i32)
            as u32)
        .wrapping_add(
            ((1i32 as u32)
                    << 8u64
                        .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_sub(1)
                        .wrapping_sub((((-1i32 as u32) < (1i32 as u32)) as i32) as u64))
                .wrapping_sub(1)
                .wrapping_add(
                    (1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ),
                ) << 26i32
                & ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    )
                    >> ((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_mul(8)
                        .wrapping_sub(1)
                        .wrapping_sub(27),
        ) as u32) == 0 {
        unsafe { __compiletime_assert_615() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (if true {
        !((((core::mem::size_of::<__SlateRecord_intel_dram_c_376_6>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 26i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(27),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_376_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 26i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(27),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
    } else {
        0u32
    }) != 0 {
        unsafe { __compiletime_assert_616() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_376_8>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 26i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(27),
            ) as u32) as u64)
        .wrapping_add(
            1u64
                << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_376_9>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 26i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(27),
                        ) as u32) as u64)
                    .trailing_zeros() as i32),
        )
        & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_376_10>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 26i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(27),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_376_11>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 26i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(27),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            .wrapping_sub(1) != 0 {
        unsafe { __compiletime_assert_617() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = ((val
        & (((core::mem::size_of::<__SlateRecord_intel_dram_c_376_13>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 26i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(27),
            ) as u32))
        >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_376_14>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 26i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(27),
                ) as u32) as u64)
            .trailing_zeros() as i32)) as u32;
    __v0 = __v1;
    (__v0 as u32).wrapping_add(1) as i32
}

fn icl_get_dimm_l_ranks(val: u32) -> i32 {
    if icl_get_dimm_l_size(val) == 0 {
        return 0;
    }
    let mut __v0: u32;
    if __bf_cast_unsigned!(
        (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_384_3>() }) as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                    as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ),
                    ) << 9i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(10),
            ) as u32
    ) > __bf_cast_unsigned!(!0u64) {
        unsafe { __compiletime_assert_618() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v1: u32;
    if false {
        unsafe { __compiletime_assert_619() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_384_5>() }) as i32)
            as u32)
        .wrapping_add(
            ((1i32 as u32)
                    << 8u64
                        .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_sub(1)
                        .wrapping_sub((((-1i32 as u32) < (1i32 as u32)) as i32) as u64))
                .wrapping_sub(1)
                .wrapping_add(
                    (1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ),
                ) << 9i32
                & ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    )
                    >> ((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_mul(8)
                        .wrapping_sub(1)
                        .wrapping_sub(10),
        ) as u32) == 0 {
        unsafe { __compiletime_assert_620() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (if true {
        !((((core::mem::size_of::<__SlateRecord_intel_dram_c_384_6>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 9i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(10),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_384_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 9i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(10),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
    } else {
        0u32
    }) != 0 {
        unsafe { __compiletime_assert_621() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_384_8>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 9i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(10),
            ) as u32) as u64)
        .wrapping_add(
            1u64
                << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_384_9>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 9i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(10),
                        ) as u32) as u64)
                    .trailing_zeros() as i32),
        )
        & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_384_10>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 9i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(10),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_384_11>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 9i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(10),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            .wrapping_sub(1) != 0 {
        unsafe { __compiletime_assert_622() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = ((val
        & (((core::mem::size_of::<__SlateRecord_intel_dram_c_384_13>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 9i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(10),
            ) as u32))
        >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_384_14>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 9i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(10),
                ) as u32) as u64)
            .trailing_zeros() as i32)) as u32;
    __v0 = __v1;
    (__v0 as u32).wrapping_add(1) as i32
}

fn skl_is_16gb_dimm(dimm: *const dram_dimm_info) -> bool {
    // Convert total Gb to Gb per DRAM device
    let __v0: i32 = unsafe { (*dimm).size as i32 };
    let __v1: i32 = intel_dimm_num_devices(dimm);
    __v0 / if __v1 != 0 { __v1 } else { 1 } >= 16
}

fn skl_dram_print_dimm_info(
    display: *mut intel_display,
    dimm: *mut dram_dimm_info,
    channel: i32,
    dimm_name: u8,
) {
    unsafe {
        drm_dbg_kms__7!(
            (*display).drm,
            c"CH%u DIMM %c size: %u Gb, width: X%u, ranks: %u, 16Gb+ DIMMs: %s\n"
                .as_ptr() as *mut u8,
            channel,
            dimm_name as i32,
            (*dimm).size as i32,
            (*dimm).width as i32,
            (*dimm).ranks as i32,
            str_yes_no(skl_is_16gb_dimm(dimm as *const dram_dimm_info))
        );
    }
}

fn skl_dram_get_dimm_l_info(
    display: *mut intel_display,
    dimm: *mut dram_dimm_info,
    channel: i32,
    val: u32,
) {
    if (DISPLAY_VER!(display) as i32) >= 11 {
        unsafe {
            (*dimm).size = icl_get_dimm_l_size(val) as u16;
            (*dimm).width = icl_get_dimm_l_width(val) as u8;
            (*dimm).ranks = icl_get_dimm_l_ranks(val) as u8;
        }
    } else {
        unsafe {
            (*dimm).size = skl_get_dimm_l_size(val) as u16;
            (*dimm).width = skl_get_dimm_l_width(val) as u8;
            (*dimm).ranks = skl_get_dimm_l_ranks(val) as u8;
        }
    }
    skl_dram_print_dimm_info(display, dimm, channel, b'L');
}

fn skl_dram_get_dimm_s_info(
    display: *mut intel_display,
    dimm: *mut dram_dimm_info,
    channel: i32,
    val: u32,
) {
    if (DISPLAY_VER!(display) as i32) >= 11 {
        unsafe {
            (*dimm).size = icl_get_dimm_s_size(val) as u16;
            (*dimm).width = icl_get_dimm_s_width(val) as u8;
            (*dimm).ranks = icl_get_dimm_s_ranks(val) as u8;
        }
    } else {
        unsafe {
            (*dimm).size = skl_get_dimm_s_size(val) as u16;
            (*dimm).width = skl_get_dimm_s_width(val) as u8;
            (*dimm).ranks = skl_get_dimm_s_ranks(val) as u8;
        }
    }
    skl_dram_print_dimm_info(display, dimm, channel, b'S');
}

fn skl_dram_get_channel_info(
    display: *mut intel_display,
    ch: *mut dram_channel_info,
    channel: i32,
    val: u32,
) -> i32 {
    skl_dram_get_dimm_l_info(
        display,
        unsafe { core::ptr::addr_of_mut!((*ch).dimm_l) },
        channel,
        val,
    );
    skl_dram_get_dimm_s_info(
        display,
        unsafe { core::ptr::addr_of_mut!((*ch).dimm_s) },
        channel,
        val,
    );
    if (unsafe { (*ch).dimm_l.size as i32 }) == 0
        && (unsafe { (*ch).dimm_s.size as i32 }) == 0 {
        unsafe {
            drm_dbg_kms__2!(
                (*display).drm,
                c"CH%u not populated\n".as_ptr() as *mut u8,
                channel
            );
        }
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*ch).dimm_l.ranks as i32 }) == 2
        || (unsafe { (*ch).dimm_s.ranks as i32 }) == 2 {
        unsafe {
            (*ch).ranks = 2;
        }
    } else {
        if (unsafe { (*ch).dimm_l.ranks as i32 }) == 1
            && (unsafe { (*ch).dimm_s.ranks as i32 }) == 1 {
            unsafe {
                (*ch).ranks = 2;
            }
        } else {
            unsafe {
                (*ch).ranks = 1;
            }
        }
    }
    unsafe {
        (*ch).is_16gb_dimm = skl_is_16gb_dimm(
            core::ptr::addr_of_mut!((*ch).dimm_l) as *const dram_dimm_info,
        )
            || skl_is_16gb_dimm(
                core::ptr::addr_of_mut!((*ch).dimm_s) as *const dram_dimm_info,
            );
        drm_dbg_kms__4!(
            (*display).drm,
            c"CH%u ranks: %u, 16Gb+ DIMMs: %s\n".as_ptr() as *mut u8,
            channel,
            (*ch).ranks as i32,
            str_yes_no((*ch).is_16gb_dimm)
        );
    }
    0
}

fn intel_is_dram_symmetric(
    ch0: *const dram_channel_info,
    ch1: *const dram_channel_info,
) -> bool {
    (unsafe {
        memcmp(
            ch0 as *const (),
            ch1 as *const (),
            core::mem::size_of::<dram_channel_info>() as u64,
        )
    }) == 0
        && ((unsafe { (*ch0).dimm_s.size as i32 }) == 0
            || (unsafe {
                memcmp(
                    core::ptr::addr_of!((*ch0).dimm_l) as *const (),
                    core::ptr::addr_of!((*ch0).dimm_s) as *const (),
                    core::mem::size_of::<dram_dimm_info>() as u64,
                )
            }) == 0)
}

fn skl_dram_get_channels_info(
    display: *mut intel_display,
    dram_info: *mut dram_info,
) -> i32 {
    let mut __slate_compound_0: __SlateRecord_i915_reg_defs_h_12 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_1: __SlateRecord_i915_reg_defs_h_12 = unsafe {
        core::mem::zeroed()
    };
    let mut ch0: dram_channel_info = {
        let mut __t0: dram_channel_info = unsafe { core::mem::zeroed() };
        __t0
    };
    let mut ch1: dram_channel_info = {
        let mut __t1: dram_channel_info = unsafe { core::mem::zeroed() };
        __t1
    };
    let mut val: u32 = 0;
    let mut ret: i32 = 0;
    // Assume 16Gb+ DIMMs are present until proven otherwise
    unsafe {
        (*dram_info).has_16gb_dimms = true;
    }
    val = unsafe {
        intel_mchbar_read(
            display,
            *{
                __slate_compound_0 = __SlateRecord_i915_reg_defs_h_12 {
                    reg: 0x140000i32.wrapping_add(0x500ci32) as u32,
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            },
        )
    };
    ret = skl_dram_get_channel_info(display, core::ptr::addr_of_mut!(ch0), 0i32, val);
    if ret == 0 {
        unsafe {
            (*dram_info).num_channels = ((*dram_info).num_channels as i32)
                .wrapping_add(1) as u8;
        }
    }
    val = unsafe {
        intel_mchbar_read(
            display,
            *{
                __slate_compound_1 = __SlateRecord_i915_reg_defs_h_12 {
                    reg: 0x140000i32.wrapping_add(0x5010i32) as u32,
                };
                core::ptr::addr_of_mut!(__slate_compound_1)
            },
        )
    };
    ret = skl_dram_get_channel_info(display, core::ptr::addr_of_mut!(ch1), 1i32, val);
    if ret == 0 {
        unsafe {
            (*dram_info).num_channels = ((*dram_info).num_channels as i32)
                .wrapping_add(1) as u8;
        }
    }
    if (unsafe { (*dram_info).num_channels as i32 }) == 0 {
        dev_printk_index_wrap__4!(
            __drm_to_dev(unsafe { (*display).drm as *const drm_device }),
            c"[drm] Number of memory channels is zero\n".as_ptr() as *mut u8
        );
        return EINVAL.wrapping_neg();
    }
    if (ch0.ranks as i32) == 0 && (ch1.ranks as i32) == 0 {
        dev_printk_index_wrap__4!(
            __drm_to_dev(unsafe { (*display).drm as *const drm_device }),
            c"[drm] couldn't get memory rank information\n".as_ptr() as *mut u8
        );
        return EINVAL.wrapping_neg();
    }
    unsafe {
        (*dram_info).has_16gb_dimms = ch0.is_16gb_dimm || ch1.is_16gb_dimm;
        (*dram_info).symmetric_memory = intel_is_dram_symmetric(
            core::ptr::addr_of_mut!(ch0) as *const dram_channel_info,
            core::ptr::addr_of_mut!(ch1) as *const dram_channel_info,
        );
        drm_dbg_kms__2!(
            (*display).drm,
            c"Memory configuration is symmetric? %s\n".as_ptr() as *mut u8,
            str_yes_no((*dram_info).symmetric_memory)
        );
        drm_dbg_kms__2!(
            (*display).drm,
            c"16Gb+ DIMMs: %s\n".as_ptr() as *mut u8,
            str_yes_no((*dram_info).has_16gb_dimms)
        );
    }
    0
}

fn skl_get_dram_type(display: *mut intel_display) -> u32 {
    let mut __slate_compound_0: __SlateRecord_i915_reg_defs_h_12 = unsafe {
        core::mem::zeroed()
    };
    let mut val: u32 = 0;
    val = unsafe {
        intel_mchbar_read(
            display,
            *{
                __slate_compound_0 = __SlateRecord_i915_reg_defs_h_12 {
                    reg: 0x140000i32.wrapping_add(0x5000i32) as u32,
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            },
        )
    };
    match val & REG_GENMASK__208!(1i32, 0i32) {
        1 => {
            return INTEL_DRAM_DDR3;
        }
        0 => {
            return INTEL_DRAM_DDR4;
        }
        2 => {
            return INTEL_DRAM_LPDDR3;
        }
        3 => {
            return INTEL_DRAM_LPDDR4;
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                        c"val".as_ptr() as *mut u8,
                        val as i64,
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
                        sym __slate_asm_string_skl_get_dram_type_3,
                        sym __slate_asm_string_skl_get_dram_type_4,
                        const 539i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v2 = bug;
                unsafe { __v1.unwrap()(__v2, c"val".as_ptr() as *mut u8, val as i64) };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            return INTEL_DRAM_UNKNOWN;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_623: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn skl_get_dram_info(display: *mut intel_display, dram_info: *mut dram_info) -> i32 {
    let mut ret: i32 = 0;
    unsafe {
        (*dram_info).r#type = skl_get_dram_type(display);
    }
    ret = skl_dram_get_channels_info(display, dram_info);
    if ret != 0 {
        return ret;
    }
    0
}

/// Returns Gb per DRAM device
fn bxt_get_dimm_size(val: u32) -> i32 {
    match val & (BXT_DRAM_SIZE_MASK as u32) {
        0 => {
            return 4;
        }
        64 => {
            return 6;
        }
        128 => {
            return 8;
        }
        192 => {
            return 12;
        }
        256 => {
            return 16;
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                        c"val".as_ptr() as *mut u8,
                        val as i64,
                    )
                };
                let mut __v0: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v0 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v1: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_bxt_get_dimm_size_2,
                        sym __slate_asm_string_bxt_get_dimm_size_3,
                        const 573i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v1 = bug;
                unsafe { __v0.unwrap()(__v1, c"val".as_ptr() as *mut u8, val as i64) };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            return 0;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_624: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn bxt_get_dimm_width(mut val: u32) -> i32 {
    if bxt_get_dimm_size(val) == 0 {
        return 0;
    }
    val = (val & (BXT_DRAM_WIDTH_MASK as u32)) >> BXT_DRAM_WIDTH_SHIFT;
    8i32 << val
}

fn bxt_get_dimm_ranks(val: u32) -> i32 {
    if bxt_get_dimm_size(val) == 0 {
        return 0;
    }
    match val & (BXT_DRAM_RANK_MASK as u32) {
        0x1 => {
            return 1;
        }
        0x3 => {
            return 2;
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                        c"val".as_ptr() as *mut u8,
                        val as i64,
                    )
                };
                let mut __v0: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v0 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v1: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_bxt_get_dimm_ranks_2,
                        sym __slate_asm_string_bxt_get_dimm_ranks_3,
                        const 599i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v1 = bug;
                unsafe { __v0.unwrap()(__v1, c"val".as_ptr() as *mut u8, val as i64) };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            return 0;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_625: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn bxt_get_dimm_type(val: u32) -> u32 {
    if bxt_get_dimm_size(val) == 0 {
        return INTEL_DRAM_UNKNOWN;
    }
    match val & (BXT_DRAM_TYPE_MASK as u32) {
        0 => {
            return INTEL_DRAM_DDR3;
        }
        4194304 => {
            return INTEL_DRAM_LPDDR3;
        }
        16777216 => {
            return INTEL_DRAM_DDR4;
        }
        8388608 => {
            return INTEL_DRAM_LPDDR4;
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                        c"val".as_ptr() as *mut u8,
                        val as i64,
                    )
                };
                let mut __v0: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v0 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v1: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_bxt_get_dimm_type_2,
                        sym __slate_asm_string_bxt_get_dimm_type_3,
                        const 619i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v1 = bug;
                unsafe { __v0.unwrap()(__v1, c"val".as_ptr() as *mut u8, val as i64) };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            return INTEL_DRAM_UNKNOWN;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_626: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn bxt_get_dimm_info(dimm: &mut dram_dimm_info, val: u32) {
    (*dimm).width = bxt_get_dimm_width(val) as u8;
    (*dimm).ranks = bxt_get_dimm_ranks(val) as u8;
    // Size in register is Gb per DRAM device. Convert to total
    // Gb to match the way we report this for non-LP platforms.
    (*dimm).size = bxt_get_dimm_size(val)
        .wrapping_mul(
            intel_dimm_num_devices(
                (dimm as *mut dram_dimm_info) as *const dram_dimm_info,
            ),
        ) as u16;
}

fn bxt_get_dram_info(display: *mut intel_display, dram_info: *mut dram_info) -> i32 {
    let mut __slate_compound_0: __SlateRecord_i915_reg_defs_h_12 = unsafe {
        core::mem::zeroed()
    };
    let mut val: u32 = 0;
    let mut valid_ranks: u8 = 0;
    let mut i: i32 = 0;
    // Now read each DUNIT8/9/10/11 to check the rank of each dimms.
    i = BXT_D_CR_DRP0_DUNIT_START;
    while i <= BXT_D_CR_DRP0_DUNIT_END {
        let mut dimm: dram_dimm_info = dram_dimm_info::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(dimm) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize)
            };
        }
        let mut r#type: u32 = 0;
        val = unsafe {
            intel_mchbar_read(
                display,
                *{
                    __slate_compound_0 = __SlateRecord_i915_reg_defs_h_12 {
                        reg: 0x140000i32
                            .wrapping_add(
                                _PICK_EVEN!(i.wrapping_sub(8), 0x1000i32, 0x1200i32),
                            ) as u32,
                    };
                    core::ptr::addr_of_mut!(__slate_compound_0)
                },
            )
        };
        if val != 0xffffffff {
            unsafe {
                (*dram_info).num_channels = ((*dram_info).num_channels as i32)
                    .wrapping_add(1) as u8;
            }
            bxt_get_dimm_info(&mut dimm, val);
            r#type = bxt_get_dimm_type(val);
            let __ret_warn_on: i32 = (r#type != INTEL_DRAM_UNKNOWN
                && (unsafe { (*dram_info).r#type }) != INTEL_DRAM_UNKNOWN
                && (unsafe { (*dram_info).r#type }) != r#type) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"%s %s: [drm] %s".as_ptr() as *const u8,
                        dev_driver_string(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        dev_name(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        c"drm_WARN_ON(type != INTEL_DRAM_UNKNOWN && dram_info->type != INTEL_DRAM_UNKNOWN && dram_info->type != type)"
                            .as_ptr() as *mut u8,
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
                        sym __slate_asm_string_bxt_get_dram_info_4,
                        sym __slate_asm_string_bxt_get_dram_info_5,
                        const 660i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v3 = bug;
                unsafe {
                    __v2
                        .unwrap()(
                        __v3,
                        dev_driver_string(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        dev_name(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        c"drm_WARN_ON(type != INTEL_DRAM_UNKNOWN && dram_info->type != INTEL_DRAM_UNKNOWN && dram_info->type != type)"
                            .as_ptr() as *mut u8,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            unsafe {
                drm_dbg_kms__5!(
                    (*display).drm,
                    c"CH%u DIMM size: %u Gb, width: X%u, ranks: %u\n".as_ptr()
                        as *mut u8,
                    i.wrapping_sub(BXT_D_CR_DRP0_DUNIT_START),
                    dimm.size as i32,
                    dimm.width as i32,
                    dimm.ranks as i32
                );
            }
            if (valid_ranks as i32) == 0 {
                valid_ranks = dimm.ranks;
            }
            if r#type != INTEL_DRAM_UNKNOWN {
                unsafe {
                    (*dram_info).r#type = r#type;
                }
            }
        }
        i = i.wrapping_add(1);
    }
    if (unsafe { (*dram_info).r#type }) == INTEL_DRAM_UNKNOWN
        || (valid_ranks as i32) == 0 {
        dev_printk_index_wrap__4!(
            __drm_to_dev(unsafe { (*display).drm as *const drm_device }),
            c"[drm] couldn't get memory information\n".as_ptr() as *mut u8
        );
        return EINVAL.wrapping_neg();
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_627: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn icl_pcode_read_mem_global_info(
    display: *mut intel_display,
    dram_info: *mut dram_info,
) -> i32 {
    let mut val: u32 = 0;
    let mut ret: i32 = 0;
    ret = unsafe {
        intel_parent_pcode_read(
            display,
            (ICL_PCODE_MEM_SUBSYSYSTEM_INFO | ICL_PCODE_MEM_SS_READ_GLOBAL_INFO) as u32,
            core::ptr::addr_of_mut!(val),
            core::ptr::null_mut::<u32>(),
        )
    };
    if ret != 0 {
        return ret;
    }
    if (DISPLAY_VER!(display) as i32) >= 12 {
        match val & 0xf {
            0 => {
                unsafe {
                    (*dram_info).r#type = INTEL_DRAM_DDR4;
                }
            }
            1 => {
                unsafe {
                    (*dram_info).r#type = INTEL_DRAM_DDR5;
                }
            }
            2 => {
                unsafe {
                    (*dram_info).r#type = INTEL_DRAM_LPDDR5;
                }
            }
            3 => {
                unsafe {
                    (*dram_info).r#type = INTEL_DRAM_LPDDR4;
                }
            }
            4 => {
                unsafe {
                    (*dram_info).r#type = INTEL_DRAM_DDR3;
                }
            }
            5 => {
                unsafe {
                    (*dram_info).r#type = INTEL_DRAM_LPDDR3;
                }
            }
            _ => {
                let __ret_warn_on: i32 = true as i32;
                if unlikely!(__ret_warn_on) != 0 {
                    let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                        | 1i32 << 4i32;
                    unsafe {
                        __WARN_validate_printf(
                            c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                            c"val & 0xf".as_ptr() as *mut u8,
                            (val & 0xf) as i64,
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
                            sym __slate_asm_string_icl_pcode_read_mem_global_info_3,
                            sym __slate_asm_string_icl_pcode_read_mem_global_info_4,
                            const 714i32,
                            const 2321i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                    }
                    __v2 = bug;
                    unsafe {
                        __v1
                            .unwrap()(
                            __v2,
                            c"val & 0xf".as_ptr() as *mut u8,
                            (val & 0xf) as i64,
                        )
                    };
                    unsafe {
                        core::arch::asm!("", options(att_syntax));
                    }
                }
                (__ret_warn_on != 0) as i64;
                return EINVAL.wrapping_neg();
            }
        }
    } else {
        match val & 0xf {
            0 => {
                unsafe {
                    (*dram_info).r#type = INTEL_DRAM_DDR4;
                }
            }
            1 => {
                unsafe {
                    (*dram_info).r#type = INTEL_DRAM_DDR3;
                }
            }
            2 => {
                unsafe {
                    (*dram_info).r#type = INTEL_DRAM_LPDDR3;
                }
            }
            3 => {
                unsafe {
                    (*dram_info).r#type = INTEL_DRAM_LPDDR4;
                }
            }
            _ => {
                let __ret_warn_on: i32 = true as i32;
                if unlikely!(__ret_warn_on) != 0 {
                    let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                        | 1i32 << 4i32;
                    unsafe {
                        __WARN_validate_printf(
                            c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                            c"val & 0xf".as_ptr() as *mut u8,
                            (val & 0xf) as i64,
                        )
                    };
                    let mut __v6: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                    __v6 = unsafe {
                        core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                            __SCT__WARN_trap as *const (),
                        )
                    };
                    let mut __v7: *mut bug_entry;
                    let mut bug: *mut bug_entry = core::ptr::null_mut();
                    unsafe {
                        core::arch::asm!(
                            "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                            lateout(reg) bug,
                            sym __slate_asm_string_icl_pcode_read_mem_global_info_8,
                            sym __slate_asm_string_icl_pcode_read_mem_global_info_9,
                            const 732i32,
                            const 2321i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                    }
                    __v7 = bug;
                    unsafe {
                        __v6
                            .unwrap()(
                            __v7,
                            c"val & 0xf".as_ptr() as *mut u8,
                            (val & 0xf) as i64,
                        )
                    };
                    unsafe {
                        core::arch::asm!("", options(att_syntax));
                    }
                }
                (__ret_warn_on != 0) as i64;
                return EINVAL.wrapping_neg();
            }
        }
    }
    unsafe {
        (*dram_info).num_channels = ((val & 0xf0) >> 4i32) as u8;
        (*dram_info).num_qgv_points = ((val & 0xf00) >> 8i32) as u8;
        (*dram_info).num_psf_gv_points = ((val & 0x3000) >> 12i32) as u8;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_628: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_629: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn gen11_get_dram_info(display: *mut intel_display, dram_info: *mut dram_info) -> i32 {
    let mut ret: i32 = 0;
    ret = skl_dram_get_channels_info(display, dram_info);
    if ret != 0 {
        return ret;
    }
    icl_pcode_read_mem_global_info(display, dram_info)
}

fn gen12_get_dram_info(display: *mut intel_display, dram_info: *mut dram_info) -> i32 {
    icl_pcode_read_mem_global_info(display, dram_info)
}

fn xelpdp_get_dram_info(display: *mut intel_display, dram_info: *mut dram_info) -> i32 {
    let mut __slate_compound_0: __SlateRecord_i915_reg_defs_h_12 = unsafe {
        core::mem::zeroed()
    };
    let val: u32 = intel_de_read(
        display,
        unsafe {
            *{
                __slate_compound_0 = __SlateRecord_i915_reg_defs_h_12 {
                    reg: 0x45700,
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            }
        },
    );
    let mut __v1: u32;
    if __bf_cast_unsigned!(
        (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_764_3>() }) as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                    as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(3),
            ) as u32
    ) > __bf_cast_unsigned!(!0u64) {
        unsafe { __compiletime_assert_630() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v2: u32;
    if false {
        unsafe { __compiletime_assert_631() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_764_5>() }) as i32)
            as u32)
        .wrapping_add(
            ((1i32 as u32)
                    << 8u64
                        .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_sub(1)
                        .wrapping_sub((((-1i32 as u32) < (1i32 as u32)) as i32) as u64))
                .wrapping_sub(1)
                .wrapping_add(
                    (1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ),
                ) << 0i32
                & ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    )
                    >> ((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_mul(8)
                        .wrapping_sub(1)
                        .wrapping_sub(3),
        ) as u32) == 0 {
        unsafe { __compiletime_assert_632() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (if true {
        !((((core::mem::size_of::<__SlateRecord_intel_dram_c_764_6>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(3),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_764_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 0i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(3),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
    } else {
        0u32
    }) != 0 {
        unsafe { __compiletime_assert_633() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_764_8>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(3),
            ) as u32) as u64)
        .wrapping_add(
            1u64
                << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_764_9>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 0i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(3),
                        ) as u32) as u64)
                    .trailing_zeros() as i32),
        )
        & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_764_10>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 0i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(3),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_764_11>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 0i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(3),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            .wrapping_sub(1) != 0 {
        unsafe { __compiletime_assert_634() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v2 = ((val
        & (((core::mem::size_of::<__SlateRecord_intel_dram_c_764_13>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 0i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(3),
            ) as u32))
        >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_764_14>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 0i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(3),
                ) as u32) as u64)
            .trailing_zeros() as i32)) as u32;
    __v1 = __v2;
    match __v1 as u32 {
        0 => {
            unsafe {
                (*dram_info).r#type = INTEL_DRAM_DDR4;
            }
        }
        1 => {
            unsafe {
                (*dram_info).r#type = INTEL_DRAM_DDR5;
            }
        }
        2 => {
            unsafe {
                (*dram_info).r#type = INTEL_DRAM_LPDDR5;
            }
        }
        3 => {
            unsafe {
                (*dram_info).r#type = INTEL_DRAM_LPDDR4;
            }
        }
        4 => {
            unsafe {
                (*dram_info).r#type = INTEL_DRAM_DDR3;
            }
        }
        5 => {
            unsafe {
                (*dram_info).r#type = INTEL_DRAM_LPDDR3;
            }
        }
        8 => {
            let __ret_warn_on: i32 = ((unsafe {
                (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                    .__get_dgfx() as i32
            }) == 0) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"%s %s: [drm] %s".as_ptr() as *const u8,
                        dev_driver_string(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        dev_name(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        c"drm_WARN_ON(!display->platform.dgfx)".as_ptr() as *mut u8,
                    )
                };
                let mut __v4: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v4 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v5: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_xelpdp_get_dram_info_6,
                        sym __slate_asm_string_xelpdp_get_dram_info_7,
                        const 784i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v5 = bug;
                unsafe {
                    __v4
                        .unwrap()(
                        __v5,
                        dev_driver_string(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        dev_name(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        c"drm_WARN_ON(!display->platform.dgfx)".as_ptr() as *mut u8,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            unsafe {
                (*dram_info).r#type = INTEL_DRAM_GDDR;
            }
        }
        9 => {
            let __ret_warn_on: i32 = ((unsafe {
                (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                    .__get_dgfx() as i32
            }) == 0) as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"%s %s: [drm] %s".as_ptr() as *const u8,
                        dev_driver_string(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        dev_name(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        c"drm_WARN_ON(!display->platform.dgfx)".as_ptr() as *mut u8,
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
                        sym __slate_asm_string_xelpdp_get_dram_info_10,
                        sym __slate_asm_string_xelpdp_get_dram_info_11,
                        const 788i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v9 = bug;
                unsafe {
                    __v8
                        .unwrap()(
                        __v9,
                        dev_driver_string(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        dev_name(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        c"drm_WARN_ON(!display->platform.dgfx)".as_ptr() as *mut u8,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            unsafe {
                (*dram_info).r#type = INTEL_DRAM_GDDR_ECC;
            }
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                        c"val".as_ptr() as *mut u8,
                        val as i64,
                    )
                };
                let mut __v12: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v12 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v13: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_xelpdp_get_dram_info_14,
                        sym __slate_asm_string_xelpdp_get_dram_info_15,
                        const 792i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v13 = bug;
                unsafe { __v12.unwrap()(__v13, c"val".as_ptr() as *mut u8, val as i64) };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            return EINVAL.wrapping_neg();
        }
    }
    let mut __v16: u32;
    if __bf_cast_unsigned!(
        (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_796_3>() }) as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                    as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ),
                    ) << 4i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(7),
            ) as u32
    ) > __bf_cast_unsigned!(!0u64) {
        unsafe { __compiletime_assert_638() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v17: u32;
    if false {
        unsafe { __compiletime_assert_639() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_796_5>() }) as i32)
            as u32)
        .wrapping_add(
            ((1i32 as u32)
                    << 8u64
                        .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_sub(1)
                        .wrapping_sub((((-1i32 as u32) < (1i32 as u32)) as i32) as u64))
                .wrapping_sub(1)
                .wrapping_add(
                    (1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ),
                ) << 4i32
                & ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    )
                    >> ((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_mul(8)
                        .wrapping_sub(1)
                        .wrapping_sub(7),
        ) as u32) == 0 {
        unsafe { __compiletime_assert_640() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (if true {
        !((((core::mem::size_of::<__SlateRecord_intel_dram_c_796_6>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 4i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(7),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_796_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 4i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(7),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
    } else {
        0u32
    }) != 0 {
        unsafe { __compiletime_assert_641() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_796_8>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 4i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(7),
            ) as u32) as u64)
        .wrapping_add(
            1u64
                << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_796_9>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 4i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(7),
                        ) as u32) as u64)
                    .trailing_zeros() as i32),
        )
        & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_796_10>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 4i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(7),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_796_11>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 4i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(7),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            .wrapping_sub(1) != 0 {
        unsafe { __compiletime_assert_642() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v17 = ((val
        & (((core::mem::size_of::<__SlateRecord_intel_dram_c_796_13>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 4i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(7),
            ) as u32))
        >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_796_14>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 4i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(7),
                ) as u32) as u64)
            .trailing_zeros() as i32)) as u32;
    __v16 = __v17;
    unsafe {
        (*dram_info).num_channels = (__v16 as u32) as u8;
    }
    let mut __v18: u32;
    if __bf_cast_unsigned!(
        (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_797_3>() }) as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                    as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ),
                    ) << 8i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(11),
            ) as u32
    ) > __bf_cast_unsigned!(!0u64) {
        unsafe { __compiletime_assert_643() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v19: u32;
    if false {
        unsafe { __compiletime_assert_644() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_797_5>() }) as i32)
            as u32)
        .wrapping_add(
            ((1i32 as u32)
                    << 8u64
                        .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_sub(1)
                        .wrapping_sub((((-1i32 as u32) < (1i32 as u32)) as i32) as u64))
                .wrapping_sub(1)
                .wrapping_add(
                    (1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ),
                ) << 8i32
                & ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    )
                    >> ((const { core::mem::size_of::<u32>() }) as u64)
                        .wrapping_mul(8)
                        .wrapping_sub(1)
                        .wrapping_sub(11),
        ) as u32) == 0 {
        unsafe { __compiletime_assert_645() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (if true {
        !((((core::mem::size_of::<__SlateRecord_intel_dram_c_797_6>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 8i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(11),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_797_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 8i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(11),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
    } else {
        0u32
    }) != 0 {
        unsafe { __compiletime_assert_646() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_797_8>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 8i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(11),
            ) as u32) as u64)
        .wrapping_add(
            1u64
                << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_797_9>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 8i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(11),
                        ) as u32) as u64)
                    .trailing_zeros() as i32),
        )
        & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_797_10>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 8i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(11),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_797_11>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 8i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(11),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            .wrapping_sub(1) != 0 {
        unsafe { __compiletime_assert_647() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v19 = ((val
        & (((core::mem::size_of::<__SlateRecord_intel_dram_c_797_13>() as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 8i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(11),
            ) as u32))
        >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_797_14>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 8i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(11),
                ) as u32) as u64)
            .trailing_zeros() as i32)) as u32;
    __v18 = __v19;
    unsafe {
        (*dram_info).num_qgv_points = (__v18 as u32) as u8;
    }
    // Wa_16030862157
    // MEM_SS_INFO_GLOBAL populated-channel field is only 4 bits and
    // cannot encode 16, so on Xe3p the BIOS programs the saturated field
    // value (0xf) to indicate the fully-populated 16-channel config (4
    // memory controllers x 4 channels). Interpret it as 16.
    let __v20: bool = if intel_display_wa__8!(
        display,
        INTEL_DISPLAY_WA_16030862157 as i32
    ) {
        let __v21: u32 = unsafe { (*dram_info).num_channels as u32 };
        let mut __v22: u32;
        if false {
            unsafe { __compiletime_assert_648() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_808_2>() })
                as i32) as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 4i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> ((const { core::mem::size_of::<u32>() }) as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(7),
            ) as u32) == 0 {
            unsafe { __compiletime_assert_649() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        if (if true {
            (!((((core::mem::size_of::<__SlateRecord_intel_dram_c_808_3>() as i32)
                    as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 4i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(7),
                ) as u32)
                >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_808_4>() as i32)
                            as u32)
                        .wrapping_add(
                            ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                ) << 4i32
                                & ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    )
                                    >> (core::mem::size_of::<u32>() as u64)
                                        .wrapping_mul(8)
                                        .wrapping_sub(1)
                                        .wrapping_sub(7),
                        ) as u32) as u64)
                    .trailing_zeros() as i32)) as u64) & 0u64.wrapping_add(0u64)
        } else {
            0u64
        }) != 0 {
            unsafe { __compiletime_assert_650() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_808_5>() as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        ) << 4i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            )
                            >> (core::mem::size_of::<u32>() as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(7),
                ) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_808_6>()
                                as i32) as u32)
                            .wrapping_add(
                                ((1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ))
                                    .wrapping_sub(1)
                                    .wrapping_add(
                                        (1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ),
                                    ) << 4i32
                                    & ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        )
                                        >> (core::mem::size_of::<u32>() as u64)
                                            .wrapping_mul(8)
                                            .wrapping_sub(1)
                                            .wrapping_sub(7),
                            ) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_808_7>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 4i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(7),
                    ) as u32) as u64)
                .wrapping_add(
                    1u64
                        << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_808_8>()
                                    as i32) as u32)
                                .wrapping_add(
                                    ((1i32 as u32)
                                            << 8u64
                                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                .wrapping_sub(1)
                                                .wrapping_sub(
                                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                ))
                                        .wrapping_sub(1)
                                        .wrapping_add(
                                            (1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ),
                                        ) << 4i32
                                        & ((1i32 as u32)
                                                << 8u64
                                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                    .wrapping_sub(1)
                                                    .wrapping_sub(
                                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                    ))
                                            .wrapping_sub(1)
                                            .wrapping_add(
                                                (1i32 as u32)
                                                    << 8u64
                                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                                        .wrapping_sub(1)
                                                        .wrapping_sub(
                                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                                        ),
                                            )
                                            >> (core::mem::size_of::<u32>() as u64)
                                                .wrapping_mul(8)
                                                .wrapping_sub(1)
                                                .wrapping_sub(7),
                                ) as u32) as u64)
                            .trailing_zeros() as i32),
                )
                .wrapping_sub(1) != 0 {
            unsafe { __compiletime_assert_651() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        if (__bf_cast_unsigned!(
            (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_808_11>() })
                    as i32) as u32)
                .wrapping_add(
                    ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(
                                    (const { core::mem::size_of::<u32>() }) as u64,
                                )
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                        as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ),
                        ) << 4i32
                        & ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(
                                        (const { core::mem::size_of::<u32>() }) as u64,
                                    )
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                            as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(
                                            (const { core::mem::size_of::<u32>() }) as u64,
                                        )
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((1i32.wrapping_neg() as u32) < (1i32 as u32)) as i32)
                                                as u64,
                                        ),
                            )
                            >> ((const { core::mem::size_of::<u32>() }) as u64)
                                .wrapping_mul(8)
                                .wrapping_sub(1)
                                .wrapping_sub(7),
                ) as u32
        ) as u64) > __bf_cast_unsigned__3!(!0u64) {
            unsafe { __compiletime_assert_652() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v22 = ((((core::mem::size_of::<__SlateRecord_intel_dram_c_808_13>() as i32)
                as u32)
            .wrapping_add(
                ((1i32 as u32)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                            .wrapping_sub(1)
                            .wrapping_sub(
                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                            ))
                    .wrapping_sub(1)
                    .wrapping_add(
                        (1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ),
                    ) << 4i32
                    & ((1i32 as u32)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                .wrapping_sub(1)
                                .wrapping_sub(
                                    (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                ))
                        .wrapping_sub(1)
                        .wrapping_add(
                            (1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ),
                        )
                        >> (core::mem::size_of::<u32>() as u64)
                            .wrapping_mul(8)
                            .wrapping_sub(1)
                            .wrapping_sub(7),
            ) as u32)
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_808_14>() as i32)
                        as u32)
                    .wrapping_add(
                        ((1i32 as u32)
                                << 8u64
                                    .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                    .wrapping_sub(1)
                                    .wrapping_sub(
                                        (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                    ))
                            .wrapping_sub(1)
                            .wrapping_add(
                                (1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ),
                            ) << 4i32
                            & ((1i32 as u32)
                                    << 8u64
                                        .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                        .wrapping_sub(1)
                                        .wrapping_sub(
                                            (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                        ))
                                .wrapping_sub(1)
                                .wrapping_add(
                                    (1i32 as u32)
                                        << 8u64
                                            .wrapping_mul(core::mem::size_of::<u32>() as u64)
                                            .wrapping_sub(1)
                                            .wrapping_sub(
                                                (((-1i32 as u32) < (1i32 as u32)) as i32) as u64,
                                            ),
                                )
                                >> (core::mem::size_of::<u32>() as u64)
                                    .wrapping_mul(8)
                                    .wrapping_sub(1)
                                    .wrapping_sub(7),
                    ) as u32) as u64)
                .trailing_zeros() as i32)) as u32;
        __v21 == (__v22 as u32)
    } else {
        false
    };
    if __v20 {
        unsafe {
            (*dram_info).num_channels = 16;
        }
    }
    if (DISPLAY_VER!(display) as i32) >= 35 {
        let mut __v23: u32;
        if __bf_cast_unsigned!(
            (((const { core::mem::size_of::<__SlateRecord_intel_dram_c_812_3>() })
                    as i32) as u64)
                .wrapping_add(1u64 << 12i32) as u32
        ) > __bf_cast_unsigned!(!0u64) {
            unsafe { __compiletime_assert_653() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        let mut __v24: u32;
        if false {
            unsafe { __compiletime_assert_654() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        if ((((const { core::mem::size_of::<__SlateRecord_intel_dram_c_812_5>() })
                as i32) as u64)
            .wrapping_add(1u64 << 12i32) as u32) == 0 {
            unsafe { __compiletime_assert_655() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        if (if true {
            !((((core::mem::size_of::<__SlateRecord_intel_dram_c_812_6>() as i32) as u64)
                .wrapping_add(1u64 << 12i32) as u32)
                >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_812_7>() as i32)
                            as u64)
                        .wrapping_add(1u64 << 12i32) as u32) as u64)
                    .trailing_zeros() as i32)) & 0u32.wrapping_add(0u32)
        } else {
            0u32
        }) != 0 {
            unsafe { __compiletime_assert_656() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        if ((((core::mem::size_of::<__SlateRecord_intel_dram_c_812_8>() as i32) as u64)
                .wrapping_add(1u64 << 12i32) as u32) as u64)
            .wrapping_add(
                1u64
                    << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_812_9>()
                                as i32) as u64)
                            .wrapping_add(1u64 << 12i32) as u32) as u64)
                        .trailing_zeros() as i32),
            )
            & ((((core::mem::size_of::<__SlateRecord_intel_dram_c_812_10>() as i32)
                        as u64)
                    .wrapping_add(1u64 << 12i32) as u32) as u64)
                .wrapping_add(
                    1u64
                        << (((((core::mem::size_of::<__SlateRecord_intel_dram_c_812_11>()
                                    as i32) as u64)
                                .wrapping_add(1u64 << 12i32) as u32) as u64)
                            .trailing_zeros() as i32),
                )
                .wrapping_sub(1) != 0 {
            unsafe { __compiletime_assert_657() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v24 = ((val
            & (((core::mem::size_of::<__SlateRecord_intel_dram_c_812_13>() as i32)
                    as u64)
                .wrapping_add(1u64 << 12i32) as u32))
            >> (((((core::mem::size_of::<__SlateRecord_intel_dram_c_812_14>() as i32)
                        as u64)
                    .wrapping_add(1u64 << 12i32) as u32) as u64)
                .trailing_zeros() as i32)) as u32;
        __v23 = __v24;
        unsafe {
            (*dram_info).ecc_impacting_de_bw = (__v23 as u32) != 0;
        }
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_635: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_636: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_637: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[unsafe(no_mangle)]
extern "C" fn intel_dram_detect(display: *mut intel_display) -> i32 {
    let mut dram_info: *mut dram_info = core::ptr::null_mut();
    let mut ret: i32 = 0;
    if (unsafe {
        (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0.__get_dg2()
            as i32
    }) != 0 || !HAS_DISPLAY!(display) {
        return 0;
    }
    dram_info = drmm_kzalloc(
        unsafe { (*display).drm },
        core::mem::size_of::<dram_info>() as u64,
        GFP_KERNEL!(),
    ) as *mut dram_info;
    if ::slate_support::opaque_is_null(dram_info) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*display).dram.info = dram_info as *const dram_info;
    }
    if (DISPLAY_VER!(display) as i32) >= 14 {
        ret = xelpdp_get_dram_info(display, dram_info);
    } else {
        if (DISPLAY_VER!(display) as i32) >= 12 {
            ret = gen12_get_dram_info(display, dram_info);
        } else {
            if (DISPLAY_VER!(display) as i32) >= 11 {
                ret = gen11_get_dram_info(display, dram_info);
            } else {
                if (unsafe {
                    (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                        .__get_broxton() as i32
                }) != 0
                    || (unsafe {
                        (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                            .__get_geminilake() as i32
                    }) != 0 {
                    ret = bxt_get_dram_info(display, dram_info);
                } else {
                    if (DISPLAY_VER!(display) as i32) >= 9 {
                        ret = skl_get_dram_info(display, dram_info);
                    } else {
                        ret = i915_get_dram_info(display, dram_info);
                    }
                }
            }
        }
    }
    unsafe {
        drm_dbg_kms__2!(
            (*display).drm,
            c"DRAM type: %s\n".as_ptr() as *mut u8,
            intel_dram_type_str((*dram_info).r#type)
        );
        drm_dbg_kms__2!(
            (*display).drm,
            c"DRAM channels: %u\n".as_ptr() as *mut u8,
            (*dram_info).num_channels as i32
        );
        drm_dbg_kms__2!(
            (*display).drm,
            c"Num QGV points %u\n".as_ptr() as *mut u8,
            (*dram_info).num_qgv_points as i32
        );
        drm_dbg_kms__2!(
            (*display).drm,
            c"Num PSF GV points %u\n".as_ptr() as *mut u8,
            (*dram_info).num_psf_gv_points as i32
        );
    }
    // TODO: Do we want to abort probe on dram detection failures?
    if ret != 0 {
        return 0;
    }
    0
}

/// Returns NULL for platforms that don't have dram info. Avoid overzealous NULL
/// checks, and prefer not dereferencing on platforms that shouldn't look at dram
/// info, to catch accidental and incorrect dram info checks.
#[unsafe(no_mangle)]
extern "C" fn intel_dram_info(display: *mut intel_display) -> *const dram_info {
    unsafe { (*display).dram.info }
}

static __slate_asm_string_bxt_get_dimm_ranks_2: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_bxt_get_dimm_ranks_3: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_bxt_get_dimm_size_2: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_bxt_get_dimm_size_3: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_bxt_get_dimm_type_2: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_bxt_get_dimm_type_3: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_bxt_get_dram_info_4: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_bxt_get_dram_info_5: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_i9xx_fsb_freq_3: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_i9xx_fsb_freq_4: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_i9xx_fsb_freq_8: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_i9xx_fsb_freq_9: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_icl_get_dimm_l_width_4: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_icl_get_dimm_l_width_5: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_icl_get_dimm_s_width_4: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_icl_get_dimm_s_width_5: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_icl_pcode_read_mem_global_info_3: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_icl_pcode_read_mem_global_info_4: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_icl_pcode_read_mem_global_info_8: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_icl_pcode_read_mem_global_info_9: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_skl_get_dimm_l_width_4: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_skl_get_dimm_l_width_5: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_skl_get_dimm_s_width_4: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_skl_get_dimm_s_width_5: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_skl_get_dram_type_3: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_skl_get_dram_type_4: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_xelpdp_get_dram_info_10: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_xelpdp_get_dram_info_11: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_xelpdp_get_dram_info_14: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_xelpdp_get_dram_info_15: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";

static __slate_asm_string_xelpdp_get_dram_info_6: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_xelpdp_get_dram_info_7: [u8; 71] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_dram.c\0";
