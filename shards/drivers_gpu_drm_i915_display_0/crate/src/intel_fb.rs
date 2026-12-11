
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
//! Copyright © 2021 Intel Corporation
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
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
//! Begin/end of an instrumentation safe region
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! warning conditions
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
//! # chars in a path name including nul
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
//! Prevent speculative execution past this barrier.
//! Check at compile time that something is of a particular type.
//! Always evaluates to 1 so you may use it easily in comparisons.
//! This counts to 15. Any more, it will return 16th argument.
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
//! restart by calling sys_restart_syscall
//! for_each_set_bit_wrap - iterate over all set bits starting from @start, and
//! wrapping around the end of bitmap.
//! @bit: offset for current iteration
//! @addr: bitmap address to base the search on
//! @size: bitmap size in number of bits
//! @start: Starting bit for bitmap traversing, wrapping around the bitmap end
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
//! do_div - returns 2 values: calculate remainder and update new dividend
//! @n: uint64_t dividend (will be updated)
//! @base: uint32_t divisor
//!
//! Summary:
//! ``uint32_t remainder = n % base;``
//! ``n = n / base;``
//!
//! Return: (uint32_t)remainder
//!
//! NOTE: macro parameter @n is evaluated multiple times,
//! beware of side effects!
//! This looks more complex than it should be. But we need to
//! get the type for the ~ right in round_down (it needs to be
//! as wide as the result!), and we want to evaluate the macro
//! arguments just once each.
//! for_each_if - helper for handling conditionals in various for_each macros
//! @condition: The condition to check
//!
//! Typical use::
//!
//! 	#define for_each_foo_bar(x, y) \'
//! 		list_for_each_entry(x, y->list, head) \'
//! 			for_each_if(x->something == SOMETHING)
//!
//! The for_each_if() macro makes the use of for_each_foo_bar() less error
//! prone.
//! lower_32_bits - return bits 0-31 of a number
//! @n: the number we're accessing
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
//! New user namespace
//! These constants are defined in the MSan LLVM instrumentation pass.
//! ignore signal
//! bit-flags
//! Convenience macros for the sake of set_current_state:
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
//! Helper macro to avoid gfp flags if they are the default one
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
//! When adding a new stereo mode don't forget to adjust DRM_MODE_FLAGS_3D_MAX
//! (define not exposed to user space).
//! See the comment in asm-generic/io.h about ioremap_np().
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
//! Must be a compile-time constant, so implement it as a macro
//! return the ->next pointer of a list_head in an rcu safe
//! way, we must not access it directly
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
//! Bits set in the VMA until the stack is in its final location
//! return the first ptr or next element in an RCU protected list
//! Keep unconverted code working
//! used to be O_SYNC, see below
//! Valid hint values for F_{GET,SET}_RW_HINT. 0 is "not set", or can be
//! used to clear any hints previously set.
//! Gives us 8 prio classes with 13-bits of data for each class
//! per-IO O_SYNC
//! File supports atomic writes
//! number of env pointers
//! Generate SD flag indexes
//! Desired design of maximum size and alignment (see RFC2553)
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
//! DMA_ATTR_WRITE_COMBINE: Specifies that writes to the mapping may be
//! buffered to improve performance.
//! Number of standard BARs
//! Number of reset methods used in pci_reset_fn_methods array in pci.c
//! Number of bits in the handle that stack depot doesn't use. Users may store
//! information in them via stack_depot_set/get_extra_bits.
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
//! including 0
//! Amount of SAGV/QGV points, BSpec precisely defines this
//! Helpful configuration macro to be used in tables etc.
//! The microseconds/nanosecond delay multiplicators are used to convert a
//! constant microseconds/nanoseconds value to a value which can be used by the
//! architectures specific implementation to transform it into loops.
//! This macro is used to tag functions as "printf-like" because
//! some compilers (like GCC) can catch printf format string problems.
//! Value returned by acpi_os_get_thread_id. There is no standard "thread_id"
//! across operating systems or even the various UNIX systems. Since ACPICA
//! only needs the thread ID as a unique thread identifier, we use a u64
//! as the only common data type - it will accommodate any type of pointer or
//! any type of integer. It is up to the host-dependent OSL to cast the
//! native thread ID type to a u64 (in acpi_os_get_thread_id).
//! For values, see Producer/Consumer above
//! The maximum expected number of CSI-2 data lanes.
//!
//! This number is not expected to ever have to be equal to or greater than the
//! number of bits in an unsigned long variable, but if it needs to be increased
//! above that limit, code will need to be adjusted accordingly.
//! DWORD 3
//! should be >= TASK_COMM_LEN
//! in linux/sched.h
//! hlist_nulls_first_rcu - returns the first element of the hash list.
//! @head: the head of the list.
//! define the enumeration of all cgroup subsystems
//! To avoid confusing the compiler (and generating warnings) with code
//! that attempts to access what would be a 0-element array (i.e. sized
//! to a potentially empty array when CGROUP_SUBSYS_COUNT == 0), this
//! constant expression can be added.
//! kunmap_local - Unmap a page mapped via kmap_local_page().
//! @__addr: An address within the page mapped
//!
//! @__addr can be any address within the mapped page.  Commonly it is the
//! address return from kmap_local_page(), but it can also include offsets.
//!
//! Unmapping should be done in the reverse order of the mapping.  See
//! kmap_local_page() for details.
//! 31 pointers + header align the folio_batch structure to a power of two
//! Receiver Capability
//!  + ((B + 0.000122)*4096))
//! VESA Display Stream Compression DSC 1.2 constants
//! 32 bpp RGB
//! DRM_FORMAT_MAX_PLANES - maximum number of planes a DRM format can have
//! Following Macros take a byte at a time for bit(s) masking
//!
//! TODO: HDCP_2_2_MAX_CONTENT_STREAMS_CNT is based upon actual
//! H/W MST streams capacity.
//! This required to be moved out to platform specific header.
//! Each region is a minimum of 16k, and there are at most 255 of them.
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
// I/O error
// No such device or address
// Argument list too long
// Try again
// Permission denied
// Bad address
// Device or resource busy
// No such device
// Not a typewriter
// Text file busy
// No space left on device
// Invalid system call number
// Protocol error
// Value too large for defined data type
// Operation not supported on transport endpoint
// Memory page has hardware error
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
// container_of_const - cast a member of a structure out to the containing
// 			structure and preserve the const-ness of the pointer
// @ptr:		the pointer to the member
// @type:		the type of the container struct this is embedded in.
// @member:		the name of the member within the struct.
//
// Always prefer container_of_const() instead of container_of() in new code.
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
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
// modpost check for section mismatches during the kernel build.
// A section mismatch happens when there are references from a
// code or data section to an init section (both code or data).
// The init sections are (for most archs) discarded by the kernel
// when early init has completed so all such references are potential bugs.
// For exit sections the same issue exists.
//
// The following markers are used for the cases where the reference to
// the *init / *exit section (code or data) is valid and will teach
// modpost not to issue a warning.  Intended semantics is that a code or
// data tagged __ref* can reference code or data from init section without
// producing a warning (of course, no warning does not mean code is
// correct, so optimally document why the __ref is needed and why it's OK).
//
// The markers follow same syntax rules as __init / __initdata.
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
// N 32-bit words worth of info
// N 32-bit bug flags
// "tsc" Time Stamp Counter
// "apic" Onboard APIC
// "acpi" ACPI via MSR
// "sse"
// "rdtscp" RDTSCP
// "rep_good" REP microcode works well
// "monitor" MONITOR/MWAIT support
// "est" Enhanced SpeedStep
// "popcnt" POPCNT instruction
// "3dnowprefetch" 3DNow prefetch instructions
// "pti" Kernel Page Table Isolation enabled
// "ibpb" Indirect Branch Prediction Barrier without a guaranteed RSB flush
// Xen paravirtual guest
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
// "hwp" Intel Hardware P-states
// "ospke" OS Protection Keys Enable
// Shadow stack
// "la57" 5-level page tables
// "rdpid" RDPID instruction
// "fsrm" Fast Short Rep Mov
// "serialize" SERIALIZE instruction
// LFENCE always serializing / synchronizes RDTSC
// BUG word(s)
// "apic_c1e" AMD Erratum 400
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
// min_t - return minimum of two values, using the specified type
// @type: data type to use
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
// Same as above but for u64 dividends. divisor must be a 32-bit
// number.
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
// SCHED_ISO: reserved but not implemented yet
// disable sas during sighandling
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
// GFP_ZONE_BAD is a bitmap for all combinations of __GFP_DMA, __GFP_DMA32
// __GFP_HIGHMEM and __GFP_MOVABLE that are not permitted. One flag per
// entry starting with bit 0. Bit is set if the combination is not
// allowed.
// Currently stuck as a macro due to indirect forward reference to
// linux/mmzone.h's __section_mem_map_addr() definition:
// All top-level MITIGATION_PAGE_TABLE_ISOLATION page tables are order-1 pages
// (8k-aligned and 8k in size).  The kernel one is at the beginning 4k and
// the user one is in the last 4k.  To switch between them, you
// just need to flip the 12th bit in their addresses.
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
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
// Generate SD flag bits
// Implementation specific max size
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
// Device/Port type
// Root Port
// Link Control
// Root Control
// Link Control 2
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
// The maximum constant udelay/ndelay value picked out of thin air to prevent
// too long constant udelays/ndelays.
// Flexible array members are not allowed to be part of a union under
// C99, but this is not for any technical reason. Work around the
// limitation.
// Fixed by ACPI spec
// DWORD 5
// hlist_nulls_next_rcu - returns the element of the list after @node.
// @node: element of the list.
// hlist_nulls_pprev_rcu - returns the dereferenced pprev of @node.
// @node: element of the list.
// task_css_check - obtain css for (task, subsys) w/ extra access conds
// @task: the target task
// @subsys_id: the target subsystem ID
// @__c: extra condition expression to be passed to rcu_dereference_check()
//
// Return the cgroup_subsys_state for the (@task, @subsys_id) pair.  The
// synchronization rules are the same as task_css_set_check().
// 1.3
// 1.2
// 2.0
// eDP
// XXX 1.2?
// 16-bit little-endian
// DP 1.4
// eDP 1.4
// eDP 1.4
// DP-HDMI2.1 PCON DSC ENCODER SUPPORT
// 0x92 through 0x9E
// DSC Capabilities 0x60 through 0x6F
// [31:0] x:R:G:B 8:8:8:8 little endian
// [31:0] x:B:G:R 8:8:8:8 little endian
// [31:0] A:R:G:B 8:8:8:8 little endian
// [31:0] A:B:G:R 8:8:8:8 little endian
// [31:0] x:R:G:B 2:10:10:10 little endian
// [31:0] x:B:G:R 2:10:10:10 little endian
// [31:0] A:R:G:B 2:10:10:10 little endian
// [31:0] A:B:G:R 2:10:10:10 little endian
// Half-Floating point - 16b/component
// IEEE 754-2008 binary16 half-precision float
// [15:0] sign:exponent:mantissa 1:5:10
// [63:0] x:R:G:B 16:16:16:16 little endian
// [63:0] x:B:G:R 16:16:16:16 little endian
// [63:0] A:R:G:B 16:16:16:16 little endian
// [63:0] A:B:G:R 16:16:16:16 little endian
// packed YCbCr
// [31:0] Cr0:Y1:Cb0:Y0 8:8:8:8 little endian
// [31:0] Cb0:Y1:Cr0:Y0 8:8:8:8 little endian
// [31:0] Y1:Cr0:Y0:Cb0 8:8:8:8 little endian
// [31:0] Y1:Cb0:Y0:Cr0 8:8:8:8 little endian
// [31:0] X:Y:Cb:Cr 8:8:8:8 little endian
// 2 plane YCbCr
// index 0 = Y plane, [7:0] Y
// index 1 = Cr:Cb plane, [15:0] Cr:Cb little endian
// or
// index 1 = Cb:Cr plane, [15:0] Cb:Cr little endian
// 2x2 subsampled Cr:Cb plane
// 2 plane YCbCr MSB aligned
// index 0 = Y plane, [15:0] Y:x [10:6] little endian
// index 1 = Cr:Cb plane, [31:0] Cr:x:Cb:x [10:6:10:6] little endian
// 2x2 subsampled Cr:Cb plane 10 bits per channel
// 2 plane YCbCr MSB aligned
// index 0 = Y plane, [15:0] Y:x [12:4] little endian
// index 1 = Cr:Cb plane, [31:0] Cr:x:Cb:x [12:4:12:4] little endian
// 2x2 subsampled Cr:Cb plane 12 bits per channel
// 2 plane YCbCr MSB aligned
// index 0 = Y plane, [15:0] Y little endian
// index 1 = Cr:Cb plane, [31:0] Cr:Cb [16:16] little endian
// 2x2 subsampled Cr:Cb plane 16 bits per channel
// Intel X-tiling layout
//
// This is a tiled layout using 4Kb tiles (except on gen2 where the tiles 2Kb)
// in row-major layout. Within the tile bytes are laid out row-major, with
// a platform-dependent stride. On top of that the memory can apply
// platform-depending swizzling of some higher address bits into bit6.
//
// Note that this layout is only accurate on intel gen 8+ or valleyview chipsets.
// On earlier platforms the is highly platforms specific and not useful for
// cross-driver sharing. It exists since on a given platform it does uniquely
// identify the layout in a simple way for i915-specific userspace, which
// facilitated conversion of userspace to modifiers. Additionally the exact
// format on some really old platforms is not known.
// Intel color control surface (CCS) for render compression
//
// The framebuffer format must be one of the 8:8:8:8 RGB formats.
// The main surface will be plane index 0 and must be Y/Yf-tiled,
// the CCS will be plane index 1.
//
// Each CCS tile matches a 1024x512 pixel area of the main surface.
// To match certain aspects of the 3D hardware the CCS is
// considered to be made up of normal 128Bx32 Y tiles, Thus
// the CCS pitch must be specified in multiples of 128 bytes.
//
// In reality the CCS tile appears to be a 64Bx64 Y tile, composed
// of QWORD (8 bytes) chunks instead of OWORD (16 bytes) chunks.
// But that fact is not relevant unless the memory is accessed
// directly.
// Intel color control surfaces (CCS) for Gen-12 render compression.
//
// The main surface is Y-tiled and at plane index 0, the CCS is linear and
// at index 1. A 64B CCS cache line corresponds to an area of 4x1 tiles in
// main surface. In other words, 4 bits in CCS map to a main surface cache
// line pair. The main surface pitch is required to be a multiple of four
// Y-tile widths.
// Intel color control surfaces (CCS) for Gen-12 media compression
//
// The main surface is Y-tiled and at plane index 0, the CCS is linear and
// at index 1. A 64B CCS cache line corresponds to an area of 4x1 tiles in
// main surface. In other words, 4 bits in CCS map to a main surface cache
// line pair. The main surface pitch is required to be a multiple of four
// Y-tile widths. For semi-planar formats like NV12, CCS planes follow the
// Y and UV planes i.e., planes 0 and 1 are used for Y and UV surfaces,
// planes 2 and 3 for the respective CCS.
// Intel Color Control Surface with Clear Color (CCS) for Gen-12 render
// compression.
//
// The main surface is Y-tiled and is at plane index 0 whereas CCS is linear
// and at index 1. The clear color is stored at index 2, and the pitch should
// be 64 bytes aligned. The clear color structure is 256 bits. The first 128 bits
// represents Raw Clear Color Red, Green, Blue and Alpha color each represented
// by 32 bits. The raw clear color is consumed by the 3d engine and generates
// the converted clear color of size 64 bits. The first 32 bits store the Lower
// Converted Clear Color value and the next 32 bits store the Higher Converted
// Clear Color value when applicable. The Converted Clear Color values are
// consumed by the DE. The last 64 bits are used to store Color Discard Enable
// and Depth Clear Value Valid which are ignored by the DE. A CCS cache line
// corresponds to an area of 4x1 tiles in the main surface. The main surface
// pitch is required to be a multiple of 4 tile widths.
// Intel Tile 4 layout
//
// This is a tiled layout using 4KB tiles in a row-major layout. It has the same
// shape as Tile Y at two granularities: 4KB (128B x 32) and 64B (16B x 4). It
// only differs from Tile Y at the 256B granularity in between. At this
// granularity, Tile Y has a shape of 16B x 32 rows, but this tiling has a shape
// of 64B x 8 rows.
// Intel color control surfaces (CCS) for DG2 render compression.
//
// The main surface is Tile 4 and at plane index 0. The CCS data is stored
// outside of the GEM object in a reserved memory area dedicated for the
// storage of the CCS data for all RC/RC_CC/MC compressible GEM objects. The
// main surface pitch is required to be a multiple of four Tile 4 widths.
// Intel color control surfaces (CCS) for DG2 media compression.
//
// The main surface is Tile 4 and at plane index 0. For semi-planar formats
// like NV12, the Y and UV planes are Tile 4 and are located at plane indices
// 0 and 1, respectively. The CCS for all planes are stored outside of the
// GEM object in a reserved memory area dedicated for the storage of the
// CCS data for all RC/RC_CC/MC compressible GEM objects. The main surface
// pitch is required to be a multiple of four Tile 4 widths.
// Intel Color Control Surface with Clear Color (CCS) for DG2 render compression.
//
// The main surface is Tile 4 and at plane index 0. The CCS data is stored
// outside of the GEM object in a reserved memory area dedicated for the
// storage of the CCS data for all RC/RC_CC/MC compressible GEM objects. The
// main surface pitch is required to be a multiple of four Tile 4 widths. The
// clear color is stored at plane index 1 and the pitch should be 64 bytes
// aligned. The format of the 256 bits of clear color data matches the one used
// for the I915_FORMAT_MOD_Y_TILED_GEN12_RC_CCS_CC modifier, see its description
// for details.
// Intel Color Control Surfaces (CCS) for display ver. 14 render compression.
//
// The main surface is tile4 and at plane index 0, the CCS is linear and
// at index 1. A 64B CCS cache line corresponds to an area of 4x1 tiles in
// main surface. In other words, 4 bits in CCS map to a main surface cache
// line pair. The main surface pitch is required to be a multiple of four
// tile4 widths.
// Intel Color Control Surfaces (CCS) for display ver. 14 media compression
//
// The main surface is tile4 and at plane index 0, the CCS is linear and
// at index 1. A 64B CCS cache line corresponds to an area of 4x1 tiles in
// main surface. In other words, 4 bits in CCS map to a main surface cache
// line pair. The main surface pitch is required to be a multiple of four
// tile4 widths. For semi-planar formats like NV12, CCS planes follow the
// Y and UV planes i.e., planes 0 and 1 are used for Y and UV surfaces,
// planes 2 and 3 for the respective CCS.
// Intel Color Control Surface with Clear Color (CCS) for display ver. 14 render
// compression.
//
// The main surface is tile4 and is at plane index 0 whereas CCS is linear
// and at index 1. The clear color is stored at index 2, and the pitch should
// be ignored. The clear color structure is 256 bits. The first 128 bits
// represents Raw Clear Color Red, Green, Blue and Alpha color each represented
// by 32 bits. The raw clear color is consumed by the 3d engine and generates
// the converted clear color of size 64 bits. The first 32 bits store the Lower
// Converted Clear Color value and the next 32 bits store the Higher Converted
// Clear Color value when applicable. The Converted Clear Color values are
// consumed by the DE. The last 64 bits are used to store Color Discard Enable
// and Depth Clear Value Valid which are ignored by the DE. A CCS cache line
// corresponds to an area of 4x1 tiles in the main surface. The main surface
// pitch is required to be a multiple of 4 tile widths.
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
        __ALIGN_KERNEL!($x, $a)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__2 {
    () => {
        ((core::mem::size_of::<[intel_modifier_desc; 18]>() as u64)
                / (core::mem::size_of::<intel_modifier_desc>() as u64))
            .wrapping_add(__must_be_array__210!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__12 {
    () => {
        ((core::mem::size_of::<[intel_remapped_plane_info; 4]>() as u64)
                / (core::mem::size_of::<intel_remapped_plane_info>() as u64))
            .wrapping_add(__must_be_array__126!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__65 {
    () => {
        ((core::mem::size_of::<[intel_remapped_plane_info; 2]>() as u64)
                / (core::mem::size_of::<intel_remapped_plane_info>() as u64))
            .wrapping_add(__must_be_array__14!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__123 {
    () => {
        ((core::mem::size_of::<[intel_remapped_plane_info; 4]>() as u64)
                / (core::mem::size_of::<intel_remapped_plane_info>() as u64))
            .wrapping_add(__must_be_array__8!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__177 {
    () => {
        ((core::mem::size_of::<[intel_modifier_desc; 18]>() as u64)
                / (core::mem::size_of::<intel_modifier_desc>() as u64))
            .wrapping_add(__must_be_array__10!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__191 {
    () => {
        ((core::mem::size_of::<[intel_remapped_plane_info; 2]>() as u64)
                / (core::mem::size_of::<intel_remapped_plane_info>() as u64))
            .wrapping_add(__must_be_array__186!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__206 {
    () => {
        ((core::mem::size_of::<[intel_modifier_desc; 18]>() as u64)
                / (core::mem::size_of::<intel_modifier_desc>() as u64))
            .wrapping_add(__must_be_array__190!() as u64)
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

/// Invalid Modifier
///
/// This modifier can be used as a sentinel to terminate the format modifiers
/// list, or to initialize a variable with an invalid modifier. It might also be
/// used to report an error back to userspace for certain APIs.
macro_rules! DRM_FORMAT_MOD_INVALID {
    () => {
        fourcc_mod_code__3!((1u64 << 56i32).wrapping_sub(1))
    };
}

/// Linear Layout
///
/// Just plain linear layout. Note that this is different from no specifying any
/// modifier (e.g. not setting DRM_MODE_FB_MODIFIERS in the DRM_ADDFB2 ioctl),
/// which tells the driver to also take driver-internal information into account
/// and so might actually result in a tiled framebuffer.
macro_rules! DRM_FORMAT_MOD_LINEAR {
    () => {
        fourcc_mod_code__2!(0i32)
    };
}

const DRM_FORMAT_MOD_VENDOR_INTEL: i32 = 0x01i32;

const DRM_FORMAT_MOD_VENDOR_NONE: i32 = 0i32;

const DRM_MODE_ROTATE_0: i32 = 1i32 << 0i32;

const DRM_MODE_ROTATE_270: i32 = 1i32 << 3i32;

const DRM_MODE_ROTATE_90: i32 = 1i32 << 1i32;

const EINVAL: i32 = 22i32;

const ENOENT: i32 = 2i32;

const ENOMEM: i32 = 12i32;

const ERANGE: i32 = 34i32;

macro_rules! HAS_128B_Y_TILING {
    ($__display:expr) => {
        !((unsafe {
            (*$__display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                .__get_i915g() as i32
        }) != 0)
            && !((unsafe {
                (*$__display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                    .__get_i915gm() as i32
            }) != 0)
    };
}

macro_rules! HAS_DPT {
    ($__display:expr) => {
        (DISPLAY_VER!($__display) as i32) >= 13
    };
}

/// Intel Color Control Surfaces (CCS) for graphics ver. 20 unified compression
/// on discrete graphics
///
/// The main surface is Tile 4 and at plane index 0. For semi-planar formats
/// like NV12, the Y and UV planes are Tile 4 and are located at plane indices
/// 0 and 1, respectively. The CCS for all planes are stored outside of the
/// GEM object in a reserved memory area dedicated for the storage of the
/// CCS data for all compressible GEM objects. The GEM object must be stored in
/// contiguous memory with a size aligned to 64KB
macro_rules! I915_FORMAT_MOD_4_TILED_BMG_CCS {
    () => {
        fourcc_mod_code!(17i32)
    };
}

/// Intel Color Control Surfaces (CCS) for graphics ver. 20 unified compression
/// on integrated graphics
///
/// The main surface is Tile 4 and at plane index 0. For semi-planar formats
/// like NV12, the Y and UV planes are Tile 4 and are located at plane indices
/// 0 and 1, respectively. The CCS for all planes are stored outside of the
/// GEM object in a reserved memory area dedicated for the storage of the
/// CCS data for all compressible GEM objects.
macro_rules! I915_FORMAT_MOD_4_TILED_LNL_CCS {
    () => {
        fourcc_mod_code!(16i32)
    };
}

/// Intel Y-tiling layout
///
/// This is a tiled layout using 4Kb tiles (except on gen2 where the tiles 2Kb)
/// in row-major layout. Within the tile bytes are laid out in OWORD (16 bytes)
/// chunks column-major, with a platform-dependent height. On top of that the
/// memory can apply platform-depending swizzling of some higher address bits
/// into bit6.
///
/// Note that this layout is only accurate on intel gen 8+ or valleyview chipsets.
/// On earlier platforms the is highly platforms specific and not useful for
/// cross-driver sharing. It exists since on a given platform it does uniquely
/// identify the layout in a simple way for i915-specific userspace, which
/// facilitated conversion of userspace to modifiers. Additionally the exact
/// format on some really old platforms is not known.
macro_rules! I915_FORMAT_MOD_Y_TILED {
    () => {
        fourcc_mod_code!(2i32)
    };
}

/// Intel Yf-tiling layout
///
/// This is a tiled layout using 4Kb tiles in row-major layout.
/// Within the tile pixels are laid out in 16 256 byte units / sub-tiles which
/// are arranged in four groups (two wide, two high) with column-major layout.
/// Each group therefore consists out of four 256 byte units, which are also laid
/// out as 2x2 column-major.
/// 256 byte units are made out of four 64 byte blocks of pixels, producing
/// either a square block or a 2:1 unit.
/// 64 byte blocks of pixels contain four pixel rows of 16 bytes, where the width
/// in pixel depends on the pixel depth.
macro_rules! I915_FORMAT_MOD_Yf_TILED {
    () => {
        fourcc_mod_code!(3i32)
    };
}

const I915_TILING_NONE: i32 = 0i32;

const I915_TILING_X: i32 = 1i32;

const I915_TILING_Y: i32 = 2i32;

macro_rules! INTEL_PLANE_CAP_CCS_MASK {
    () => {
        BIT!(0i32) | BIT!(1i32) | BIT!(2i32)
    };
}

macro_rules! INTEL_PLANE_CAP_CCS_MC {
    () => {
        BIT!(2i32)
    };
}

macro_rules! INTEL_PLANE_CAP_CCS_RC_CC {
    () => {
        BIT!(1i32)
    };
}

macro_rules! INTEL_PLANE_CAP_NEED64K_PHYS {
    () => {
        BIT!(7i32)
    };
}

macro_rules! INTEL_PLANE_CAP_TILING_4 {
    () => {
        BIT!(6i32)
    };
}

macro_rules! INTEL_PLANE_CAP_TILING_MASK {
    () => {
        BIT!(3i32) | BIT!(4i32) | BIT!(5i32) | BIT!(6i32)
    };
}

macro_rules! IS_ALIGNED {
    ($x:expr, $a:expr) => {
        ($x) & (($a) as u32).wrapping_sub(1) == 0
    };
}

macro_rules! IS_DISPLAY_VER__2 {
    ($__display:expr, $from:expr, $until:expr) => {
        (DISPLAY_VER!($__display) as i32) >= (($from) as i32)
            && (DISPLAY_VER!($__display) as i32) <= (($until) as i32)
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

/// Maximum size for which we actually use a slab cache
macro_rules! KMALLOC_MAX_CACHE_SIZE {
    () => {
        1u64 << 12i32.wrapping_add(1i32)
    };
}

const KMALLOC_MIN_SIZE: i32 = 1i32 << 3i32;

const KMALLOC_SHIFT_LOW: i32 = 3i32;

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

const SIZE_MAX: u64 = !(0i32 as u64);

const SZ_2M: i32 = 0x00200000i32;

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

macro_rules! __ALIGN_KERNEL {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL_MASK!($x, (($a) as u32).wrapping_sub(1))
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

macro_rules! __cmp_once__8 {
    ($type:ty, $x:expr, $y:expr) => {
        {
            let mut __v: $type;
            let __UNIQUE_ID_x__1: $type = $x;
            let __UNIQUE_ID_y__1: $type = ($y) as $type;
            __v = if __UNIQUE_ID_x__1 > __UNIQUE_ID_y__1 {
                __UNIQUE_ID_x__1
            } else {
                __UNIQUE_ID_y__1
            };
            __v
        }
    };
}

/// Compile time versions of __arch_hweightN()
macro_rules! __const_hweight8__3 {
    ($w:expr) => {
        (!(!((($w) as u64) & 1u64 << 0i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 1i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 2i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 3i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 4i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 5i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 6i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 7i32 != 0)) as i32) as u32
    };
}

/// Conversion functions/macros from various pointer types to struct
/// intel_display pointer.
macro_rules! __drm_device_to_intel_display {
    ($p:expr) => {
        {
            let __v: *mut intel_display = if !::slate_support::opaque_is_null($p) {
                unsafe { __drm_to_display($p) }
            } else {
                core::ptr::null_mut::<intel_display>()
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

macro_rules! __must_be_array__8 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_fb_c_1541>() as i32
    };
}

macro_rules! __must_be_array__10 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_fb_c_365>() as i32
    };
}

macro_rules! __must_be_array__14 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_fb_c_1516>() as i32
    };
}

macro_rules! __must_be_array__126 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_fb_c_1914>() as i32
    };
}

macro_rules! __must_be_array__186 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_fb_c_1903>() as i32
    };
}

macro_rules! __must_be_array__190 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_fb_c_594>() as i32
    };
}

macro_rules! __must_be_array__210 {
    () => {
        core::mem::size_of::<__SlateRecord_intel_fb_c_604>() as i32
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

macro_rules! __or {
    () => {
        ___or!()
    };
}

macro_rules! __overflows_type {
    ($x:expr) => {
        {
            let mut __v: bool;
            let mut v: u32 = 0u32;
            __v = __must_check_overflow(
                {
                    let __t: i128 = (($x) as i128) + (v as i128);
                    unsafe {
                        *core::ptr::addr_of_mut!(v) = __t as u32;
                    }
                    ((__t as u32) as i128) != __t
                },
            );
            __v
        }
    };
}

macro_rules! __overflows_type__2 {
    ($x:expr) => {
        {
            let mut __v: bool;
            let mut v: u16 = 0u16;
            __v = __must_check_overflow(
                {
                    let __t: i128 = (($x) as i128) + (v as i128);
                    unsafe {
                        *core::ptr::addr_of_mut!(v) = __t as u16;
                    }
                    ((__t as u16) as i128) != __t
                },
            );
            __v
        }
    };
}

macro_rules! __printk_index_emit {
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
macro_rules! __sign_use__2 {
    ($ux:expr) => {
        if is_signed_type!() {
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

macro_rules! __types_ok__2 {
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

macro_rules! alloc_tag_restore {
    () => {};
}

macro_rules! arch_atomic_fetch_sub {
    ($i:expr, $v:expr) => {
        arch_atomic_fetch_add($i.wrapping_neg(), $v)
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
macro_rules! check_add_overflow__2 {
    ($a:expr, $b:expr, $d:expr) => {
        __must_check_overflow(
            {
                let __t: i128 = (($a) as i128) + (($b) as i128);
                unsafe {
                    *$d = __t as u32;
                }
                ((__t as u32) as i128) != __t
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

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of__13 {
    ($ptr:expr) => {
        {
            let mut __v: *mut frontbuffer_fence_cb;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__67!() as isize)) as *mut ())
                    as *mut frontbuffer_fence_cb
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
                    .wrapping_offset(-(offsetof__4!($type) as isize)) as *mut ())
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
                    .wrapping_offset(-(offsetof!($type) as isize)) as *mut ())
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
macro_rules! container_of__2 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__3!($type) as isize)) as *mut ())
                    as *mut $type
            };
            __v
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

macro_rules! dev_printk_index_wrap {
    ($dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_err(($dev) as *const device, ($fmt) as *const u8, $($__VA_ARGS__,)*)
        };
    };
}

macro_rules! drm_dbg {
    ($drm:expr, $fmt:expr) => {
        drm_dbg_driver__2!($drm, $fmt);
    };
}

macro_rules! drm_dbg_driver__2 {
    ($drm:expr, $fmt:expr) => {
        drm_dev_dbg__2!(
            __drm_to_dev(($drm) as *const drm_device),
            DRM_UT_DRIVER as i32,
            $fmt
        );
    };
}

macro_rules! drm_dbg_kms {
    ($drm:expr, $fmt:expr) => {
        drm_dev_dbg__2!(
            __drm_to_dev(($drm) as *const drm_device),
            DRM_UT_KMS as i32,
            $fmt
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

macro_rules! drm_dbg_kms__10 {
    ($drm:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr, $__VA_ARGS____6:expr, $__VA_ARGS____7:expr) => {
        drm_dev_dbg!(
            __drm_to_dev(($drm) as *const drm_device),
            DRM_UT_KMS as i32,
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3,
            $__VA_ARGS____4,
            $__VA_ARGS____5,
            $__VA_ARGS____6,
            $__VA_ARGS____7
        );
    };
}

macro_rules! drm_dbg_kms__3 {
    ($drm:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        drm_dev_dbg!(
            __drm_to_dev(($drm) as *const drm_device),
            DRM_UT_KMS as i32,
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1
        );
    };
}

macro_rules! drm_dbg_kms__6 {
    ($drm:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr) => {
        drm_dev_dbg!(
            __drm_to_dev(($drm) as *const drm_device),
            DRM_UT_KMS as i32,
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3,
            $__VA_ARGS____4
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

macro_rules! drm_dev_dbg__2 {
    ($dev:expr, $cat:expr, $fmt:expr) => {
        unsafe {
            __drm_dev_dbg(
                core::ptr::null_mut::<_ddebug>(),
                ($dev) as *const device,
                ($cat) as u32,
                ($fmt) as *const u8,
            )
        };
    };
}

macro_rules! fourcc_mod_code__2 {
    ($val:expr) => {
        (DRM_FORMAT_MOD_VENDOR_NONE as u64) << 56i32
            | (($val) as u64) & 0x00ffffffffffffff
    };
}

macro_rules! fourcc_mod_code__3 {
    ($val:expr) => {
        (DRM_FORMAT_MOD_VENDOR_NONE as u64) << 56i32 | ($val) & 0x00ffffffffffffff
    };
}

macro_rules! fourcc_mod_code {
    ($val:expr) => {
        (DRM_FORMAT_MOD_VENDOR_INTEL as u64) << 56i32
            | (($val) as u64) & 0x00ffffffffffffff
    };
}

/// Generic interface.
macro_rules! hweight8__2 {
    ($w:expr) => {
        {
            let __v: u32 = if unsafe { __slate_intrinsic_a39e427d3b6c2df4($w) } {
                __const_hweight8__3!($w)
            } else {
                __arch_hweight8(($w) as u32)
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
macro_rules! ilog2__3 {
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

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type {
    () => {
        (1i32.wrapping_neg() as u32) < (1i32 as u32)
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

macro_rules! likely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

/// max_t - return maximum of two values, using the specified type
/// @type: data type to use
/// @x: first value
/// @y: second value
macro_rules! max_t__4 {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once__8!($type, $x, $y)
    };
}

macro_rules! offsetof__6 {
    () => {
        core::mem::offset_of!(intel_plane, base.head) as u64
    };
}

macro_rules! offsetof__3 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, dp) as u64
    };
}

macro_rules! offsetof__4 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, hdmi) as u64
    };
}

macro_rules! offsetof__67 {
    () => {
        core::mem::offset_of!(frontbuffer_fence_cb, base) as u64
    };
}

macro_rules! offsetof {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, base) as u64
    };
}

/// overflows_type - helper for checking the overflows between value, variables,
/// 		    or data type
///
/// @n: source constant value or variable to be checked
/// @T: destination variable or data type proposed to store @x
///
/// Compares the @x expression for whether or not it can safely fit in
/// the storage of the type in @T. @x and @T can have different types.
/// If @x is a constant expression, this will also resolve to a constant
/// expression.
///
/// Returns: true if overflow can occur, false otherwise.
macro_rules! overflows_type__3 {
    ($n:expr) => {
        __overflows_type!($n)
    };
}

/// overflows_type - helper for checking the overflows between value, variables,
/// 		    or data type
///
/// @n: source constant value or variable to be checked
/// @T: destination variable or data type proposed to store @x
///
/// Compares the @x expression for whether or not it can safely fit in
/// the storage of the type in @T. @x and @T can have different types.
/// If @x is a constant expression, this will also resolve to a constant
/// expression.
///
/// Returns: true if overflow can occur, false otherwise.
macro_rules! overflows_type {
    ($n:expr) => {
        __overflows_type__2!($n)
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

/// rounddown - round down to next specified multiple
/// @x: the value to round
/// @y: multiple to round down to
///
/// Rounds @x down to next multiple of @y. If @y will always be a power
/// of 2, consider using the faster round_down().
macro_rules! rounddown__2 {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u32;
            let __x: u32 = $x;
            __v = __x.wrapping_sub(__x % $y);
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

/// swap - swap values of @a and @b
/// @a: first value
/// @b: second value
macro_rules! swap {
    ($a:expr, $b:expr) => {
        let __tmp: u32 = $a;
        $a = $b;
        $b = __tmp;
    };
}

/// Convert various pointer types to struct intel_display pointer.
macro_rules! to_intel_display__7 {
    ($p:expr) => {
        unsafe {
            __drm_device_to_intel_display!(
                (*(*(($p) as *mut intel_plane_state)).uapi.plane).dev
            )
        }
    };
}

/// Convert various pointer types to struct intel_display pointer.
macro_rules! to_intel_display__4 {
    ($p:expr) => {
        {
            let __v: *mut intel_display = if !::slate_support::opaque_is_null($p) {
                unsafe { __drm_to_display($p) }
            } else {
                core::ptr::null_mut::<intel_display>()
            };
            __v
        }
    };
}

/// Convert various pointer types to struct intel_display pointer.
macro_rules! to_intel_display__9 {
    ($p:expr) => {
        unsafe { __drm_device_to_intel_display!((*(*$p).uapi.plane).dev) }
    };
}

macro_rules! to_intel_framebuffer {
    ($fb:expr) => {
        container_of__4!($fb, intel_framebuffer)
    };
}

macro_rules! to_intel_plane {
    ($x:expr) => {
        {
            let mut __v: *mut intel_plane;
            __v = unsafe {
                (((($x) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof!(intel_plane) as isize)) as *mut ())
                    as *mut intel_plane
            };
            __v
        }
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

unsafe extern "C" {
    static mut __SCK__WARN_trap: static_call_key;
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static cpuinfo_op: seq_operations;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static mut kstat: kernel_stat;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __WARN_trap(arg0: *mut bug_entry, ...);
    fn __SCT__WARN_trap(arg0: *mut bug_entry, ...);
    fn __bad_size_call_parameter();
    fn __xadd_wrong_size();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn irq_to_desc(arg0: u32) -> *mut irq_desc;
    fn __compiletime_assert_57();
    fn refcount_warn_saturate(arg0: *mut refcount_struct, arg1: u32);
    fn dma_fence_release(arg0: *mut kref);
    fn dma_fence_add_callback(
        arg0: *mut dma_fence,
        arg1: *mut dma_fence_cb,
        arg2: Option<unsafe extern "C" fn(*mut dma_fence, *mut dma_fence_cb)>,
    ) -> i32;
    fn kfree(arg0: *const ());
    fn __compiletime_assert_232();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn dma_resv_get_singleton(
        arg0: *mut dma_resv,
        arg1: u32,
        arg2: *mut *mut dma_fence,
    ) -> i32;
    fn dma_resv_test_signaled(arg0: *mut dma_resv, arg1: u32) -> bool;
    fn cache_get_priv_group(arg0: *mut cacheinfo) -> *const attribute_group;
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_401();
    fn __compiletime_assert_444();
    fn _dev_err(arg0: *const device, arg1: *const u8, ...);
    fn dev_driver_string(arg0: *const device) -> *const u8;
    fn drm_gem_object_free(arg0: *mut kref);
    fn drm_gem_handle_create(
        arg0: *mut drm_file,
        arg1: *mut drm_gem_object,
        arg2: *mut u32,
    ) -> i32;
    fn drm_helper_mode_fill_fb_struct(
        arg0: *mut drm_device,
        arg1: *mut drm_framebuffer,
        arg2: *const drm_format_info,
        arg3: *const drm_mode_fb_cmd2,
    );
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
    fn intel_bo_is_tiled(arg0: *mut drm_gem_object) -> bool;
    fn intel_bo_is_userptr(arg0: *mut drm_gem_object) -> bool;
    fn intel_bo_framebuffer_fini(arg0: *mut drm_gem_object);
    fn intel_bo_framebuffer_init(
        arg0: *mut drm_gem_object,
        arg1: *mut drm_mode_fb_cmd2,
    ) -> i32;
    fn intel_bo_framebuffer_lookup(
        arg0: *mut intel_display,
        arg1: *mut drm_file,
        arg2: *const drm_mode_fb_cmd2,
    ) -> *mut drm_gem_object;
    fn intel_plane_fb_max_stride(
        arg0: *mut intel_display,
        arg1: *const drm_format_info,
        arg2: u64,
    ) -> u32;
    fn intel_port_to_power_domain(arg0: *mut intel_digital_port) -> u32;
    fn drm_rect_rotate(arg0: *mut drm_rect, arg1: i32, arg2: i32, arg3: u32);
    fn drm_plane_has_format(arg0: *mut drm_plane, arg1: u32, arg2: u64) -> bool;
    fn drm_any_plane_has_format(arg0: *mut drm_device, arg1: u32, arg2: u64) -> bool;
    fn drm_atomic_commit(arg0: *mut drm_atomic_commit) -> i32;
    fn drm_format_info(arg0: u32) -> *const drm_format_info;
    fn drm_format_info_block_width(arg0: *const drm_format_info, arg1: i32) -> u32;
    fn drm_framebuffer_init(
        arg0: *mut drm_device,
        arg1: *mut drm_framebuffer,
        arg2: *const drm_framebuffer_funcs,
    ) -> i32;
    fn drm_framebuffer_cleanup(arg0: *mut drm_framebuffer);
    fn __drm_to_display(arg0: *mut drm_device) -> *mut intel_display;
    fn __intel_frontbuffer_invalidate(
        arg0: *mut intel_frontbuffer,
        arg1: u32,
        arg2: u32,
    );
    fn __intel_frontbuffer_flush(arg0: *mut intel_frontbuffer, arg1: u32, arg2: u32);
    fn intel_frontbuffer_queue_flush(arg0: *mut intel_frontbuffer);
    fn intel_parent_dpt_create(
        arg0: *mut intel_display,
        arg1: *mut drm_gem_object,
        arg2: u64,
    ) -> *mut intel_dpt;
    fn intel_parent_dpt_destroy(arg0: *mut intel_display, arg1: *mut intel_dpt);
    fn intel_parent_frontbuffer_get(
        arg0: *mut intel_display,
        arg1: *mut drm_gem_object,
    ) -> *mut intel_frontbuffer;
    fn intel_parent_frontbuffer_put(
        arg0: *mut intel_display,
        arg1: *mut intel_frontbuffer,
    );
    fn intel_parent_panic_alloc(arg0: *mut intel_display) -> *mut intel_panic;
    fn intel_parent_has_auxccs(arg0: *mut intel_display) -> bool;
    fn intel_plane_needs_physical(arg0: *mut intel_plane) -> bool;
    fn intel_plane_needs_fence(arg0: *mut intel_display) -> bool;
    fn __compiletime_assert_730();
    fn __compiletime_assert_745();
    fn __compiletime_assert_751();
    fn __compiletime_assert_754();
    fn __compiletime_assert_757();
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
struct __SlateRecord_types_h_200 {
    refcnt: __SlateRecord_types_h_188,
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
#[inline(always)]
fn ERR_PTR(error: i64) -> *mut () {
    error as *mut ()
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
fn PTR_ERR(ptr: *const ()) -> i64 {
    ptr as i64
}

#[inline(always)]
fn IS_ERR(ptr: *const ()) -> bool {
    IS_ERR_VALUE!(ptr as u64) != 0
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
fn ERR_CAST(ptr: *const ()) -> *mut () {
    // cast away the const
    ptr as *mut ()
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_jump_label_h_95 {
    r#type: u64,
    entries: *mut jump_entry,
    next: *mut static_key_mod,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct lockdep_map {}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_mod {}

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
struct va_format {
    fmt: *const u8,
    va: *mut core::ffi::VaList<'static>,
}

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
#[repr(C)]
#[derive(Clone, Copy)]
struct bug_entry {
    bug_addr_disp: i32,
    format_disp: i32,
    file_disp: i32,
    line: u16,
    flags: u16,
}

fn list_is_head(list: *const list_head, head: *const list_head) -> i32 {
    (list == head) as i32
}

// list_entry - get the struct for this entry
// @ptr:	the &struct list_head pointer.
// @type:	the type of the struct this is embedded in.
// @member:	the name of the list_head within the struct.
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
#[repr(C)]
#[derive(Clone, Copy)]
struct static_key {
    enabled: __SlateRecord_types_h_188,
    __slate_anon_1: __SlateRecord_jump_label_h_95,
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
struct static_key_true {
    key: static_key,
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
    __slate_bits_0: __slate_bits::__SlateBits104U0,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits105U0,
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

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

// No need to mask any bits for !PAE
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pgtable_types_h_368 {
    pud: u64,
}

#[inline(always)]
fn arch_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    // Note for KASAN: we deliberately don't use READ_ONCE_NOCHECK() here,
    // it's non-inlined function that increases binary size and stack usage.
    unsafe { __READ_ONCE!((*v).counter) }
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
fn raw_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    arch_atomic_read(v)
}

#[inline(always)]
fn raw_atomic_fetch_sub_release(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_fetch_sub!(i, v)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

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
                    "40: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 40b - ., 3; .popsection\n# {0}",
                    const 40i32,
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
                    "41: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 41b - ., 4; .popsection\n# {0}",
                    const 41i32,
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
#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

#[inline(always)]
fn atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_read(v)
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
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

fn __arch_hweight8(w: u32) -> u32 {
    __arch_hweight32(w & 0xff)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

// The following macros are non-atomic versions of their non-underscored
// counterparts.
// Check that the bitops prototypes are sane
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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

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

// roundup_pow_of_two - round the given value up to nearest power of two
// @n: parameter
//
// round the given value up to the nearest power of two
// - the result is undefined when n == 0
// - this can be used to initialise global variables from constant data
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
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct cacheline_padding {
    x: [u8; 0],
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
struct mutex_waiter {}

fn mul_u32_u32(a: u32, b: u32) -> u64 {
    (a as u64).wrapping_mul(b as u64)
}

// DIV_U64_ROUND_UP - unsigned 64bit divide with 32bit divisor rounded up
// @ll: unsigned 64bit dividend
// @d: unsigned 32bit divisor
//
// Divide unsigned 64bit dividend by unsigned 32bit divisor
// and round up.
//
// Return: dividend / divisor rounded up
#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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
    __slate_bits_0: __slate_bits::__SlateBits124U0,
    pkru: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct llist_head {
    first: *mut llist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {}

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
struct sem_undo_list {}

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
struct rwlock {
    raw_lock: qrwlock,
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
struct refcount_struct {
    refs: __SlateRecord_types_h_188,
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

fn __refcount_dec_and_test(r: *mut refcount_struct, oldp: Option<&mut i32>) -> bool {
    let mut oldp = oldp;
    __refcount_sub_and_test(1i32, r, oldp.as_deref_mut())
}

fn refcount_dec_and_test(r: *mut refcount_struct) -> bool {
    __refcount_dec_and_test(r, None)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kref {
    refcount: refcount_struct,
}

fn kref_put(kref: *mut kref, release: Option<unsafe extern "C" fn(*mut kref)>) -> i32 {
    if refcount_dec_and_test(unsafe { core::ptr::addr_of_mut!((*kref).refcount) }) {
        unsafe { release.unwrap()(kref) };
        return 1;
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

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
struct futex_mm_data {
    phash: futex_mm_phash,
    unlock: futex_unlock_cs_ranges,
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
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rlimit {
    rlim_cur: u64,
    rlim_max: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_cputime {
    stime: u64,
    utime: u64,
    sum_exec_runtime: u64,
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
struct __SlateRecord_signal_h_23 {
    sig: [u64; 1],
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_cputimer_base {
    nextevt: u64,
    tqhead: timerqueue_head,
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
struct posix_cputimers {
    bases: [posix_cputimer_base; 3],
    timers_active: u32,
    expiry_active: u32,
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
struct posix_cputimers_work {
    work: callback_head,
    mutex: mutex,
    scheduled: u32,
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
struct irq_work {
    node: __call_single_node,
    func: Option<unsafe extern "C" fn(*mut irq_work)>,
    irqwait: rcuwait,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq {}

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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
struct __SlateRecord_uidgid_types_h_7 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq_flags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uidgid_types_h_11 {
    val: u32,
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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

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
struct files_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_restriction {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex_waiter {}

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
struct gendisk {}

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
struct vm_struct {}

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
    __slate_bits_0: __slate_bits::__SlateBits296U0,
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
    __slate_bits_0: __slate_bits::__SlateBits73U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits73U1,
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
    __slate_bits_2: __slate_bits::__SlateBits73U2,
    mce_kill_me: callback_head,
    mce_count: i32,
    kretprobe_instances: llist_head,
    rethooks: llist_head,
    l1d_flush_kill: callback_head,
    unwind_info: unwind_task_info,
    thread: thread_struct,
}

// Per process flags
// I'm a virtual CPU
// I am an IDLE thread
// Allocating memory to free memory. See memalloc_noreclaim_save()
// Kernel thread cloned from userspace thread
// This thread should not be frozen
// I am kswapd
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
// rcu_pointer_handoff() - Hand off a pointer from RCU to other mechanism
// @p: The pointer to hand off
//
// This is simply an identity function, but it documents where a pointer
// is handed off from RCU to some other synchronization mechanism, for
// example, reference counting or locking.  In C11, it would map to
// kill_dependency().  It could be used as follows::
//
// 	rcu_read_lock();
// 	p = rcu_dereference(gp);
// 	long_lived = is_long_lived(p);
// 	if (long_lived) {
// 		if (!atomic_inc_not_zero(p->refcnt))
// 			long_lived = false;
// 		else
// 			p = rcu_pointer_handoff(p);
// 	}
// 	rcu_read_unlock();
#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_dma_fence_h_71 {
    extern_lock: *mut spinlock,
    inline_lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_dma_fence_h_92 {
    cb_list: list_head,
    timestamp: i64,
    rcu: callback_head,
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
struct alloc_tag {
    ct: codetag,
    counters: *mut alloc_tag_counters,
}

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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dma_fence {
    __slate_anon_0: __SlateRecord_dma_fence_h_71,
    ops: *const dma_fence_ops,
    __slate_anon_2: __SlateRecord_dma_fence_h_92,
    context: u64,
    seqno: u64,
    flags: u64,
    refcount: kref,
    error: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwsem_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct dma_fence_cb {
    node: list_head,
    func: Option<unsafe extern "C" fn(*mut dma_fence, *mut dma_fence_cb)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe {}

#[repr(C)]
#[derive(Clone, Copy)]
struct dma_fence_ops {
    get_driver_name: Option<unsafe extern "C" fn(*mut dma_fence) -> *const u8>,
    get_timeline_name: Option<unsafe extern "C" fn(*mut dma_fence) -> *const u8>,
    enable_signaling: Option<unsafe extern "C" fn(*mut dma_fence) -> bool>,
    signaled: Option<unsafe extern "C" fn(*mut dma_fence) -> bool>,
    wait: Option<unsafe extern "C" fn(*mut dma_fence, bool, i64) -> i64>,
    release: Option<unsafe extern "C" fn(*mut dma_fence)>,
    set_deadline: Option<unsafe extern "C" fn(*mut dma_fence, i64)>,
}

fn dma_fence_put(fence: *mut dma_fence) {
    if !::slate_support::opaque_is_null(fence) {
        unsafe {
            kref_put(
                core::ptr::addr_of_mut!((*fence).refcount),
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut kref)>>(
                    dma_fence_release as *const (),
                ),
            )
        };
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex_base {
    wait_lock: raw_spinlock,
    waiters: rb_root_cached,
    owner: *mut task_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex {
    rtmutex: rt_mutex_base,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ww_mutex {
    base: mutex,
    ctx: *mut ww_acquire_ctx,
}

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
struct hlist_nulls_node {
    next: *mut hlist_nulls_node,
    pprev: *mut *mut hlist_nulls_node,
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
struct uprobe_xol_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swait_queue_head {
    lock: raw_spinlock,
    task_list: list_head,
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
struct completion {
    done: u32,
    wait: swait_queue_head,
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
struct rcu_work {
    work: work_struct,
    rcu: callback_head,
    wq: *mut workqueue_struct,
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
struct xol_area {}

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
struct ldt_struct {}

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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct notifier_block {
    notifier_call: Option<unsafe extern "C" fn(*mut notifier_block, u64, *mut ()) -> i32>,
    next: *mut notifier_block,
    priority: i32,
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
struct blocking_notifier_head {
    rwsem: rw_semaphore,
    head: *mut notifier_block,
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
struct arch_uprobe_task {
    saved_scratch_register: u64,
    saved_trap_nr: u32,
    saved_tf: u32,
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
struct __SlateRecord_mm_types_h_39 {
    f: u64,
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
    __slate_bits_0: __slate_bits::__SlateBits430U0,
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
struct kmem_cache {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct dma_resv_list {}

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
struct percpu_ref_data {
    count: __SlateRecord_types_h_195,
    release: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    confirm_switch: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    __slate_bits_0: __slate_bits::__SlateBits463U0,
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
            unsafe { __compiletime_assert_232() };
            unsafe { core::hint::unreachable_unchecked() };
        }
    } else {
        unsafe {
            core::arch::asm!(
                "233: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 233b - ., 3; .popsection\n# {0}",
                const 233i32,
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
// kmalloc_obj - Allocate a single instance of the given type
// @VAR_OR_TYPE: Variable or type to allocate.
// @...: optional GFP flags for the allocation (GFP_KERNEL when not specified).
//
// Returns: newly allocated pointer to a @VAR_OR_TYPE on success, or NULL
// on failure.
// All kzalloc aliases for kmalloc_(obj|objs|flex).
fn _kmalloc_array_noprof(
    n: u64,
    size: u64,
    flags: u32,
    token: __SlateRecord_slab_h_532,
) -> *mut () {
    let mut bytes: u64 = 0;
    if unlikely__2!(check_mul_overflow!(n, size, core::ptr::addr_of_mut!(bytes))) != 0 {
        return core::ptr::null_mut::<()>();
    }
    _kmalloc_noprof(bytes, flags, token)
}

fn _kzalloc_noprof(size: u64, flags: u32, token: __SlateRecord_slab_h_532) -> *mut () {
    _kmalloc_noprof(size, flags | __GFP_ZERO!(), token)
}

fn dma_resv_usage_rw(write: bool) -> u32 {
    // This looks confusing at first sight, but is indeed correct.
    //
    // The rational is that new write operations needs to wait for the
    // existing read and write operations to finish.
    // But a new read operation only needs to wait for the existing write
    // operations to finish.
    (if write { DMA_RESV_USAGE_READ as i32 } else { DMA_RESV_USAGE_WRITE as i32 }) as u32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dma_resv {
    lock: ww_mutex,
    fences: *mut dma_resv_list,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_clip_rect {
    x1: u16,
    y1: u16,
    x2: u16,
    y2: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_iosys_map_h_110 {
    vaddr_iomem: *mut (),
    vaddr: *mut (),
}

// Link Status options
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

fn drm_rotation_90_or_270(rotation: u32) -> bool {
    rotation & ((DRM_MODE_ROTATE_90 | DRM_MODE_ROTATE_270) as u32) != 0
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
struct fwnode_reference_args {
    fwnode: *mut fwnode_handle,
    nargs: u32,
    args: [u64; 16],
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
struct iosys_map {
    __slate_anon_0: __SlateRecord_iosys_map_h_110,
    is_iomem: bool,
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
struct resource {
    start: u64,
    end: u64,
    name: *const u8,
    flags: u64,
    desc: u64,
    parent: *mut resource,
    sibling: *mut resource,
    child: *mut resource,
}

// Resource type
// PCI/ISA I/O ports
// Resource extended types
// Userland may not map this resource
// No address assigned yet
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

#[repr(C)]
#[derive(Clone, Copy)]
struct mnt_idmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct exception_table_entry {
    insn: i32,
    fixup: i32,
    data: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_capability_h_24 {
    val: u64,
}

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
struct ctl_dir {
    header: ctl_table_header,
    root: rb_root,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct net {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_table_set {
    is_seen: Option<unsafe extern "C" fn(*mut ctl_table_set) -> i32>,
    dir: ctl_dir,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
struct assoc_array {
    root: *mut assoc_array_ptr,
    nr_leaves_on_tree: u64,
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
union key_payload {
    rcu_data0: *mut (),
    data: [*mut (); 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
    rcu: callback_head,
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
struct pidfs_attr {}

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
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_struct {}

fn hrtimer_get_expires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer).node.expires }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

fn hrtimer_get_softexpires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer)._softexpires }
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
    __slate_bits_0: __slate_bits::__SlateBits299U0,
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
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_401() };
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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct hlist_bl_node {
    next: *mut hlist_bl_node,
    pprev: *mut *mut hlist_bl_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uuid_h_15 {
    b: [u8; 16],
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
struct xattr_handler {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fserror_event {}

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
struct qc_state {
    s_incoredqs: u32,
    s_state: [qc_type_state; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct request_queue {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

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
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct poll_table_struct {}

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
struct fsnotify_mark_connector {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_parameter_spec {}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_kattr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct qstr {
    __slate_anon_0: __SlateRecord_dcache_h_50,
    name: *const u8,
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
struct posix_acl {}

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
        unsafe { __compiletime_assert_444() };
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
struct __SlateRecord_mnt_idmapping_h_15 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_cmd {}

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
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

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
struct kernfs_root {}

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
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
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
struct sock {}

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
struct idr {
    idr_rt: xarray,
    idr_base: u32,
    idr_next: u32,
}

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
    __slate_bits_0: __slate_bits::__SlateBits693U0,
    vm_ops: *const vm_operations_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wake_irq {}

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
    __slate_bits_0: __slate_bits::__SlateBits643U0,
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
struct folio_queue {}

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
struct kobj_uevent_env {
    argv: [*mut u8; 3],
    envp: [*mut u8; 64],
    envp_idx: i32,
    buf: [u8; 2048],
    buflen: i32,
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
struct scatterlist {
    page_link: u64,
    offset: u32,
    length: u32,
    dma_address: u64,
    dma_length: u32,
    dma_flags: u32,
}

// These macros should be used after a dma_map_sg call has been done
// to get bus addresses of each of the SG entries and their lengths.
// You should only work with the number of sg entries dma_map_sg
// returns, or alternatively stop on the first sg_dma_len(sg) which
// is 0.
#[repr(C)]
#[derive(Clone, Copy)]
struct sg_table {
    sgl: *mut scatterlist,
    nents: u32,
    orig_nents: u32,
}

// We overload the LSB of the page pointer to indicate whether it's
// a valid sg entry, or whether it points to the start of a new scatterlist.
// Those low bits are there for everyone! (thanks mason :-)
#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
struct pm_subsys_data {
    lock: spinlock,
    refcount: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_info {
    power_state: pm_message,
    __slate_bits_0: __slate_bits::__SlateBits719U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits719U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits719U2,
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
    __slate_bits_3: __slate_bits::__SlateBits719U3,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_dynamic_debug_h_55 {
    dd_key_true: static_key_true,
    dd_key_false: static_key_false,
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
struct module_param_attrs {}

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
struct compat_robust_list {
    next: u32,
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
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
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
struct kernel_param_ops {
    flags: u32,
    set: Option<unsafe extern "C" fn(*const u8, *const kernel_param) -> i32>,
    get: Option<unsafe extern "C" fn(*mut u8, *const kernel_param) -> i32>,
    free: Option<unsafe extern "C" fn(*mut ())>,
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
struct _ddebug {
    modname: *const u8,
    function: *const u8,
    filename: *const u8,
    format: *const u8,
    __slate_bits_0: __slate_bits::__SlateBits750U0,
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
union __SlateRecord_interrupt_h_125 {
    dev_id: *mut (),
    percpu_dev_id: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct proc_dir_entry {}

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
struct hotplug_slot {}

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
struct pcie_bwctrl_data {}

#[repr(C)]
#[derive(Clone, Copy)]
struct pcie_link_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct pci_sriov {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcec_ea {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mod_tree_node {
    r#mod: *mut module,
    node: latch_tree_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_pci_h_547 {
    sriov: *mut pci_sriov,
    physfn: *mut pci_dev,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gpio_desc {}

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
struct dma_buf_poll_cb_t {
    cb: dma_fence_cb,
    poll: *mut wait_queue_head,
    active: u32,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct device_attribute {
    attr: attribute,
    __slate_anon_1: __SlateRecord_device_h_108,
    __slate_anon_2: __SlateRecord_device_h_114,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_dma_parameters {
    max_segment_size: u32,
    min_align_mask: u32,
    segment_boundary_mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_file {}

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
    __slate_bits_0: __slate_bits::__SlateBits716U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_gem_h_406 {
    list: list_head,
    lock: mutex,
}

fn dev_name(dev: *const device) -> *const u8 {
    // Use the init name until the kobject becomes available
    if !::slate_support::opaque_is_null(unsafe { (*dev).init_name }) {
        return unsafe { (*dev).init_name };
    }
    kobject_name(unsafe { core::ptr::addr_of!((*dev).kobj) })
}

fn dev_get_drvdata(dev: &device) -> *mut () {
    (*dev).driver_data
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pci_device_id {
    vendor: u32,
    device: u32,
    subvendor: u32,
    subdevice: u32,
    class: u32,
    class_mask: u32,
    driver_data: u64,
    override_only: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct irqaction {
    handler: Option<unsafe extern "C" fn(i32, *mut ()) -> u32>,
    __slate_anon_1: __SlateRecord_interrupt_h_125,
    affinity: *const cpumask,
    next: *mut irqaction,
    thread_fn: Option<unsafe extern "C" fn(i32, *mut ()) -> u32>,
    thread: *mut task_struct,
    secondary: *mut irqaction,
    irq: u32,
    flags: u32,
    thread_flags: u64,
    thread_mask: u64,
    name: *const u8,
    dir: *mut proc_dir_entry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_affinity_notify {
    irq: u32,
    kref: kref,
    work: work_struct,
    notify: Option<unsafe extern "C" fn(*mut irq_affinity_notify, *const cpumask)>,
    release: Option<unsafe extern "C" fn(*mut kref)>,
}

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
#[repr(C)]
#[derive(Clone, Copy)]
struct pci_slot {
    bus: *mut pci_bus,
    list: list_head,
    hotplug: *mut hotplug_slot,
    number: u16,
    __slate_bits_0: __slate_bits::__SlateBits806U0,
    kobj: kobject,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pci_vpd {
    lock: mutex,
    len: u32,
    cap: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pci_dev {
    bus_list: list_head,
    bus: *mut pci_bus,
    subordinate: *mut pci_bus,
    sysdata: *mut (),
    procent: *mut proc_dir_entry,
    slot: *mut pci_slot,
    devfn: u32,
    vendor: u16,
    device: u16,
    subsystem_vendor: u16,
    subsystem_device: u16,
    class: u32,
    revision: u8,
    hdr_type: u8,
    rcec_ea: *mut rcec_ea,
    rcec: *mut pci_dev,
    devcap: u32,
    rebar_cap: u16,
    pcie_cap: u8,
    msi_cap: u8,
    msix_cap: u8,
    __slate_bits_0: __slate_bits::__SlateBits483U0,
    rom_base_reg: u8,
    pin: u8,
    pcie_flags_reg: u16,
    dma_alias_mask: *mut u64,
    driver: *mut pci_driver,
    dma_mask: u64,
    msi_addr_mask: u64,
    dma_parms: device_dma_parameters,
    current_state: i32,
    pm_cap: u8,
    __slate_bits_1: __slate_bits::__SlateBits483U1,
    d3hot_delay: u32,
    d3cold_delay: u32,
    l1ss: u16,
    link_state: *mut pcie_link_state,
    __slate_bits_2: __slate_bits::__SlateBits483U2,
    error_state: u32,
    dev: device,
    cfg_size: i32,
    irq: u32,
    resource: [resource; 11],
    driver_exclusive_resource: resource,
    __slate_bits_3: __slate_bits::__SlateBits483U3,
    dev_flags: u16,
    enable_cnt: __SlateRecord_types_h_188,
    pcie_cap_lock: spinlock,
    saved_config_space: [u32; 16],
    saved_cap_space: hlist_head,
    msix_base: *mut (),
    msi_lock: raw_spinlock,
    vpd: pci_vpd,
    link_bwctrl: *mut pcie_bwctrl_data,
    __slate_anon_116: __SlateRecord_pci_h_547,
    ats_cap: u16,
    ats_stu: u8,
    pri_cap: u16,
    pri_reqs_alloc: u32,
    __slate_bits_4: __slate_bits::__SlateBits483U4,
    pasid_cap: u16,
    pasid_features: u16,
    acs_cap: u16,
    acs_capabilities: u16,
    supported_speeds: u8,
    rom: u64,
    romlen: u64,
    priv_flags: u64,
    reset_methods: [u8; 8],
    wake: *mut gpio_desc,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pci_bus {
    node: list_head,
    parent: *mut pci_bus,
    children: list_head,
    devices: list_head,
    self_: *mut pci_dev,
    slots: list_head,
    resource: [*mut resource; 4],
    resources: list_head,
    busn_res: resource,
    ops: *mut pci_ops,
    sysdata: *mut (),
    procdir: *mut proc_dir_entry,
    number: u8,
    primary: u8,
    max_bus_speed: u8,
    cur_bus_speed: u8,
    name: [u8; 48],
    bridge_ctl: u16,
    bus_flags: u16,
    bridge: *mut device,
    dev: device,
    __slate_bits_0: __slate_bits::__SlateBits460U0,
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
struct __SlateRecord_drm_print_h_181 {
    series: u32,
    counter: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i915_vma {}

// Error values that may be returned by PCI functions
#[repr(C)]
#[derive(Clone, Copy)]
struct pci_ops {
    add_bus: Option<unsafe extern "C" fn(*mut pci_bus) -> i32>,
    remove_bus: Option<unsafe extern "C" fn(*mut pci_bus)>,
    map_bus: Option<unsafe extern "C" fn(*mut pci_bus, u32, i32) -> *mut ()>,
    read: Option<unsafe extern "C" fn(*mut pci_bus, u32, i32, i32, *mut u32) -> i32>,
    write: Option<unsafe extern "C" fn(*mut pci_bus, u32, i32, i32, u32) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pci_dynids {
    lock: spinlock,
    list: list_head,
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
struct pci_error_handlers {
    error_detected: Option<unsafe extern "C" fn(*mut pci_dev, u32) -> u32>,
    mmio_enabled: Option<unsafe extern "C" fn(*mut pci_dev) -> u32>,
    slot_reset: Option<unsafe extern "C" fn(*mut pci_dev) -> u32>,
    reset_prepare: Option<unsafe extern "C" fn(*mut pci_dev)>,
    reset_done: Option<unsafe extern "C" fn(*mut pci_dev)>,
    resume: Option<unsafe extern "C" fn(*mut pci_dev)>,
    cor_error_detected: Option<unsafe extern "C" fn(*mut pci_dev)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct time_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct pci_driver {
    name: *const u8,
    id_table: *const pci_device_id,
    probe: Option<unsafe extern "C" fn(*mut pci_dev, *const pci_device_id) -> i32>,
    remove: Option<unsafe extern "C" fn(*mut pci_dev)>,
    suspend: Option<unsafe extern "C" fn(*mut pci_dev, pm_message) -> i32>,
    resume: Option<unsafe extern "C" fn(*mut pci_dev) -> i32>,
    shutdown: Option<unsafe extern "C" fn(*mut pci_dev)>,
    sriov_configure: Option<unsafe extern "C" fn(*mut pci_dev, i32) -> i32>,
    sriov_set_msix_vec_count: Option<unsafe extern "C" fn(*mut pci_dev, i32) -> i32>,
    sriov_get_vf_total_msix: Option<unsafe extern "C" fn(*mut pci_dev) -> u32>,
    err_handler: *const pci_error_handlers,
    groups: *mut *const attribute_group,
    dev_groups: *mut *const attribute_group,
    driver: device_driver,
    dynids: pci_dynids,
    driver_managed_dma: bool,
}

// Allow INTx interrupts
// Allow MSI interrupts
// Allow MSI-X interrupts
// These helpers provide future and backwards compatibility
// for accessing popular PCI BAR info
fn pci_get_drvdata(pdev: &pci_dev) -> *mut () {
    dev_get_drvdata(&(*pdev).dev)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dma_buf_ops {
    attach: Option<unsafe extern "C" fn(*mut dma_buf, *mut dma_buf_attachment) -> i32>,
    detach: Option<unsafe extern "C" fn(*mut dma_buf, *mut dma_buf_attachment)>,
    pin: Option<unsafe extern "C" fn(*mut dma_buf_attachment) -> i32>,
    unpin: Option<unsafe extern "C" fn(*mut dma_buf_attachment)>,
    map_dma_buf: Option<unsafe extern "C" fn(*mut dma_buf_attachment, u32) -> *mut sg_table>,
    unmap_dma_buf: Option<unsafe extern "C" fn(*mut dma_buf_attachment, *mut sg_table, u32)>,
    release: Option<unsafe extern "C" fn(*mut dma_buf)>,
    begin_cpu_access: Option<unsafe extern "C" fn(*mut dma_buf, u32) -> i32>,
    end_cpu_access: Option<unsafe extern "C" fn(*mut dma_buf, u32) -> i32>,
    mmap: Option<unsafe extern "C" fn(*mut dma_buf, *mut vm_area_struct) -> i32>,
    vmap: Option<unsafe extern "C" fn(*mut dma_buf, *mut iosys_map) -> i32>,
    vunmap: Option<unsafe extern "C" fn(*mut dma_buf, *mut iosys_map)>,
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
struct dma_buf {
    size: u64,
    file: *mut file,
    attachments: list_head,
    ops: *const dma_buf_ops,
    vmapping_counter: u32,
    vmap_ptr: iosys_map,
    exp_name: *const u8,
    name: *const u8,
    name_lock: spinlock,
    owner: *mut module,
    list_node: list_head,
    r#priv: *mut (),
    resv: *mut dma_resv,
    poll: wait_queue_head,
    cb_in: dma_buf_poll_cb_t,
    cb_out: dma_buf_poll_cb_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dma_buf_attach_ops {
    allow_peer2peer: bool,
    invalidate_mappings: Option<unsafe extern "C" fn(*mut dma_buf_attachment)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dma_buf_attachment {
    dmabuf: *mut dma_buf,
    dev: *mut device,
    node: list_head,
    peer2peer: bool,
    importer_ops: *const dma_buf_attach_ops,
    importer_priv: *mut (),
    r#priv: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mm_node {
    color: u64,
    start: u64,
    size: u64,
    mm: *mut drm_mm,
    node_list: list_head,
    hole_stack: list_head,
    rb: rb_node,
    rb_hole_size: rb_node,
    rb_hole_addr: rb_node,
    __subtree_last: u64,
    hole_size: u64,
    subtree_max_hole: u64,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mm {
    color_adjust: Option<unsafe extern "C" fn(*const drm_mm_node, u64, *mut u64, *mut u64)>,
    hole_stack: list_head,
    head_node: drm_mm_node,
    interval_tree: rb_root_cached,
    holes_size: rb_root_cached,
    holes_addr: rb_root,
    scan_active: u64,
}

// drm_mm_nodes - list of nodes under the drm_mm range manager
// @mm: the struct drm_mm range manager
//
// As the drm_mm range manager hides its node_list deep with its
// structure, extracting it looks painful and repetitive. This is
// not expected to be used outside of the drm_mm_for_each_node()
// macros and similar internal functions.
//
// Returns:
// The node list, may be empty.
#[repr(C)]
#[derive(Clone, Copy)]
struct drm_vma_offset_node {
    vm_lock: rwlock,
    vm_node: drm_mm_node,
    vm_files: rb_root,
    driver_private: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_vma_offset_manager {
    vm_lock: rwlock,
    vm_addr_space_mm: drm_mm,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_gem_object_funcs {
    free: Option<unsafe extern "C" fn(*mut drm_gem_object)>,
    open: Option<unsafe extern "C" fn(*mut drm_gem_object, *mut drm_file) -> i32>,
    close: Option<unsafe extern "C" fn(*mut drm_gem_object, *mut drm_file)>,
    print_info: Option<unsafe extern "C" fn(*mut drm_printer, u32, *const drm_gem_object)>,
    export: Option<unsafe extern "C" fn(*mut drm_gem_object, i32) -> *mut dma_buf>,
    pin: Option<unsafe extern "C" fn(*mut drm_gem_object) -> i32>,
    unpin: Option<unsafe extern "C" fn(*mut drm_gem_object)>,
    get_sg_table: Option<unsafe extern "C" fn(*mut drm_gem_object) -> *mut sg_table>,
    vmap: Option<unsafe extern "C" fn(*mut drm_gem_object, *mut iosys_map) -> i32>,
    vunmap: Option<unsafe extern "C" fn(*mut drm_gem_object, *mut iosys_map)>,
    mmap: Option<unsafe extern "C" fn(*mut drm_gem_object, *mut vm_area_struct) -> i32>,
    evict: Option<unsafe extern "C" fn(*mut drm_gem_object) -> i32>,
    status: Option<unsafe extern "C" fn(*mut drm_gem_object) -> u32>,
    rss: Option<unsafe extern "C" fn(*mut drm_gem_object) -> u64>,
    vm_ops: *const vm_operations_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_gem_lru {
    count: i64,
    list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_gem_object {
    refcount: kref,
    handle_count: u32,
    dev: *mut drm_device,
    filp: *mut file,
    vma_node: drm_vma_offset_node,
    size: u64,
    name: i32,
    dma_buf: *mut dma_buf,
    import_attach: *mut dma_buf_attachment,
    resv: *mut dma_resv,
    _resv: dma_resv,
    gpuva: __SlateRecord_drm_gem_h_406,
    funcs: *const drm_gem_object_funcs,
    lru_node: list_head,
    lru: *mut drm_gem_lru,
}

fn __drm_gem_object_put(obj: *mut drm_gem_object) {
    unsafe {
        kref_put(
            core::ptr::addr_of_mut!((*obj).refcount),
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut kref)>>(
                drm_gem_object_free as *const (),
            ),
        )
    };
}

fn drm_gem_object_put(obj: *mut drm_gem_object) {
    if !::slate_support::opaque_is_null(obj) {
        __drm_gem_object_put(obj);
    }
}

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
struct __SlateRecord_hdmi_h_214 {
    x: u16,
    y: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_hdmi_h_217 {
    x: u16,
    y: u16,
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
struct drm_printer {
    printfn: Option<unsafe extern "C" fn(*mut drm_printer, *mut va_format)>,
    puts: Option<unsafe extern "C" fn(*mut drm_printer, *const u8)>,
    arg: *mut (),
    origin: *const (),
    prefix: *const u8,
    line: __SlateRecord_drm_print_h_181,
    category: u32,
}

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
union __SlateRecord_hdmi_h_406 {
    hdmi_type1: hdr_static_metadata,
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
struct __SlateRecord_hdmi_h_419 {
    r#type: u32,
    version: u8,
    length: u8,
    oui: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ns_tree_root {
    ns_rb: rb_root,
    ns_list_head: list_head,
}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_helper_funcs {}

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
struct drm_privacy_screen {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_edid {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_codec_daifmt {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_codec_params {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i915_reg_defs_h_12 {
    reg: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_any_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_avi_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
    itc: bool,
    pixel_repeat: u8,
    colorspace: u32,
    scan_mode: u32,
    colorimetry: u32,
    picture_aspect: u32,
    active_aspect: u32,
    extended_colorimetry: u32,
    quantization_range: u32,
    nups: u32,
    video_code: u8,
    ycc_quantization_range: u32,
    content_type: u32,
    top_bar: u16,
    bottom_bar: u16,
    left_bar: u16,
    right_bar: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_drm_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
    eotf: u32,
    metadata_type: u32,
    display_primaries: [__SlateRecord_hdmi_h_214; 3],
    white_point: __SlateRecord_hdmi_h_217,
    max_display_mastering_luminance: u16,
    min_display_mastering_luminance: u16,
    max_cll: u16,
    max_fall: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_spd_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
    vendor: [u8; 8],
    product: [u8; 16],
    sdi: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_audio_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
    channels: u8,
    coding_type: u32,
    sample_size: u32,
    sample_frequency: u32,
    coding_type_ext: u32,
    channel_allocation: u8,
    level_shift_value: u8,
    downmix_inhibit: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_vendor_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
    oui: u32,
    vic: u8,
    s3d_struct: i32,
    s3d_ext_data: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdr_static_metadata {
    eotf: u8,
    metadata_type: u8,
    max_cll: u16,
    max_fall: u16,
    min_cll: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdr_sink_metadata {
    metadata_type: u32,
    __slate_anon_1: __SlateRecord_hdmi_h_406,
}

#[repr(C)]
#[derive(Clone, Copy)]
union hdmi_vendor_any_infoframe {
    any: __SlateRecord_hdmi_h_419,
    hdmi: hdmi_vendor_infoframe,
}

#[repr(C)]
#[derive(Clone, Copy)]
union hdmi_infoframe {
    any: hdmi_any_infoframe,
    avi: hdmi_avi_infoframe,
    spd: hdmi_spd_infoframe,
    vendor: hdmi_vendor_any_infoframe,
    audio: hdmi_audio_infoframe,
    drm: hdmi_drm_infoframe,
}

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
struct __SlateRecord_drm_connector_h_1088 {
    avi: drm_connector_hdmi_infoframe,
    hdr_drm: drm_connector_hdmi_infoframe,
    spd: drm_connector_hdmi_infoframe,
    hdmi: drm_connector_hdmi_infoframe,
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
struct drm_scrambling {
    supported: bool,
    low_rates: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_writeback_job {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_scdc {
    supported: bool,
    read_request: bool,
    scrambling: drm_scrambling,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_hdmi_dsc_cap {
    v_1p2: bool,
    native_420: bool,
    all_bpp: bool,
    bpc_supported: u8,
    max_slices: u8,
    clk_per_slice: i32,
    max_lanes: u8,
    max_frl_rate_per_lane: u8,
    total_chunk_kbytes: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_hdmi_info {
    scdc: drm_scdc,
    y420_vdb_modes: [u64; 4],
    y420_cmdb_modes: [u64; 4],
    y420_dc_modes: u8,
    max_frl_rate_per_lane: u8,
    max_lanes: u8,
    dsc_cap: drm_hdmi_dsc_cap,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_monitor_range_info {
    min_vfreq: u16,
    max_vfreq: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_luminance_range_info {
    min_luminance: u32,
    max_luminance: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_amd_vsdb_info {
    version: u8,
    replay_mode: bool,
    panel_type: u8,
    luminance_range1: drm_luminance_range_info,
    luminance_range2: drm_luminance_range_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_display_info {
    width_mm: u32,
    height_mm: u32,
    bpc: u32,
    subpixel_order: u32,
    panel_orientation: i32,
    color_formats: u32,
    bus_formats: *const u32,
    num_bus_formats: u32,
    bus_flags: u32,
    max_tmds_clock: i32,
    dvi_dual: bool,
    is_hdmi: bool,
    has_audio: bool,
    has_hdmi_infoframe: bool,
    rgb_quant_range_selectable: bool,
    edid_hdmi_rgb444_dc_modes: u8,
    edid_hdmi_ycbcr444_dc_modes: u8,
    cea_rev: u8,
    hdmi: drm_hdmi_info,
    hdr_sink_metadata: hdr_sink_metadata,
    non_desktop: bool,
    monitor_range: drm_monitor_range_info,
    luminance_range: drm_luminance_range_info,
    mso_stream_count: u8,
    mso_pixel_overlap: u8,
    max_dsc_bpp: u32,
    vics: *mut u8,
    vics_len: i32,
    quirks: u32,
    source_physical_address: u16,
    amd_vsdb: drm_amd_vsdb_info,
    panel_type: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct platform_device {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_tv_margins {
    bottom: u32,
    left: u32,
    right: u32,
    top: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_h_2062 {
    lock: mutex,
    audio: drm_connector_hdmi_infoframe,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_tv_connector_state {
    select_subconnector: u32,
    subconnector: u32,
    margins: drm_connector_tv_margins,
    legacy_mode: u32,
    mode: u32,
    brightness: u32,
    contrast: u32,
    flicker_reduction: u32,
    overscan: u32,
    saturation: u32,
    hue: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi_infoframe {
    data: hdmi_infoframe,
    set: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi_state {
    broadcast_rgb: u32,
    infoframes: __SlateRecord_drm_connector_h_1088,
    is_limited_range: bool,
    output_bpc: u32,
    output_format: u32,
    tmds_char_rate: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_display_parent_interface {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_state {
    connector: *mut drm_connector,
    crtc: *mut drm_crtc,
    best_encoder: *mut drm_encoder,
    link_status: u32,
    state: *mut drm_atomic_commit,
    commit: *mut drm_crtc_commit,
    tv: drm_tv_connector_state,
    self_refresh_aware: bool,
    picture_aspect_ratio: u32,
    content_type: u32,
    hdcp_content_type: u32,
    scaling_mode: u32,
    content_protection: u32,
    colorspace: u32,
    color_format: u32,
    writeback_job: *mut drm_writeback_job,
    max_requested_bpc: u8,
    max_bpc: u8,
    privacy_screen_sw_state: u32,
    hdr_output_metadata: *mut drm_property_blob,
    hdmi: drm_connector_hdmi_state,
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
    __slate_bits_0: __slate_bits::__SlateBits987U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi_audio_funcs {
    startup: Option<unsafe extern "C" fn(*mut drm_connector) -> i32>,
    prepare: Option<unsafe extern "C" fn(*mut drm_connector, *mut hdmi_codec_daifmt, *mut hdmi_codec_params) -> i32>,
    shutdown: Option<unsafe extern "C" fn(*mut drm_connector)>,
    mute_stream: Option<unsafe extern "C" fn(*mut drm_connector, bool, i32) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_display_ip_ver {
    ver: u16,
    rel: u16,
    step: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_cec_funcs {
    phys_addr_invalidate: Option<unsafe extern "C" fn(*mut drm_connector)>,
    phys_addr_set: Option<unsafe extern "C" fn(*mut drm_connector, u16)>,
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
struct drm_connector_infoframe_funcs {
    clear_infoframe: Option<unsafe extern "C" fn(*mut drm_connector) -> i32>,
    write_infoframe: Option<unsafe extern "C" fn(*mut drm_connector, *const u8, u64) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i915_power_well {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ref_tracker {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi_funcs {
    tmds_char_rate_valid: Option<unsafe extern "C" fn(*const drm_connector, *const drm_display_mode, u64) -> i32>,
    read_edid: Option<unsafe extern "C" fn(*mut drm_connector) -> *const drm_edid>,
    avi: drm_connector_infoframe_funcs,
    hdmi: drm_connector_infoframe_funcs,
    audio: drm_connector_infoframe_funcs,
    hdr_drm: drm_connector_infoframe_funcs,
    spd: drm_connector_infoframe_funcs,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_funcs {
    dpms: Option<unsafe extern "C" fn(*mut drm_connector, i32) -> i32>,
    reset: Option<unsafe extern "C" fn(*mut drm_connector)>,
    detect: Option<unsafe extern "C" fn(*mut drm_connector, bool) -> u32>,
    force: Option<unsafe extern "C" fn(*mut drm_connector)>,
    fill_modes: Option<unsafe extern "C" fn(*mut drm_connector, u32, u32) -> i32>,
    set_property: Option<unsafe extern "C" fn(*mut drm_connector, *mut drm_property, u64) -> i32>,
    late_register: Option<unsafe extern "C" fn(*mut drm_connector) -> i32>,
    early_unregister: Option<unsafe extern "C" fn(*mut drm_connector)>,
    destroy: Option<unsafe extern "C" fn(*mut drm_connector)>,
    atomic_create_state: Option<unsafe extern "C" fn(*mut drm_connector) -> *mut drm_connector_state>,
    atomic_duplicate_state: Option<unsafe extern "C" fn(*mut drm_connector) -> *mut drm_connector_state>,
    atomic_destroy_state: Option<unsafe extern "C" fn(*mut drm_connector, *mut drm_connector_state)>,
    atomic_set_property: Option<unsafe extern "C" fn(*mut drm_connector, *mut drm_connector_state, *mut drm_property, u64) -> i32>,
    atomic_get_property: Option<unsafe extern "C" fn(*mut drm_connector, *const drm_connector_state, *mut drm_property, *mut u64) -> i32>,
    atomic_print_state: Option<unsafe extern "C" fn(*mut drm_printer, *const drm_connector_state)>,
    oob_hotplug_event: Option<unsafe extern "C" fn(*mut drm_connector, u32)>,
    debugfs_init: Option<unsafe extern "C" fn(*mut drm_connector, *mut dentry)>,
    color_format: Option<unsafe extern "C" fn(*const drm_connector_state) -> u32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_cmdline_mode {
    name: [u8; 32],
    specified: bool,
    refresh_specified: bool,
    bpp_specified: bool,
    pixel_clock: u32,
    xres: i32,
    yres: i32,
    bpp: i32,
    refresh: i32,
    rb: bool,
    interlace: bool,
    cvt: bool,
    margins: bool,
    force: u32,
    rotation_reflection: u32,
    panel_orientation: i32,
    tv_margins: drm_connector_tv_margins,
    tv_mode: u32,
    tv_mode_specified: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi_audio {
    funcs: *const drm_connector_hdmi_audio_funcs,
    codec_pdev: *mut platform_device,
    lock: mutex,
    plugged_cb: Option<unsafe extern "C" fn(*mut device, bool)>,
    plugged_cb_dev: *mut device,
    last_state: bool,
    dai_port: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dpll_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi {
    vendor: [u8; 8],
    product: [u8; 16],
    supported_formats: u64,
    funcs: *const drm_connector_hdmi_funcs,
    infoframes: __SlateRecord_drm_connector_h_2062,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_cec {
    mutex: mutex,
    funcs: *const drm_connector_cec_funcs,
    data: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector {
    dev: *mut drm_device,
    kdev: *mut device,
    attr: *mut device_attribute,
    fwnode: *mut fwnode_handle,
    head: list_head,
    global_connector_list_entry: list_head,
    base: drm_mode_object,
    name: *mut u8,
    mutex: mutex,
    index: u32,
    connector_type: i32,
    connector_type_id: i32,
    interlace_allowed: bool,
    doublescan_allowed: bool,
    stereo_allowed: bool,
    ycbcr_420_allowed: bool,
    registration_state: u32,
    modes: list_head,
    status: u32,
    probed_modes: list_head,
    display_info: drm_display_info,
    funcs: *const drm_connector_funcs,
    edid_blob_ptr: *mut drm_property_blob,
    properties: drm_object_properties,
    scaling_mode_property: *mut drm_property,
    vrr_capable_property: *mut drm_property,
    colorspace_property: *mut drm_property,
    color_format_property: *mut drm_property,
    path_blob_ptr: *mut drm_property_blob,
    max_bpc: u32,
    max_bpc_property: *mut drm_property,
    privacy_screen: *mut drm_privacy_screen,
    privacy_screen_notifier: notifier_block,
    privacy_screen_sw_state_property: *mut drm_property,
    privacy_screen_hw_state_property: *mut drm_property,
    broadcast_rgb_property: *mut drm_property,
    polled: u8,
    dpms: i32,
    helper_private: *const drm_connector_helper_funcs,
    cmdline_mode: drm_cmdline_mode,
    force: u32,
    edid_override: *const drm_edid,
    edid_override_mutex: mutex,
    epoch_counter: u64,
    possible_encoders: u32,
    encoder: *mut drm_encoder,
    eld: [u8; 128],
    eld_mutex: mutex,
    latency_present: [bool; 2],
    video_latency: [i32; 2],
    audio_latency: [i32; 2],
    ddc: *mut i2c_adapter,
    null_edid_counter: i32,
    bad_edid_counter: u32,
    edid_corrupt: bool,
    real_edid_checksum: u8,
    debugfs_entry: *mut dentry,
    state: *mut drm_connector_state,
    tile_blob_ptr: *mut drm_property_blob,
    has_tile: bool,
    tile_group: *mut drm_tile_group,
    tile_is_single_monitor: bool,
    num_h_tile: u8,
    num_v_tile: u8,
    tile_h_loc: u8,
    tile_v_loc: u8,
    tile_h_size: u16,
    tile_v_size: u16,
    free_node: llist_node,
    hdmi: drm_connector_hdmi,
    hdmi_audio: drm_connector_hdmi_audio,
    cec: drm_connector_cec,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_tile_group {
    refcount: kref,
    dev: *mut drm_device,
    id: i32,
    group_data: [u8; 9],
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
    __slate_bits_0: __slate_bits::__SlateBits990U0,
    mmio_offset: u32,
    pipe_offsets: [u32; 9],
    trans_offsets: [u32; 9],
    cursor_offsets: [u32; 4],
    color: __SlateRecord_intel_display_device_h_337,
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
union __SlateRecord_intel_dpll_mgr_h_264 {
    c10: intel_c10pll_state,
    c20: intel_c20pll_state,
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
struct intel_display_power_domain_set {
    mask: intel_power_domain_mask,
}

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
struct intel_dsb {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_fbc {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_global_commit {}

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
struct i915_audio_component {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dpll_state {
    pipe_mask: u8,
    hw_state: intel_dpll_hw_state,
}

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
struct intel_opregion {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_overlay {}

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
struct __SlateRecord_intel_display_core_h_120 {
    platdev: *mut platform_device,
    irq: i32,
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
struct __SlateRecord_intel_display_core_h_141 {
    nssc: i32,
    ssc: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct g4x_pipe_wm {
    plane: [u16; 8],
    fbc: u16,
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
struct __SlateRecord_intel_display_core_h_170 {
    last_jiffies: u64,
    count: i32,
    blocked_count: i32,
    state: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vlv_wm_ddl_values {
    plane: [u8; 8],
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
struct vlv_wm_values {
    pipe: [g4x_pipe_wm; 3],
    sr: g4x_sr_wm,
    ddl: [vlv_wm_ddl_values; 3],
    level: u8,
    cxsr: bool,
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
struct dram_info {}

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
struct g4x_wm_values {
    pipe: [g4x_pipe_wm; 2],
    sr: g4x_sr_wm,
    hpll: g4x_sr_wm,
    cxsr: bool,
    hpll_en: bool,
    fbc_en: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct skl_ddb_entry {
    start: u16,
    end: u16,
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
union __SlateRecord_pm_qos_h_109 {
    pnode: plist_node,
    flr: pm_qos_flags_request,
    freq: freq_qos_request,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct msi_msg {}

#[repr(C)]
#[derive(Clone, Copy)]
struct msi_desc {}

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
    __slate_bits_0: __slate_bits::__SlateBits1065U0,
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
struct pm_qos_constraints {
    list: plist_head,
    target_value: i32,
    default_value: i32,
    no_constraint_value: i32,
    r#type: u32,
    notifiers: *mut blocking_notifier_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pm_qos_request {
    node: plist_node,
    qos: *mut pm_qos_constraints,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pm_qos_flags_request {
    node: list_head,
    flags: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pm_qos_flags {
    list: list_head,
    effective_flags: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct freq_constraints {
    min_freq: pm_qos_constraints,
    min_freq_notifiers: blocking_notifier_head,
    max_freq: pm_qos_constraints,
    max_freq_notifiers: blocking_notifier_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct freq_qos_request {
    r#type: u32,
    pnode: plist_node,
    qos: *mut freq_constraints,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct msi_parent_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_qos_request {
    r#type: u32,
    data: __SlateRecord_pm_qos_h_109,
    dev: *mut device,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_qos {
    resume_latency: pm_qos_constraints,
    latency_tolerance: pm_qos_constraints,
    freq: freq_constraints,
    flags: pm_qos_flags,
    resume_latency_req: *mut dev_pm_qos_request,
    latency_tolerance_req: *mut dev_pm_qos_request,
    flags_req: *mut dev_pm_qos_request,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdev {
    kobj: kobject,
    owner: *mut module,
    ops: *const file_operations,
    list: list_head,
    dev: u32,
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_common_data {
    state_use_accessors: u32,
    node: u32,
    handler_data: *mut (),
    msi_desc: *mut msi_desc,
    affinity: [cpumask; 1],
    effective_affinity: [cpumask; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gpio_device {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_data {
    mask: u32,
    irq: u32,
    hwirq: u64,
    common: *mut irq_common_data,
    chip: *mut irq_chip,
    domain: *mut irq_domain,
    parent_data: *mut irq_data,
    chip_data: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_chip {
    name: *const u8,
    irq_startup: Option<unsafe extern "C" fn(*mut irq_data) -> u32>,
    irq_shutdown: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_enable: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_disable: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_ack: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_mask: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_mask_ack: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_unmask: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_eoi: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_set_affinity: Option<unsafe extern "C" fn(*mut irq_data, *const cpumask, bool) -> i32>,
    irq_pre_redirect: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_retrigger: Option<unsafe extern "C" fn(*mut irq_data) -> i32>,
    irq_set_type: Option<unsafe extern "C" fn(*mut irq_data, u32) -> i32>,
    irq_set_wake: Option<unsafe extern "C" fn(*mut irq_data, u32) -> i32>,
    irq_bus_lock: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_bus_sync_unlock: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_suspend: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_resume: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_pm_shutdown: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_calc_mask: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_print_chip: Option<unsafe extern "C" fn(*mut irq_data, *mut seq_file)>,
    irq_request_resources: Option<unsafe extern "C" fn(*mut irq_data) -> i32>,
    irq_release_resources: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_compose_msi_msg: Option<unsafe extern "C" fn(*mut irq_data, *mut msi_msg)>,
    irq_write_msi_msg: Option<unsafe extern "C" fn(*mut irq_data, *mut msi_msg)>,
    irq_get_irqchip_state: Option<unsafe extern "C" fn(*mut irq_data, u32, *mut bool) -> i32>,
    irq_set_irqchip_state: Option<unsafe extern "C" fn(*mut irq_data, u32, bool) -> i32>,
    irq_set_vcpu_affinity: Option<unsafe extern "C" fn(*mut irq_data, *mut ()) -> i32>,
    ipi_send_single: Option<unsafe extern "C" fn(*mut irq_data, u32)>,
    ipi_send_mask: Option<unsafe extern "C" fn(*mut irq_data, *const cpumask)>,
    irq_nmi_setup: Option<unsafe extern "C" fn(*mut irq_data) -> i32>,
    irq_nmi_teardown: Option<unsafe extern "C" fn(*mut irq_data)>,
    irq_force_complete_move: Option<unsafe extern "C" fn(*mut irq_data)>,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irqstat {
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_redirect {
    work: irq_work,
    target_cpu: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct irq_desc {
    irq_common_data: irq_common_data,
    irq_data: irq_data,
    kstat_irqs: *mut irqstat,
    handle_irq: Option<unsafe extern "C" fn(*mut irq_desc)>,
    action: *mut irqaction,
    status_use_accessors: u32,
    core_internal_state__do_not_mess_with_it: u32,
    depth: u32,
    wake_depth: u32,
    tot_count: u64,
    last_unhandled: u64,
    irq_count: u32,
    irqs_unhandled: u32,
    threads_handled: __SlateRecord_types_h_188,
    threads_handled_last: i32,
    lock: raw_spinlock,
    percpu_enabled: *mut cpumask,
    redirect: irq_redirect,
    affinity_hint: *const cpumask,
    affinity_notify: *mut irq_affinity_notify,
    pending_mask: [cpumask; 1],
    threads_oneshot: u64,
    threads_active: __SlateRecord_types_h_188,
    wait_for_threads: wait_queue_head,
    nr_actions: u32,
    no_suspend_depth: u32,
    cond_suspend_depth: u32,
    force_resume_depth: u32,
    dir: *mut proc_dir_entry,
    refcnt: __SlateRecord_types_h_200,
    rcu: callback_head,
    kobj: kobject,
    request_mutex: mutex,
    parent_irq: i32,
    owner: *mut module,
    name: *const u8,
    resend_node: hlist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_chip_regs {
    enable: u64,
    disable: u64,
    mask: u64,
    ack: u64,
    eoi: u64,
    r#type: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_chip_type {
    chip: irq_chip,
    regs: irq_chip_regs,
    handler: Option<unsafe extern "C" fn(*mut irq_desc)>,
    r#type: u32,
    mask_cache_priv: u32,
    mask_cache: *mut u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_pwm_h_348 {
    nonatomic_lock: mutex,
    atomic_lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_chip_generic {
    lock: raw_spinlock,
    reg_base: *mut (),
    reg_readl: Option<unsafe extern "C" fn(*mut ()) -> u32>,
    reg_writel: Option<unsafe extern "C" fn(u32, *mut ())>,
    suspend: Option<unsafe extern "C" fn(*mut irq_chip_generic)>,
    resume: Option<unsafe extern "C" fn(*mut irq_chip_generic)>,
    irq_base: u32,
    irq_cnt: u32,
    mask_cache: u32,
    wake_enabled: u32,
    wake_active: u32,
    num_ct: u32,
    private: *mut (),
    installed: u64,
    unused: u64,
    domain: *mut irq_domain,
    list: list_head,
    chip_types: [irq_chip_type; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_user_namespace_h_26 {
    __slate_anon_0: __SlateRecord_user_namespace_h_27,
    __slate_anon_1: __SlateRecord_user_namespace_h_31,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_user_namespace_h_27 {
    extent: [uid_gid_extent; 5],
    nr_extents: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_user_namespace_h_31 {
    forward: *mut uid_gid_extent,
    reverse: *mut uid_gid_extent,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct binfmt_misc {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain_chip_generic {
    irqs_per_chip: u32,
    num_chips: u32,
    irq_flags_to_clear: u32,
    irq_flags_to_set: u32,
    gc_flags: u32,
    exit: Option<unsafe extern "C" fn(*mut irq_chip_generic)>,
    gc: [*mut irq_chip_generic; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct property {
    name: *mut u8,
    length: i32,
    value: *mut (),
    next: *mut property,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_node {
    name: *const u8,
    phandle: u32,
    full_name: *const u8,
    fwnode: fwnode_handle,
    properties: *mut property,
    deadprops: *mut property,
    parent: *mut device_node,
    child: *mut device_node,
    sibling: *mut device_node,
    _flags: u64,
    data: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct of_phandle_args {
    np: *mut device_node,
    args_count: i32,
    args: [u32; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_fwspec {
    fwnode: *mut fwnode_handle,
    param_count: i32,
    param: [u32; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_fwspec_info {
    flags: u64,
    affinity: *const cpumask,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain_ops {
    r#match: Option<unsafe extern "C" fn(*mut irq_domain, *mut device_node, u32) -> i32>,
    select: Option<unsafe extern "C" fn(*mut irq_domain, *mut irq_fwspec, u32) -> i32>,
    map: Option<unsafe extern "C" fn(*mut irq_domain, u32, u64) -> i32>,
    unmap: Option<unsafe extern "C" fn(*mut irq_domain, u32)>,
    xlate: Option<unsafe extern "C" fn(*mut irq_domain, *mut device_node, *const u32, u32, *mut u64, *mut u32) -> i32>,
    alloc: Option<unsafe extern "C" fn(*mut irq_domain, u32, u32, *mut ()) -> i32>,
    free: Option<unsafe extern "C" fn(*mut irq_domain, u32, u32)>,
    activate: Option<unsafe extern "C" fn(*mut irq_domain, *mut irq_data, bool) -> i32>,
    deactivate: Option<unsafe extern "C" fn(*mut irq_domain, *mut irq_data)>,
    translate: Option<unsafe extern "C" fn(*mut irq_domain, *mut irq_fwspec, *mut u64, *mut u32) -> i32>,
    get_fwspec_info: Option<unsafe extern "C" fn(*mut irq_fwspec, *mut irq_fwspec_info) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {
    link: list_head,
    name: *const u8,
    ops: *const irq_domain_ops,
    host_data: *mut (),
    flags: u32,
    mapcount: u32,
    mutex: mutex,
    root: *mut irq_domain,
    fwnode: *mut fwnode_handle,
    bus_token: u32,
    gc: *mut irq_domain_chip_generic,
    dev: *mut device,
    pm_dev: *mut device,
    parent: *mut irq_domain,
    msi_parent_ops: *const msi_parent_ops,
    exit: Option<unsafe extern "C" fn(*mut irq_domain)>,
    hwirq_max: u64,
    revmap_size: u32,
    revmap_tree: xarray,
    revmap: [*mut irq_data; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gpio_chip {
    label: *const u8,
    gpiodev: *mut gpio_device,
    parent: *mut device,
    fwnode: *mut fwnode_handle,
    owner: *mut module,
    request: Option<unsafe extern "C" fn(*mut gpio_chip, u32) -> i32>,
    free: Option<unsafe extern "C" fn(*mut gpio_chip, u32)>,
    get_direction: Option<unsafe extern "C" fn(*mut gpio_chip, u32) -> i32>,
    direction_input: Option<unsafe extern "C" fn(*mut gpio_chip, u32) -> i32>,
    direction_output: Option<unsafe extern "C" fn(*mut gpio_chip, u32, i32) -> i32>,
    get: Option<unsafe extern "C" fn(*mut gpio_chip, u32) -> i32>,
    get_multiple: Option<unsafe extern "C" fn(*mut gpio_chip, *mut u64, *mut u64) -> i32>,
    set: Option<unsafe extern "C" fn(*mut gpio_chip, u32, i32) -> i32>,
    set_multiple: Option<unsafe extern "C" fn(*mut gpio_chip, *mut u64, *mut u64) -> i32>,
    set_config: Option<unsafe extern "C" fn(*mut gpio_chip, u32, u64) -> i32>,
    to_irq: Option<unsafe extern "C" fn(*mut gpio_chip, u32) -> i32>,
    dbg_show: Option<unsafe extern "C" fn(*mut seq_file, *mut gpio_chip)>,
    init_valid_mask: Option<unsafe extern "C" fn(*mut gpio_chip, *mut u64, u32) -> i32>,
    add_pin_ranges: Option<unsafe extern "C" fn(*mut gpio_chip) -> i32>,
    en_hw_timestamp: Option<unsafe extern "C" fn(*mut gpio_chip, u32, u64) -> i32>,
    dis_hw_timestamp: Option<unsafe extern "C" fn(*mut gpio_chip, u32, u64) -> i32>,
    base: i32,
    ngpio: u16,
    offset: u16,
    names: *const *const u8,
    can_sleep: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_taskset {}

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_586: [u8; 19] = *b"i915.import_ns=PWM\0";

#[repr(C)]
#[derive(Clone, Copy)]
struct pwm_args {
    period: u64,
    polarity: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pwm_waveform {
    period_length_ns: u64,
    duty_length_ns: u64,
    duty_offset_ns: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pwm_state {
    period: u64,
    duty_cycle: u64,
    polarity: u32,
    enabled: bool,
    usage_power: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pwm_device {
    label: *const u8,
    flags: u64,
    hwpwm: u32,
    chip: *mut pwm_chip,
    args: pwm_args,
    state: pwm_state,
    last: pwm_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_cgroup_defs_h_644 {
    __slate_anon_0: __SlateRecord_cgroup_defs_h_645,
    __slate_anon_1: __SlateRecord_cgroup_defs_h_646,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cgroup_defs_h_645 {
    __empty_ancestors: __SlateRecord_cgroup_defs_h_645_2,
    ancestors: [*mut cgroup; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cgroup_defs_h_645_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cgroup_defs_h_646 {
    _root_ancestor: *mut cgroup,
    __slate_anon_1: __SlateRecord_cgroup_defs_h_648,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cgroup_defs_h_648 {
    __empty__low_ancestors: __SlateRecord_cgroup_defs_h_648_2,
    _low_ancestors: [*mut cgroup; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cgroup_defs_h_648_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct pwm_capture {
    period: u32,
    duty_cycle: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pwm_ops {
    request: Option<unsafe extern "C" fn(*mut pwm_chip, *mut pwm_device) -> i32>,
    free: Option<unsafe extern "C" fn(*mut pwm_chip, *mut pwm_device)>,
    capture: Option<unsafe extern "C" fn(*mut pwm_chip, *mut pwm_device, *mut pwm_capture, u64) -> i32>,
    sizeof_wfhw: u64,
    round_waveform_tohw: Option<unsafe extern "C" fn(*mut pwm_chip, *mut pwm_device, *const pwm_waveform, *mut ()) -> i32>,
    round_waveform_fromhw: Option<unsafe extern "C" fn(*mut pwm_chip, *mut pwm_device, *const (), *mut pwm_waveform) -> i32>,
    read_waveform: Option<unsafe extern "C" fn(*mut pwm_chip, *mut pwm_device, *mut ()) -> i32>,
    write_waveform: Option<unsafe extern "C" fn(*mut pwm_chip, *mut pwm_device, *const ()) -> i32>,
    apply: Option<unsafe extern "C" fn(*mut pwm_chip, *mut pwm_device, *const pwm_state) -> i32>,
    get_state: Option<unsafe extern "C" fn(*mut pwm_chip, *mut pwm_device, *mut pwm_state) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct disk_stats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_holder_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct partition_meta_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_cluster_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct pwm_chip {
    dev: device,
    cdev: cdev,
    ops: *const pwm_ops,
    owner: *mut module,
    id: u32,
    npwm: u32,
    of_xlate: Option<unsafe extern "C" fn(*mut pwm_chip, *const of_phandle_args) -> *mut pwm_device>,
    atomic: bool,
    gpio: gpio_chip,
    uses_pwmchip_alloc: bool,
    operational: bool,
    __slate_anon_11: __SlateRecord_pwm_h_348,
    pwms: [pwm_device; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct regulator {}

#[repr(C)]
#[derive(Clone, Copy)]
struct taskstats {
    version: u16,
    ac_exitcode: u32,
    ac_flag: u8,
    ac_nice: u8,
    cpu_count: u64,
    cpu_delay_total: u64,
    blkio_count: u64,
    blkio_delay_total: u64,
    swapin_count: u64,
    swapin_delay_total: u64,
    cpu_run_real_total: u64,
    cpu_run_virtual_total: u64,
    ac_comm: [u8; 32],
    ac_sched: u8,
    ac_pad: [u8; 3],
    __slate_pad_15: [u8; 4],
    ac_uid: u32,
    ac_gid: u32,
    ac_pid: u32,
    ac_ppid: u32,
    ac_btime: u32,
    ac_etime: u64,
    ac_utime: u64,
    ac_stime: u64,
    ac_minflt: u64,
    ac_majflt: u64,
    coremem: u64,
    virtmem: u64,
    hiwater_rss: u64,
    hiwater_vm: u64,
    read_char: u64,
    write_char: u64,
    read_syscalls: u64,
    write_syscalls: u64,
    read_bytes: u64,
    write_bytes: u64,
    cancelled_write_bytes: u64,
    nvcsw: u64,
    nivcsw: u64,
    ac_utimescaled: u64,
    ac_stimescaled: u64,
    cpu_scaled_run_real_total: u64,
    freepages_count: u64,
    freepages_delay_total: u64,
    thrashing_count: u64,
    thrashing_delay_total: u64,
    ac_btime64: u64,
    compact_count: u64,
    compact_delay_total: u64,
    ac_tgid: u32,
    ac_tgetime: u64,
    ac_exe_dev: u64,
    ac_exe_inode: u64,
    wpcopy_count: u64,
    wpcopy_delay_total: u64,
    irq_count: u64,
    irq_delay_total: u64,
    cpu_delay_max: u64,
    cpu_delay_min: u64,
    blkio_delay_max: u64,
    blkio_delay_min: u64,
    swapin_delay_max: u64,
    swapin_delay_min: u64,
    freepages_delay_max: u64,
    freepages_delay_min: u64,
    thrashing_delay_max: u64,
    thrashing_delay_min: u64,
    compact_delay_max: u64,
    compact_delay_min: u64,
    wpcopy_delay_max: u64,
    wpcopy_delay_min: u64,
    irq_delay_max: u64,
    irq_delay_min: u64,
    cpu_delay_max_ts: __kernel_timespec,
    blkio_delay_max_ts: __kernel_timespec,
    swapin_delay_max_ts: __kernel_timespec,
    freepages_delay_max_ts: __kernel_timespec,
    thrashing_delay_max_ts: __kernel_timespec,
    compact_delay_max_ts: __kernel_timespec,
    wpcopy_delay_max_ts: __kernel_timespec,
    irq_delay_max_ts: __kernel_timespec,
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_i2c_h_551 {
    xfer: Option<unsafe extern "C" fn(*mut i2c_adapter, *mut i2c_msg, i32) -> i32>,
    master_xfer: Option<unsafe extern "C" fn(*mut i2c_adapter, *mut i2c_msg, i32) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_i2c_h_557 {
    xfer_atomic: Option<unsafe extern "C" fn(*mut i2c_adapter, *mut i2c_msg, i32) -> i32>,
    master_xfer_atomic: Option<unsafe extern "C" fn(*mut i2c_adapter, *mut i2c_msg, i32) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uid_gid_extent {
    first: u32,
    lower_first: u32,
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uid_gid_map {
    __slate_anon_0: __SlateRecord_user_namespace_h_26,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pinctrl {}

#[repr(C)]
#[derive(Clone, Copy)]
struct pinctrl_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {
    uid_map: uid_gid_map,
    gid_map: uid_gid_map,
    projid_map: uid_gid_map,
    parent: *mut user_namespace,
    level: i32,
    owner: __SlateRecord_uidgid_types_h_7,
    group: __SlateRecord_uidgid_types_h_11,
    ns: ns_common,
    flags: u64,
    parent_could_setfcap: bool,
    keyring_name_list: list_head,
    user_keyring_register: *mut key,
    keyring_sem: rw_semaphore,
    work: work_struct,
    set: ctl_table_set,
    sysctls: *mut ctl_table_header,
    ucounts: *mut ucounts,
    ucount_max: [i64; 11],
    rlimit_max: [i64; 4],
    binfmt_misc: *mut binfmt_misc,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ucounts {
    node: hlist_nulls_node,
    ns: *mut user_namespace,
    uid: __SlateRecord_uidgid_types_h_7,
    rcu: callback_head,
    count: __SlateRecord_types_h_200,
    ucount: [__SlateRecord_types_h_195; 11],
    rlimit: [__SlateRecord_types_h_195; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernel_stat {
    irqs_sum: u64,
    softirqs: [u32; 10],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct u64_stats_sync {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_bpf {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cec_adapter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kthread_worker {
    flags: u32,
    lock: raw_spinlock,
    work_list: list_head,
    delayed_work_list: list_head,
    task: *mut task_struct,
    current_work: *mut kthread_work,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kthread_work {
    node: list_head,
    func: Option<unsafe extern "C" fn(*mut kthread_work)>,
    worker: *mut kthread_worker,
    canceling: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct psi_group {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_file {
    kn: *mut kernfs_node,
    notified_at: u64,
    notify_timer: timer_list,
    lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_subsys_state {
    cgroup: *mut cgroup,
    ss: *mut cgroup_subsys,
    refcnt: percpu_ref,
    rstat_cpu: *mut css_rstat_cpu,
    sibling: list_head,
    children: list_head,
    id: i32,
    flags: u32,
    serial_nr: u64,
    online_cnt: __SlateRecord_types_h_188,
    destroy_work: work_struct,
    destroy_rwork: rcu_work,
    parent: *mut cgroup_subsys_state,
    nr_descendants: i32,
    nr_populated_csets: i32,
    nr_populated_children: i32,
    kill_finish_work: work_struct,
    rstat_flush_next: *mut cgroup_subsys_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct css_set {
    subsys: [*mut cgroup_subsys_state; 14],
    refcount: refcount_struct,
    dom_cset: *mut css_set,
    dfl_cgrp: *mut cgroup,
    nr_tasks: i32,
    tasks: list_head,
    mg_tasks: list_head,
    dying_tasks: list_head,
    task_iters: list_head,
    e_cset_node: [list_head; 14],
    threaded_csets: list_head,
    threaded_csets_node: list_head,
    hlist: hlist_node,
    cgrp_links: list_head,
    mg_src_preload_node: list_head,
    mg_dst_preload_node: list_head,
    mg_node: list_head,
    mg_src_cgrp: *mut cgroup,
    mg_dst_cgrp: *mut cgroup,
    mg_dst_cset: *mut css_set,
    dead: bool,
    callback_head: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_base_stat {
    cputime: task_cputime,
    ntime: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct css_rstat_cpu {
    updated_children: *mut cgroup_subsys_state,
    updated_next: *mut cgroup_subsys_state,
    lnode: llist_node,
    owner: *mut cgroup_subsys_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_rstat_base_cpu {
    bsync: u64_stats_sync,
    bstat: cgroup_base_stat,
    last_bstat: cgroup_base_stat,
    subtree_bstat: cgroup_base_stat,
    last_subtree_bstat: cgroup_base_stat,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_freezer_state {
    freeze: bool,
    e_freeze: bool,
    nr_frozen_descendants: i32,
    nr_frozen_tasks: i32,
    freeze_seq: seqcount_spinlock,
    freeze_start_nsec: u64,
    frozen_nsec: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup {
    self_: cgroup_subsys_state,
    flags: u64,
    level: i32,
    max_depth: i32,
    nr_descendants: i32,
    nr_dying_descendants: i32,
    max_descendants: i32,
    nr_populated_domain_children: i32,
    nr_populated_threaded_children: i32,
    nr_threaded_children: i32,
    kill_seq: u32,
    kn: *mut kernfs_node,
    procs_file: cgroup_file,
    events_file: cgroup_file,
    psi_files: [cgroup_file; 0],
    subtree_control: u32,
    subtree_ss_mask: u32,
    old_subtree_control: u32,
    old_subtree_ss_mask: u32,
    subsys: [*mut cgroup_subsys_state; 14],
    nr_dying_subsys: [i32; 14],
    root: *mut cgroup_root,
    cset_links: list_head,
    e_csets: [list_head; 14],
    dom_cgrp: *mut cgroup,
    old_dom_cgrp: *mut cgroup,
    rstat_base_cpu: *mut cgroup_rstat_base_cpu,
    _pad_: cacheline_padding,
    last_bstat: cgroup_base_stat,
    bstat: cgroup_base_stat,
    prev_cputime: prev_cputime,
    pidlists: list_head,
    pidlist_mutex: mutex,
    offline_waitq: wait_queue_head,
    release_agent_work: work_struct,
    psi: *mut psi_group,
    bpf: cgroup_bpf,
    freezer: cgroup_freezer_state,
    __slate_anon_38: __SlateRecord_cgroup_defs_h_644,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_plane_helper_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_root {
    kf_root: *mut kernfs_root,
    subsys_mask: u32,
    hierarchy_id: i32,
    root_list: list_head,
    rcu: callback_head,
    nr_cgrps: __SlateRecord_types_h_188,
    flags: u32,
    release_agent_path: [u8; 4096],
    name: [u8; 64],
    cgrp: cgroup,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cftype {
    name: [u8; 64],
    private: u64,
    max_write_len: u64,
    flags: u32,
    file_offset: u32,
    ss: *mut cgroup_subsys,
    node: list_head,
    kf_ops: *mut kernfs_ops,
    open: Option<unsafe extern "C" fn(*mut kernfs_open_file) -> i32>,
    release: Option<unsafe extern "C" fn(*mut kernfs_open_file)>,
    read_u64: Option<unsafe extern "C" fn(*mut cgroup_subsys_state, *mut cftype) -> u64>,
    read_s64: Option<unsafe extern "C" fn(*mut cgroup_subsys_state, *mut cftype) -> i64>,
    seq_show: Option<unsafe extern "C" fn(*mut seq_file, *mut ()) -> i32>,
    seq_start: Option<unsafe extern "C" fn(*mut seq_file, *mut i64) -> *mut ()>,
    seq_next: Option<unsafe extern "C" fn(*mut seq_file, *mut (), *mut i64) -> *mut ()>,
    seq_stop: Option<unsafe extern "C" fn(*mut seq_file, *mut ())>,
    write_u64: Option<unsafe extern "C" fn(*mut cgroup_subsys_state, *mut cftype, u64) -> i32>,
    write_s64: Option<unsafe extern "C" fn(*mut cgroup_subsys_state, *mut cftype, i64) -> i32>,
    write: Option<unsafe extern "C" fn(*mut kernfs_open_file, *mut u8, u64, i64) -> i64>,
    poll: Option<unsafe extern "C" fn(*mut kernfs_open_file, *mut poll_table_struct) -> u32>,
    lockdep_key: lock_class_key,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_subsys {
    css_alloc: Option<unsafe extern "C" fn(*mut cgroup_subsys_state) -> *mut cgroup_subsys_state>,
    css_online: Option<unsafe extern "C" fn(*mut cgroup_subsys_state) -> i32>,
    css_offline: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    css_released: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    css_free: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    css_reset: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    css_killed: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    css_rstat_flush: Option<unsafe extern "C" fn(*mut cgroup_subsys_state, i32)>,
    css_extra_stat_show: Option<unsafe extern "C" fn(*mut seq_file, *mut cgroup_subsys_state) -> i32>,
    css_local_stat_show: Option<unsafe extern "C" fn(*mut seq_file, *mut cgroup_subsys_state) -> i32>,
    can_attach: Option<unsafe extern "C" fn(*mut cgroup_taskset) -> i32>,
    cancel_attach: Option<unsafe extern "C" fn(*mut cgroup_taskset)>,
    attach: Option<unsafe extern "C" fn(*mut cgroup_taskset)>,
    can_fork: Option<unsafe extern "C" fn(*mut task_struct, *mut css_set) -> i32>,
    cancel_fork: Option<unsafe extern "C" fn(*mut task_struct, *mut css_set)>,
    fork: Option<unsafe extern "C" fn(*mut task_struct)>,
    exit: Option<unsafe extern "C" fn(*mut task_struct)>,
    release: Option<unsafe extern "C" fn(*mut task_struct)>,
    bind: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    __slate_bits_0: __slate_bits::__SlateBits1175U0,
    id: i32,
    name: *const u8,
    legacy_name: *const u8,
    root: *mut cgroup_root,
    css_idr: idr,
    cfts: list_head,
    dfl_cftypes: *mut cftype,
    legacy_cftypes: *mut cftype,
    depends_on: u32,
    rstat_ss_lock: spinlock,
    lhead: *mut llist_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_self_refresh_data {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_pending_vblank_event {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_helper_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_namespace {
    ns: ns_common,
    user_ns: *mut user_namespace,
    ucounts: *mut ucounts,
    root_cset: *mut css_set,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fprop_local_percpu {
    events: percpu_counter,
    period: u32,
    lock: raw_spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct bdi_writeback {
    bdi: *mut backing_dev_info,
    state: u64,
    last_old_flush: u64,
    b_dirty: list_head,
    b_io: list_head,
    b_more_io: list_head,
    b_dirty_time: list_head,
    list_lock: spinlock,
    writeback_inodes: __SlateRecord_types_h_188,
    stat: [percpu_counter; 5],
    bw_time_stamp: u64,
    dirtied_stamp: u64,
    written_stamp: u64,
    write_bandwidth: u64,
    avg_write_bandwidth: u64,
    dirty_ratelimit: u64,
    balanced_dirty_ratelimit: u64,
    completions: fprop_local_percpu,
    dirty_exceeded: i32,
    start_all_reason: u32,
    work_lock: spinlock,
    work_list: list_head,
    dwork: delayed_work,
    bw_dwork: delayed_work,
    bdi_node: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct backing_dev_info {
    id: u64,
    rb_node: rb_node,
    bdi_list: list_head,
    ra_pages: u64,
    io_pages: u64,
    refcnt: kref,
    capabilities: u32,
    min_ratio: u32,
    max_ratio: u32,
    max_prop_frac: u32,
    tot_write_bandwidth: __SlateRecord_types_h_195,
    last_bdp_sleep: u64,
    wb: bdi_writeback,
    wb_list: list_head,
    wb_waitq: wait_queue_head,
    dev: *mut device,
    dev_name: [u8; 64],
    owner: *mut device,
    debug_dir: *mut dentry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct bio_vec {
    bv_page: *mut page,
    bv_len: u32,
    bv_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {
    bd_start_sect: u64,
    bd_nr_sectors: u64,
    bd_disk: *mut gendisk,
    bd_queue: *mut request_queue,
    bd_stats: *mut disk_stats,
    bd_stamp: u64,
    __bd_flags: __SlateRecord_types_h_188,
    bd_dev: u32,
    bd_mapping: *mut address_space,
    bd_openers: __SlateRecord_types_h_188,
    bd_size_lock: spinlock,
    bd_claiming: *mut (),
    bd_holder: *mut (),
    bd_holder_ops: *const blk_holder_ops,
    bd_holder_lock: mutex,
    bd_holders: i32,
    bd_holder_dir: *mut kobject,
    bd_fsfreeze_count: __SlateRecord_types_h_188,
    bd_fsfreeze_mutex: mutex,
    bd_meta_info: *mut partition_meta_info,
    bd_writers: i32,
    bd_security: *mut (),
    bd_device: device,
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
struct writeback_control {
    nr_to_write: i64,
    pages_skipped: i64,
    range_start: i64,
    range_end: i64,
    sync_mode: u32,
    __slate_bits_0: __slate_bits::__SlateBits607U0,
    fbatch: folio_batch,
    index: u64,
    saved_err: i32,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct reclaim_state {
    reclaimed: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_sequential_cluster {
    next: [u32; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_info_struct {
    users: percpu_ref,
    flags: u64,
    prio: i16,
    list: plist_node,
    r#type: i8,
    max: u32,
    cluster_info: *mut swap_cluster_info,
    free_clusters: list_head,
    full_clusters: list_head,
    nonfull_clusters: [list_head; 1],
    frag_clusters: [list_head; 1],
    pages: u32,
    inuse_pages: __SlateRecord_types_h_195,
    global_cluster: *mut swap_sequential_cluster,
    global_cluster_lock: spinlock,
    swap_extent_root: rb_root,
    bdev: *mut block_device,
    swap_file: *mut file,
    comp: completion,
    lock: spinlock,
    discard_work: work_struct,
    reclaim_work: work_struct,
    discard_clusters: list_head,
    avail_list: plist_node,
    ops: *const swap_ops,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i2c_msg {
    addr: u16,
    flags: u16,
    len: u16,
    buf: *mut u8,
}

// Data for SMBus Messages
// As specified in SMBus standard
#[repr(C)]
#[derive(Clone, Copy)]
union i2c_smbus_data {
    byte: u8,
    word: u16,
    block: [u8; 34],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i2c_algorithm {
    __slate_anon_0: __SlateRecord_i2c_h_551,
    __slate_anon_1: __SlateRecord_i2c_h_557,
    smbus_xfer: Option<unsafe extern "C" fn(*mut i2c_adapter, u16, u16, u8, u8, i32, *mut i2c_smbus_data) -> i32>,
    smbus_xfer_atomic: Option<unsafe extern "C" fn(*mut i2c_adapter, u16, u16, u8, u8, i32, *mut i2c_smbus_data) -> i32>,
    functionality: Option<unsafe extern "C" fn(*mut i2c_adapter) -> u32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i2c_lock_operations {
    lock_bus: Option<unsafe extern "C" fn(*mut i2c_adapter, u32)>,
    trylock_bus: Option<unsafe extern "C" fn(*mut i2c_adapter, u32) -> i32>,
    unlock_bus: Option<unsafe extern "C" fn(*mut i2c_adapter, u32)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_tunnel {}

#[repr(C)]
#[derive(Clone, Copy)]
struct i2c_bus_recovery_info {
    recover_bus: Option<unsafe extern "C" fn(*mut i2c_adapter) -> i32>,
    get_scl: Option<unsafe extern "C" fn(*mut i2c_adapter) -> i32>,
    set_scl: Option<unsafe extern "C" fn(*mut i2c_adapter, i32)>,
    get_sda: Option<unsafe extern "C" fn(*mut i2c_adapter) -> i32>,
    set_sda: Option<unsafe extern "C" fn(*mut i2c_adapter, i32)>,
    get_bus_free: Option<unsafe extern "C" fn(*mut i2c_adapter) -> i32>,
    prepare_recovery: Option<unsafe extern "C" fn(*mut i2c_adapter)>,
    unprepare_recovery: Option<unsafe extern "C" fn(*mut i2c_adapter)>,
    scl_gpiod: *mut gpio_desc,
    sda_gpiod: *mut gpio_desc,
    pinctrl: *mut pinctrl,
    pins_default: *mut pinctrl_state,
    pins_gpio: *mut pinctrl_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i2c_adapter_quirks {
    flags: u64,
    max_num_msgs: i32,
    max_write_len: u16,
    max_read_len: u16,
    max_comb_1st_msg_len: u16,
    max_comb_2nd_msg_len: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i2c_adapter {
    owner: *mut module,
    class: u32,
    algo: *const i2c_algorithm,
    algo_data: *mut (),
    lock_ops: *const i2c_lock_operations,
    bus_lock: rt_mutex,
    mux_lock: rt_mutex,
    timeout: i32,
    retries: i32,
    dev: device,
    locked_flags: u64,
    nr: i32,
    name: [u8; 48],
    dev_released: completion,
    userspace_clients_lock: mutex,
    userspace_clients: list_head,
    bus_recovery_info: *mut i2c_bus_recovery_info,
    quirks: *const i2c_adapter_quirks,
    host_notify_domain: *mut irq_domain,
    bus_regulator: *mut regulator,
    debugfs: *mut dentry,
    addrs_in_instantiation: [u64; 2],
}

// Adapter locking functions, exported for shared pin cases
#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_vsc_sdp {
    sdp_type: u8,
    revision: u8,
    length: u8,
    pixelformat: u32,
    colorimetry: u32,
    bpc: i32,
    dynamic_range: u32,
    content_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_encoder_helper_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_drm_fourcc_h_77 {
    cpp: [u8; 4],
    char_per_block: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_as_sdp {
    sdp_type: u8,
    revision: u8,
    length: u8,
    vtotal: i32,
    target_rr: i32,
    duration_incr_ms: i32,
    duration_decr_ms: i32,
    target_rr_divider: bool,
    mode: u32,
    coasting_vtotal: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct backlight_device {}

#[repr(C)]
#[derive(Clone, Copy)]
struct display_timing {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_aux_msg {
    address: u32,
    request: u8,
    reply: u8,
    buffer: *mut (),
    size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_aux_cec {
    lock: mutex,
    adap: *mut cec_adapter,
    connector: *mut drm_connector,
    unregister_work: delayed_work,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_aux {
    name: *const u8,
    ddc: i2c_adapter,
    dev: *mut device,
    drm_dev: *mut drm_device,
    crtc: *mut drm_crtc,
    hw_mutex: mutex,
    crc_work: work_struct,
    crc_count: u8,
    transfer: Option<unsafe extern "C" fn(*mut drm_dp_aux, *mut drm_dp_aux_msg) -> i64>,
    wait_hpd_asserted: Option<unsafe extern "C" fn(*mut drm_dp_aux, u64) -> i32>,
    i2c_nack_count: u32,
    i2c_defer_count: u32,
    cec: drm_dp_aux_cec,
    is_remote: bool,
    powered_down: bool,
    no_zero_sized: bool,
    dpcd_probe_disabled: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_dpcd_ident {
    oui: [u8; 3],
    device_id: [u8; 6],
    hw_rev: u8,
    sw_major_rev: u8,
    sw_minor_rev: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_desc {
    ident: drm_dp_dpcd_ident,
    quirks: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_edp_backlight_info {
    pwmgen_bit_count: u8,
    pwm_freq_pre_divider: u8,
    max: u32,
    __slate_bits_0: __slate_bits::__SlateBits1225U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_phy_test_params {
    link_rate: i32,
    num_lanes: u8,
    phy_pattern: u8,
    hbr2_reset: [u8; 2],
    custom80: [u8; 10],
    enhanced_frame_cap: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_display_mode {
    clock: i32,
    hdisplay: u16,
    hsync_start: u16,
    hsync_end: u16,
    htotal: u16,
    hskew: u16,
    vdisplay: u16,
    vsync_start: u16,
    vsync_end: u16,
    vtotal: u16,
    vscan: u16,
    flags: u32,
    crtc_clock: i32,
    crtc_hdisplay: u16,
    crtc_hblank_start: u16,
    crtc_hblank_end: u16,
    crtc_hsync_start: u16,
    crtc_hsync_end: u16,
    crtc_htotal: u16,
    crtc_hskew: u16,
    crtc_vdisplay: u16,
    crtc_vblank_start: u16,
    crtc_vblank_end: u16,
    crtc_vsync_start: u16,
    crtc_vsync_end: u16,
    crtc_vtotal: u16,
    width_mm: u16,
    height_mm: u16,
    r#type: u8,
    expose_to_userspace: bool,
    head: list_head,
    name: [u8; 32],
    status: i32,
    picture_aspect_ratio: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmsg_dump_detail {
    reason: u32,
    description: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmsg_dumper {
    list: list_head,
    dump: Option<unsafe extern "C" fn(*mut kmsg_dumper, *mut kmsg_dump_detail)>,
    max_reason: u32,
    registered: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_rect {
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
}

impl drm_rect {
    const ZERO: Self = Self {
        x1: 0i32,
        y1: 0i32,
        x2: 0i32,
        y2: 0i32,
    };
}

fn drm_rect_init(r: *mut drm_rect, x: i32, y: i32, width: i32, height: i32) {
    unsafe {
        (*r).x1 = x;
        (*r).y1 = y;
        (*r).x2 = x.wrapping_add(width);
        (*r).y2 = y.wrapping_add(height);
    }
}

fn drm_rect_translate(r: *mut drm_rect, dx: i32, dy: i32) {
    unsafe {
        (*r).x1 = (*r).x1.wrapping_add(dx);
        (*r).y1 = (*r).y1.wrapping_add(dy);
        (*r).x2 = (*r).x2.wrapping_add(dx);
        (*r).y2 = (*r).y2.wrapping_add(dy);
    }
}

fn drm_rect_width(r: *const drm_rect) -> i32 {
    unsafe { (*r).x2.wrapping_sub((*r).x1) }
}

fn drm_rect_height(r: *const drm_rect) -> i32 {
    unsafe { (*r).y2.wrapping_sub((*r).y1) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_plane_state {
    plane: *mut drm_plane,
    crtc: *mut drm_crtc,
    fb: *mut drm_framebuffer,
    fence: *mut dma_fence,
    crtc_x: i32,
    crtc_y: i32,
    crtc_w: u32,
    crtc_h: u32,
    src_x: u32,
    src_y: u32,
    src_h: u32,
    src_w: u32,
    hotspot_x: i32,
    hotspot_y: i32,
    alpha: u16,
    pixel_blend_mode: u16,
    rotation: u32,
    zpos: u32,
    normalized_zpos: u32,
    color_encoding: u32,
    color_range: u32,
    fb_damage_clips: *mut drm_property_blob,
    ignore_damage_clips: bool,
    src: drm_rect,
    dst: drm_rect,
    visible: bool,
    scaling_filter: u32,
    color_pipeline: *mut drm_colorop,
    commit: *mut drm_crtc_commit,
    state: *mut drm_atomic_commit,
    __slate_bits_0: __slate_bits::__SlateBits1234U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_plane_funcs {
    update_plane: Option<unsafe extern "C" fn(*mut drm_plane, *mut drm_crtc, *mut drm_framebuffer, i32, i32, u32, u32, u32, u32, u32, u32, *mut drm_modeset_acquire_ctx) -> i32>,
    disable_plane: Option<unsafe extern "C" fn(*mut drm_plane, *mut drm_modeset_acquire_ctx) -> i32>,
    destroy: Option<unsafe extern "C" fn(*mut drm_plane)>,
    reset: Option<unsafe extern "C" fn(*mut drm_plane)>,
    set_property: Option<unsafe extern "C" fn(*mut drm_plane, *mut drm_property, u64) -> i32>,
    atomic_create_state: Option<unsafe extern "C" fn(*mut drm_plane) -> *mut drm_plane_state>,
    atomic_duplicate_state: Option<unsafe extern "C" fn(*mut drm_plane) -> *mut drm_plane_state>,
    atomic_destroy_state: Option<unsafe extern "C" fn(*mut drm_plane, *mut drm_plane_state)>,
    atomic_set_property: Option<unsafe extern "C" fn(*mut drm_plane, *mut drm_plane_state, *mut drm_property, u64) -> i32>,
    atomic_get_property: Option<unsafe extern "C" fn(*mut drm_plane, *const drm_plane_state, *mut drm_property, *mut u64) -> i32>,
    late_register: Option<unsafe extern "C" fn(*mut drm_plane) -> i32>,
    early_unregister: Option<unsafe extern "C" fn(*mut drm_plane)>,
    atomic_print_state: Option<unsafe extern "C" fn(*mut drm_printer, *const drm_plane_state)>,
    format_mod_supported: Option<unsafe extern "C" fn(*mut drm_plane, u32, u64) -> bool>,
    format_mod_supported_async: Option<unsafe extern "C" fn(*mut drm_plane, u32, u64) -> bool>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_plane {
    dev: *mut drm_device,
    head: list_head,
    name: *mut u8,
    mutex: drm_modeset_lock,
    base: drm_mode_object,
    possible_crtcs: u32,
    format_types: *mut u32,
    format_count: u32,
    format_default: bool,
    modifiers: *mut u64,
    modifier_count: u32,
    crtc: *mut drm_crtc,
    fb: *mut drm_framebuffer,
    old_fb: *mut drm_framebuffer,
    funcs: *const drm_plane_funcs,
    properties: drm_object_properties,
    r#type: u32,
    index: u32,
    helper_private: *const drm_plane_helper_funcs,
    state: *mut drm_plane_state,
    alpha_property: *mut drm_property,
    zpos_property: *mut drm_property,
    rotation_property: *mut drm_property,
    blend_mode_property: *mut drm_property,
    color_encoding_property: *mut drm_property,
    color_range_property: *mut drm_property,
    color_pipeline_property: *mut drm_property,
    scaling_filter_property: *mut drm_property,
    hotspot_x_property: *mut drm_property,
    hotspot_y_property: *mut drm_property,
    kmsg_panic: kmsg_dumper,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_crc_entry {
    has_frame_counter: bool,
    frame: u32,
    crcs: [u32; 10],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_crc {
    lock: spinlock,
    source: *const u8,
    opened: bool,
    overflow: bool,
    entries: *mut drm_crtc_crc_entry,
    head: i32,
    tail: i32,
    values_cnt: u64,
    wq: wait_queue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_i915_gtt_view_types_h_13 {
    __slate_anon_0: __SlateRecord_i915_gtt_view_types_h_15,
    size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i915_gtt_view_types_h_15 {
    width: u16,
    height: u16,
    src_stride: u16,
    dst_stride: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_state {
    crtc: *mut drm_crtc,
    enable: bool,
    active: bool,
    __slate_bits_0: __slate_bits::__SlateBits1245U0,
    no_vblank: bool,
    plane_mask: u32,
    connector_mask: u32,
    encoder_mask: u32,
    adjusted_mode: drm_display_mode,
    mode: drm_display_mode,
    mode_blob: *mut drm_property_blob,
    degamma_lut: *mut drm_property_blob,
    ctm: *mut drm_property_blob,
    gamma_lut: *mut drm_property_blob,
    background_color: u64,
    target_vblank: u32,
    async_flip: bool,
    vrr_enabled: bool,
    self_refresh_active: bool,
    scaling_filter: u32,
    sharpness_strength: u8,
    event: *mut drm_pending_vblank_event,
    commit: *mut drm_crtc_commit,
    state: *mut drm_atomic_commit,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_funcs {
    reset: Option<unsafe extern "C" fn(*mut drm_crtc)>,
    cursor_set: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_file, u32, u32, u32) -> i32>,
    cursor_set2: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_file, u32, u32, u32, i32, i32) -> i32>,
    cursor_move: Option<unsafe extern "C" fn(*mut drm_crtc, i32, i32) -> i32>,
    gamma_set: Option<unsafe extern "C" fn(*mut drm_crtc, *mut u16, *mut u16, *mut u16, u32, *mut drm_modeset_acquire_ctx) -> i32>,
    destroy: Option<unsafe extern "C" fn(*mut drm_crtc)>,
    set_config: Option<unsafe extern "C" fn(*mut drm_mode_set, *mut drm_modeset_acquire_ctx) -> i32>,
    page_flip: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_framebuffer, *mut drm_pending_vblank_event, u32, *mut drm_modeset_acquire_ctx) -> i32>,
    page_flip_target: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_framebuffer, *mut drm_pending_vblank_event, u32, u32, *mut drm_modeset_acquire_ctx) -> i32>,
    set_property: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_property, u64) -> i32>,
    atomic_create_state: Option<unsafe extern "C" fn(*mut drm_crtc) -> *mut drm_crtc_state>,
    atomic_duplicate_state: Option<unsafe extern "C" fn(*mut drm_crtc) -> *mut drm_crtc_state>,
    atomic_destroy_state: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_crtc_state)>,
    atomic_set_property: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_crtc_state, *mut drm_property, u64) -> i32>,
    atomic_get_property: Option<unsafe extern "C" fn(*mut drm_crtc, *const drm_crtc_state, *mut drm_property, *mut u64) -> i32>,
    late_register: Option<unsafe extern "C" fn(*mut drm_crtc) -> i32>,
    early_unregister: Option<unsafe extern "C" fn(*mut drm_crtc)>,
    set_crc_source: Option<unsafe extern "C" fn(*mut drm_crtc, *const u8) -> i32>,
    verify_crc_source: Option<unsafe extern "C" fn(*mut drm_crtc, *const u8, *mut u64) -> i32>,
    get_crc_sources: Option<unsafe extern "C" fn(*mut drm_crtc, *mut u64) -> *const *const u8>,
    atomic_print_state: Option<unsafe extern "C" fn(*mut drm_printer, *const drm_crtc_state)>,
    get_vblank_counter: Option<unsafe extern "C" fn(*mut drm_crtc) -> u32>,
    enable_vblank: Option<unsafe extern "C" fn(*mut drm_crtc) -> i32>,
    disable_vblank: Option<unsafe extern "C" fn(*mut drm_crtc)>,
    get_vblank_timestamp: Option<unsafe extern "C" fn(*mut drm_crtc, *mut i32, *mut i64, bool) -> bool>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc {
    dev: *mut drm_device,
    port: *mut device_node,
    head: list_head,
    name: *mut u8,
    mutex: drm_modeset_lock,
    base: drm_mode_object,
    primary: *mut drm_plane,
    cursor: *mut drm_plane,
    index: u32,
    cursor_x: i32,
    cursor_y: i32,
    enabled: bool,
    mode: drm_display_mode,
    hwmode: drm_display_mode,
    x: i32,
    y: i32,
    funcs: *const drm_crtc_funcs,
    gamma_size: u32,
    gamma_store: *mut u16,
    helper_private: *const drm_crtc_helper_funcs,
    properties: drm_object_properties,
    scaling_filter_property: *mut drm_property,
    sharpness_strength_property: *mut drm_property,
    state: *mut drm_crtc_state,
    commit_list: list_head,
    commit_lock: spinlock,
    debugfs_entry: *mut dentry,
    crc: drm_crtc_crc,
    fence_context: u32,
    fence_lock: spinlock,
    fence_seqno: u64,
    timeline_name: [u8; 32],
    self_refresh_data: *mut drm_self_refresh_data,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_set {
    fb: *mut drm_framebuffer,
    crtc: *mut drm_crtc,
    mode: *mut drm_display_mode,
    x: u32,
    y: u32,
    connectors: *mut *mut drm_connector,
    num_connectors: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_i915_gtt_view_types_h_51 {
    partial: intel_partial_info,
    rotated: intel_rotation_info,
    remapped: intel_remapped_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_bios_encoder_data {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_commit {
    crtc: *mut drm_crtc,
    r#ref: kref,
    flip_done: completion,
    hw_done: completion,
    cleanup_done: completion,
    commit_entry: list_head,
    event: *mut drm_pending_vblank_event,
    abort_completion: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __drm_colorops_state {
    ptr: *mut drm_colorop,
    state: *mut drm_colorop_state,
    old_state: *mut drm_colorop_state,
    new_state: *mut drm_colorop_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dsi_vbt_defs_h_50 {
    __slate_bits_0: __slate_bits::__SlateBits1309U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dsi_vbt_defs_h_84 {
    __slate_bits_0: __slate_bits::__SlateBits1310U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dsi_vbt_defs_h_102 {
    __slate_bits_0: __slate_bits::__SlateBits1311U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dsi_vbt_defs_h_113 {
    __slate_bits_0: __slate_bits::__SlateBits1312U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dsi_vbt_defs_h_122 {
    __slate_bits_0: __slate_bits::__SlateBits1313U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_dsi_vbt_defs_h_140 {
    __slate_bits_0: __slate_bits::__SlateBits1314U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __drm_planes_state {
    ptr: *mut drm_plane,
    state_to_destroy: *mut drm_plane_state,
    old_state: *mut drm_plane_state,
    new_state: *mut drm_plane_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cec_notifier {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_ddi_buf_trans {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dp_link_caps {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dp_link_training {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_global_objs_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_hdcp_shim {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_panic {}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_tc_port {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __drm_crtcs_state {
    ptr: *mut drm_crtc,
    state_to_destroy: *mut drm_crtc_state,
    old_state: *mut drm_crtc_state,
    new_state: *mut drm_crtc_state,
    commit: *mut drm_crtc_commit,
    out_fence_ptr: *mut i32,
    last_vblank_count: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i915_color_plane_view {
    offset: u32,
    x: u32,
    y: u32,
    mapping_stride: u32,
    scanout_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __drm_connnectors_state {
    ptr: *mut drm_connector,
    state_to_destroy: *mut drm_connector_state,
    old_state: *mut drm_connector_state,
    new_state: *mut drm_connector_state,
    out_fence_ptr: *mut i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_intel_display_types_h_145 {
    rotated_view: intel_fb_view,
    remapped_view: intel_fb_view,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dpt {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_private_state_funcs {
    atomic_create_state: Option<unsafe extern "C" fn(*mut drm_private_obj) -> *mut drm_private_state>,
    atomic_duplicate_state: Option<unsafe extern "C" fn(*mut drm_private_obj) -> *mut drm_private_state>,
    atomic_destroy_state: Option<unsafe extern "C" fn(*mut drm_private_obj, *mut drm_private_state)>,
    atomic_print_state: Option<unsafe extern "C" fn(*mut drm_printer, *const drm_private_state)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_private_obj {
    dev: *mut drm_device,
    head: list_head,
    lock: drm_modeset_lock,
    state: *mut drm_private_state,
    funcs: *const drm_private_state_funcs,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_private_state {
    state: *mut drm_atomic_commit,
    obj: *mut drm_private_obj,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_345 {
    max_link_rate: i32,
    rate: i32,
    lanes: i32,
    preemphasis: i32,
    vswing: i32,
    bpp: i32,
    pps: intel_pps_delays,
    drrs_msa_timing_delay: u8,
    low_vswing: bool,
    hobl: bool,
    dsc_disable: bool,
    pipe_joiner_enable: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_360 {
    enable: bool,
    full_link: bool,
    require_aux_wakeup: bool,
    idle_frames: i32,
    tp1_wakeup_time_us: i32,
    tp2_tp3_wakeup_time_us: i32,
    psr2_tp2_tp3_wakeup_time_us: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_370 {
    pwm_freq_hz: u16,
    brightness_precision_bits: u16,
    hdr_dpcd_refresh_timeout: u16,
    present: bool,
    active_low_pwm: bool,
    min_brightness: u8,
    controller: i8,
    r#type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_382 {
    panel_id: u16,
    config: *mut mipi_config,
    pps: *mut mipi_pps_data,
    bl_ports: u16,
    cabc_ports: u16,
    seq_version: u8,
    size: u32,
    data: *mut u8,
    sequence: [*const u8; 12],
    deassert_seq: *mut u8,
    orientation: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_407 {
    present: bool,
    level: u32,
    min: u32,
    max: u32,
    enabled: bool,
    combination_mode: bool,
    active_low_pwm: bool,
    alternate_pwm_increment: bool,
    pwm_level_min: u32,
    pwm_level_max: u32,
    pwm_enabled: bool,
    util_pin_active_low: bool,
    controller: u8,
    pwm: *mut pwm_device,
    pwm_state: pwm_state,
    edp: __SlateRecord_intel_display_types_h_427,
    device: *mut backlight_device,
    funcs: *const intel_panel_bl_funcs,
    pwm_funcs: *const intel_panel_bl_funcs,
    power: Option<unsafe extern "C" fn(*mut intel_connector, bool)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_intel_display_types_h_427 {
    vesa: __SlateRecord_intel_display_types_h_428,
    intel_cap: __SlateRecord_intel_display_types_h_432,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_428 {
    info: drm_edp_backlight_info,
    luminance_control_support: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_432 {
    sdr_uses_aux: bool,
    supports_2084_decode: bool,
    supports_2020_gamut: bool,
    supports_segmented_backlight: bool,
    supports_sdp_colorimetry: bool,
    supports_tone_mapping: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __drm_private_objs_state {
    ptr: *mut drm_private_obj,
    state_to_destroy: *mut drm_private_state,
    old_state: *mut drm_private_state,
    new_state: *mut drm_private_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_559 {
    dsc_decompression_aux: *mut drm_dp_aux,
    dsc_dpcd: [u8; 16],
    fec_capability: u8,
    __slate_bits_0: __slate_bits::__SlateBits1345U0,
    dsc_branch_caps: __SlateRecord_intel_display_types_h_568,
    panel_replay_caps: __SlateRecord_intel_display_types_h_576,
    psr_caps: __SlateRecord_intel_display_types_h_588,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_568 {
    overall_throughput: __SlateRecord_intel_display_types_h_569,
    max_line_width: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_569 {
    rgb_yuv444: i32,
    yuv422_420: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_576 {
    dpcd: [u8; 7],
    support: bool,
    su_support: bool,
    dsc_support: u32,
    su_w_granularity: u16,
    su_y_granularity: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_588 {
    dpcd: [u8; 2],
    intel_wa_dpcd: u8,
    support: bool,
    su_support: bool,
    su_w_granularity: u16,
    su_y_granularity: u16,
    sync_latency: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_602 {
    port: *mut drm_dp_mst_port,
    dp: *mut intel_dp,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_atomic_commit {
    r#ref: kref,
    dev: *mut drm_device,
    __slate_bits_0: __slate_bits::__SlateBits479U0,
    colorops: *mut __drm_colorops_state,
    planes: *mut __drm_planes_state,
    crtcs: *mut __drm_crtcs_state,
    num_connector: i32,
    connectors: *mut __drm_connnectors_state,
    num_private_objs: i32,
    private_objs: *mut __drm_private_objs_state,
    acquire_ctx: *mut drm_modeset_acquire_ctx,
    fake_commit: *mut drm_crtc_commit,
    commit_work: work_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_607 {
    force_bpp_x16: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_mst_port {
    topology_kref: kref,
    malloc_kref: kref,
    port_num: u8,
    input: bool,
    mcs: bool,
    ddps: bool,
    pdt: u8,
    ldps: bool,
    dpcd_rev: u8,
    num_sdp_streams: u8,
    num_sdp_stream_sinks: u8,
    full_pbn: u16,
    next: list_head,
    mstb: *mut drm_dp_mst_branch,
    aux: drm_dp_aux,
    passthrough_aux: *mut drm_dp_aux,
    parent: *mut drm_dp_mst_branch,
    connector: *mut drm_connector,
    mgr: *mut drm_dp_mst_topology_mgr,
    cached_edid: *const drm_edid,
    fec_capable: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dp_tunnel_inherited_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_675 {
    crtc: *mut drm_crtc,
    fb: *mut drm_framebuffer,
    alpha: u16,
    pixel_blend_mode: u16,
    rotation: u32,
    color_encoding: u32,
    color_range: u32,
    scaling_filter: u32,
    ctm: *mut drm_property_blob,
    degamma_lut: *mut drm_property_blob,
    gamma_lut: *mut drm_property_blob,
    lut_3d: *mut drm_property_blob,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_sideband_msg_hdr {
    lct: u8,
    lcr: u8,
    rad: [u8; 8],
    broadcast: bool,
    path_msg: bool,
    msg_len: u8,
    somt: bool,
    eomt: bool,
    seqno: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_sideband_msg_rx {
    chunk: [u8; 48],
    msg: [u8; 256],
    curchunk_len: u8,
    curchunk_idx: u8,
    curchunk_hdrlen: u8,
    curlen: u8,
    have_somt: bool,
    have_eomt: bool,
    initial_hdr: drm_dp_sideband_msg_hdr,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_mst_branch {
    topology_kref: kref,
    malloc_kref: kref,
    destroy_next: list_head,
    rad: [u8; 8],
    lct: u8,
    num_ports: i32,
    ports: list_head,
    port_parent: *mut drm_dp_mst_port,
    mgr: *mut drm_dp_mst_topology_mgr,
    link_address_sent: bool,
    guid: __SlateRecord_uuid_h_15,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_mst_topology_cbs {
    add_connector: Option<unsafe extern "C" fn(*mut drm_dp_mst_topology_mgr, *mut drm_dp_mst_port, *const u8) -> *mut drm_connector>,
    poll_hpd_irq: Option<unsafe extern "C" fn(*mut drm_dp_mst_topology_mgr)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_mst_topology_mgr {
    base: drm_private_obj,
    dev: *mut drm_device,
    cbs: *const drm_dp_mst_topology_cbs,
    max_dpcd_transaction_bytes: i32,
    aux: *mut drm_dp_aux,
    max_payloads: i32,
    conn_base_id: i32,
    up_req_recv: drm_dp_sideband_msg_rx,
    down_rep_recv: drm_dp_sideband_msg_rx,
    lock: mutex,
    probe_lock: mutex,
    __slate_bits_0: __slate_bits::__SlateBits1257U0,
    payload_count: u8,
    next_start_slot: u8,
    mst_primary: *mut drm_dp_mst_branch,
    dpcd: [u8; 15],
    sink_count: u8,
    funcs: *const drm_private_state_funcs,
    qlock: mutex,
    tx_msg_downq: list_head,
    tx_waitq: wait_queue_head,
    work: work_struct,
    tx_work: work_struct,
    destroy_port_list: list_head,
    destroy_branch_device_list: list_head,
    delayed_destroy_lock: mutex,
    delayed_destroy_wq: *mut workqueue_struct,
    delayed_destroy_work: work_struct,
    up_req_list: list_head,
    up_req_lock: mutex,
    up_req_work: work_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dp_tunnel_ref {
    tunnel: *mut drm_dp_tunnel,
    tracker: *mut ref_tracker,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_853 {
    wm0: skl_wm_level,
    trans_wm: skl_wm_level,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dsc_rc_range_parameters {
    range_min_qp: u8,
    range_max_qp: u8,
    range_bpg_offset: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_dsc_config {
    line_buf_depth: u8,
    bits_per_component: u8,
    convert_rgb: bool,
    slice_count: u8,
    slice_width: u16,
    slice_height: u16,
    simple_422: bool,
    pic_width: u16,
    pic_height: u16,
    rc_tgt_offset_high: u8,
    rc_tgt_offset_low: u8,
    bits_per_pixel: u16,
    rc_edge_factor: u8,
    rc_quant_incr_limit1: u8,
    rc_quant_incr_limit0: u8,
    initial_xmit_delay: u16,
    initial_dec_delay: u16,
    block_pred_enable: bool,
    first_line_bpg_offset: u8,
    initial_offset: u16,
    rc_buf_thresh: [u16; 14],
    rc_range_params: [drm_dsc_rc_range_parameters; 15],
    rc_model_size: u16,
    flatness_min_qp: u8,
    flatness_max_qp: u8,
    initial_scale_value: u8,
    scale_decrement_interval: u16,
    scale_increment_interval: u16,
    nfl_bpg_offset: u16,
    slice_bpg_offset: u16,
    final_offset: u16,
    vbr_enable: bool,
    mux_word_size: u8,
    slice_chunk_size: u16,
    rc_bits: u16,
    dsc_version_minor: u8,
    dsc_version_major: u8,
    native_422: bool,
    native_420: bool,
    second_line_bpg_offset: u8,
    nsl_bpg_offset: u16,
    second_line_offset_adj: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_colorop_state {
    colorop: *mut drm_colorop,
    bypass: bool,
    curve_1d_type: u32,
    multiplier: u64,
    data: *mut drm_property_blob,
    lut1d_interpolation: u32,
    lut3d_interpolation: u32,
    state: *mut drm_atomic_commit,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_colorop_funcs {
    destroy: Option<unsafe extern "C" fn(*mut drm_colorop)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_colorop {
    dev: *mut drm_device,
    head: list_head,
    index: u32,
    base: drm_mode_object,
    plane: *mut drm_plane,
    state: *mut drm_colorop_state,
    properties: drm_object_properties,
    r#type: u32,
    next: *mut drm_colorop,
    type_property: *mut drm_property,
    bypass_property: *mut drm_property,
    size: u32,
    lut1d_interpolation_property: *mut drm_property,
    curve_1d_type_property: *mut drm_property,
    multiplier_property: *mut drm_property,
    size_property: *mut drm_property,
    lut3d_interpolation_property: *mut drm_property,
    data_property: *mut drm_property,
    next_property: *mut drm_property,
    funcs: *const drm_colorop_funcs,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_intel_display_types_h_899 {
    ilk: __SlateRecord_intel_display_types_h_922,
    skl: __SlateRecord_intel_display_types_h_927,
    vlv: __SlateRecord_intel_display_types_h_948,
    g4x: __SlateRecord_intel_display_types_h_955,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_922 {
    intermediate: intel_pipe_wm,
    optimal: intel_pipe_wm,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_927 {
    raw: skl_pipe_wm,
    optimal: skl_pipe_wm,
    ddb: skl_ddb_entry,
    plane_ddb: [skl_ddb_entry; 8],
    plane_ddb_y: [skl_ddb_entry; 8],
    plane_min_ddb: [u16; 8],
    plane_interim_ddb: [u16; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_948 {
    raw: [g4x_pipe_wm; 3],
    intermediate: vlv_wm_state,
    optimal: vlv_wm_state,
    fifo_state: vlv_fifo_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_955 {
    raw: [g4x_pipe_wm; 3],
    intermediate: g4x_wm_state,
    optimal: g4x_wm_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_encoder_funcs {
    reset: Option<unsafe extern "C" fn(*mut drm_encoder)>,
    destroy: Option<unsafe extern "C" fn(*mut drm_encoder)>,
    late_register: Option<unsafe extern "C" fn(*mut drm_encoder) -> i32>,
    early_unregister: Option<unsafe extern "C" fn(*mut drm_encoder)>,
    debugfs_init: Option<unsafe extern "C" fn(*mut drm_encoder, *mut dentry)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_encoder {
    dev: *mut drm_device,
    head: list_head,
    base: drm_mode_object,
    name: *mut u8,
    encoder_type: i32,
    index: u32,
    possible_crtcs: u32,
    possible_clones: u32,
    crtc: *mut drm_crtc,
    bridge_chain: list_head,
    bridge_chain_mutex: mutex,
    funcs: *const drm_encoder_funcs,
    helper_private: *const drm_encoder_helper_funcs,
    debugfs_entry: *mut dentry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_format_info {
    format: u32,
    depth: u8,
    num_planes: u8,
    __slate_anon_3: __SlateRecord_drm_fourcc_h_77,
    block_w: [u8; 4],
    block_h: [u8; 4],
    hsub: u8,
    vsub: u8,
    has_alpha: bool,
    is_yuv: bool,
    is_color_indexed: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1036 {
    active: bool,
    enable: bool,
    degamma_lut: *mut drm_property_blob,
    gamma_lut: *mut drm_property_blob,
    ctm: *mut drm_property_blob,
    mode: drm_display_mode,
    pipe_mode: drm_display_mode,
    adjusted_mode: drm_display_mode,
    background_color: u32,
    scaling_filter: u32,
    sharpness_strength: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct icl_port_dpll {
    pll: *mut intel_dpll,
    hw_state: intel_dpll_hw_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1171 {
    ctrl: u32,
    div: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1230 {
    control: u32,
    pgm_ratios: u32,
    lvds_border_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1237 {
    casf: intel_casf,
    dst: drm_rect,
    enabled: bool,
    force_thru: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_intel_display_types_h_1277 {
    csc_mode: u32,
    cgm_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1303 {
    enable: u32,
    gcp: u32,
    avi: hdmi_infoframe,
    spd: hdmi_infoframe,
    hdmi: hdmi_infoframe,
    drm: hdmi_infoframe,
    vsc: drm_dp_vsc_sdp,
    as_sdp: drm_dp_as_sdp,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1347 {
    compression_enabled_on_link: bool,
    compression_enable: bool,
    slice_config: intel_dsc_slice_config,
    compressed_bpp_x16: u16,
    config: drm_dsc_config,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dsc_slice_config {
    pipes_per_line: i32,
    streams_per_pipe: i32,
    slices_per_stream: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1401 {
    enable: bool,
    in_range: bool,
    pipeline_full: u8,
    flipline: u16,
    vmin: u16,
    vmax: u16,
    guardband: u16,
    vsync_end: u32,
    vsync_start: u32,
    dc_balance: __SlateRecord_intel_display_types_h_1406,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1406 {
    enable: bool,
    vmin: u16,
    vmax: u16,
    guardband: u16,
    slope: u16,
    max_increase: u16,
    max_decrease: u16,
    vblank_target: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1416 {
    enable: bool,
    cmrr_n: u64,
    cmrr_m: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1422 {
    enable: bool,
    link_count: u8,
    pixel_overlap: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1437 {
    io_wake_lines: u8,
    fast_wake_lines: u8,
    check_entry_lines: u8,
    aux_less_wake_lines: u8,
    silence_period_sym_clocks: u8,
    lfps_half_cycle_num_of_syms: u8,
}

fn drm_format_info_plane_height(
    info: *const drm_format_info,
    height: i32,
    plane: i32,
) -> i32 {
    if ::slate_support::opaque_is_null(info)
        || plane >= unsafe { (*info).num_planes as i32 } {
        return 0;
    }
    if plane == 0 {
        return height;
    }
    height.wrapping_add(unsafe { (*info).vsub as i32 }).wrapping_sub(1)
        / unsafe { (*info).vsub as i32 }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_framebuffer_funcs {
    destroy: Option<unsafe extern "C" fn(*mut drm_framebuffer)>,
    create_handle: Option<unsafe extern "C" fn(*mut drm_framebuffer, *mut drm_file, *mut u32) -> i32>,
    dirty: Option<unsafe extern "C" fn(*mut drm_framebuffer, *mut drm_file, u32, u32, *mut drm_clip_rect, u32) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1535 {
    active: __SlateRecord_intel_display_types_h_1537,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_intel_display_types_h_1537 {
    ilk: intel_pipe_wm,
    vlv: vlv_wm_state,
    g4x: g4x_wm_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1544 {
    mutex: mutex,
    work: delayed_work,
    refresh_rate: u32,
    frontbuffer_bits: u32,
    busy_frontbuffer_bits: u32,
    cpu_transcoder: i32,
    m_n: intel_link_m_n,
    m2_n2: intel_link_m_n,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1554 {
    flip_count: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1560 {
    start_vbl_count: u32,
    start_vbl_time: i64,
    min_vbl: i32,
    max_vbl: i32,
    scanline_start: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1588 {
    enabled: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_framebuffer {
    dev: *mut drm_device,
    head: list_head,
    base: drm_mode_object,
    comm: [u8; 16],
    format: *const drm_format_info,
    funcs: *const drm_framebuffer_funcs,
    pitches: [u32; 4],
    offsets: [u32; 4],
    modifier: u64,
    width: u32,
    height: u32,
    flags: i32,
    internal_flags: u32,
    filp_head: list_head,
    obj: [*mut drm_gem_object; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1606 {
    base: u32,
    cntl: u32,
    size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_panel_funcs {
    prepare: Option<unsafe extern "C" fn(*mut drm_panel) -> i32>,
    enable: Option<unsafe extern "C" fn(*mut drm_panel) -> i32>,
    disable: Option<unsafe extern "C" fn(*mut drm_panel) -> i32>,
    unprepare: Option<unsafe extern "C" fn(*mut drm_panel) -> i32>,
    get_modes: Option<unsafe extern "C" fn(*mut drm_panel, *mut drm_connector) -> i32>,
    get_orientation: Option<unsafe extern "C" fn(*mut drm_panel) -> i32>,
    get_timings: Option<unsafe extern "C" fn(*mut drm_panel, u32, *mut display_timing) -> i32>,
    debugfs_init: Option<unsafe extern "C" fn(*mut drm_panel, *mut dentry)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1683 {
    r#type: u32,
    max_tmds_clock: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_panel {
    dev: *mut device,
    backlight: *mut backlight_device,
    funcs: *const drm_panel_funcs,
    connector_type: i32,
    list: list_head,
    followers: list_head,
    follower_lock: mutex,
    prepare_prev_first: bool,
    prepared: bool,
    enabled: bool,
    container: *mut (),
    refcount: kref,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_vblank_work {
    base: kthread_work,
    vblank: *mut drm_vblank_crtc,
    count: u64,
    cancelling: i32,
    node: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_cert_rx {
    receiver_id: [u8; 5],
    kpub_rx: [u8; 131],
    reserved: [u8; 2],
    dcp_signature: [u8; 384],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_streamid_type {
    stream_id: u8,
    stream_type: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_tx_caps {
    version: u8,
    tx_cap_mask: [u8; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_intel_display_types_h_1728 {
    vlv_pps_pipe: i32,
    pps_idx: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_ake_init {
    msg_id: u8,
    r_tx: [u8; 8],
    tx_caps: hdcp2_tx_caps,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1848 {
    active: bool,
    mst_probed_lane_count: i32,
    mst_probed_rate: i32,
    training: *mut intel_dp_link_training,
    caps: *mut intel_dp_link_caps,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1885 {
    stream_encoders: [*mut intel_dp_mst_encoder; 4],
    mgr: drm_dp_mst_topology_mgr,
    active_streams: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1919 {
    min_tmds_clock: i32,
    max_tmds_clock: i32,
    max_dotclock: i32,
    pcon_max_frl_bw: i32,
    max_bpc: u8,
    ycbcr_444_to_420: bool,
    ycbcr420_passthrough: bool,
    rgb_to_ycbcr: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1953 {
    transcoder: i32,
    lock: mutex,
    lobf_disable_debug: bool,
    sink_alpm_error: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_1963 {
    mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_ake_send_cert {
    msg_id: u8,
    cert_rx: hdcp2_cert_rx,
    r_rx: [u8; 8],
    rx_caps: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_display_types_h_2000 {
    mutex: mutex,
    num_streams: u32,
    auth_status: bool,
    port_data: hdcp_port_data,
    mst_type1_capable: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_ake_no_stored_km {
    msg_id: u8,
    e_kpub_km: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_216 {
    from: u8,
    until: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_230 {
    __slate_bits_0: __slate_bits::__SlateBits1425U0,
    __slate_bits_1: __slate_bits::__SlateBits1425U1,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_263 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_271 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_280 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_292 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_309 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_317 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_326 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_334 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_342 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_365 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_594 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_604 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_ake_send_hprime {
    msg_id: u8,
    h_prime: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_1516 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_1541 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_1903 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_intel_fb_c_1914 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_ake_send_pairing_info {
    msg_id: u8,
    e_kh_km: [u8; 16],
}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const REFCOUNT_SUB_UAF: u32 = 3;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const DMA_RESV_USAGE_WRITE: u32 = 1;

const DMA_RESV_USAGE_READ: u32 = 2;

const HRTIMER_MODE_ABS: u32 = 0;

const DRM_UT_DRIVER: u32 = 1;

const DRM_UT_KMS: u32 = 2;

const PLANE_CURSOR: u32 = 7;

const ORIGIN_DIRTYFB: u32 = 3;

const I915_GTT_VIEW_NORMAL: u32 = 0;

const I915_GTT_VIEW_ROTATED: u32 = 24;

const I915_GTT_VIEW_REMAPPED: u32 = 52;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits607U0 {
        #[bits(1)]
        pub for_kupdate: u32,
        #[bits(1)]
        pub for_background: u32,
        #[bits(1)]
        pub tagged_writepages: u32,
        #[bits(1)]
        pub range_cyclic: u32,
        #[bits(1)]
        pub for_sync: u32,
        #[bits(1)]
        pub unpinned_netfs_wb: u32,
        #[bits(1)]
        pub no_cgroup_owner: u32,
        #[bits(1, access = na)]
        pub __slate_pad_7: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits463U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits296U0 {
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
    pub struct __SlateBits73U0 {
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
    pub struct __SlateBits73U1 {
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
    pub struct __SlateBits693U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits1175U0 {
        #[bits(1)]
        pub early_init: bool,
        #[bits(1)]
        pub implicit_on_dfl: bool,
        #[bits(1)]
        pub threaded: bool,
        #[bits(5, access = na)]
        pub __slate_pad_3: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits299U0 {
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
    pub struct __SlateBits73U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits105U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits124U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits719U0 {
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
    pub struct __SlateBits716U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits719U1 {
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
    pub struct __SlateBits719U2 {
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
    pub struct __SlateBits719U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits643U0 {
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
    pub struct __SlateBits104U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits430U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits1425U0 {
        #[bits(3)]
        pub cc_planes: u8,
        #[bits(4)]
        pub packed_aux_planes: u8,
        #[bits(1, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits1425U1 {
        #[bits(4)]
        pub planar_aux_planes: u8,
        #[bits(4, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits479U0 {
        #[bits(1)]
        pub allow_modeset: bool,
        #[bits(1)]
        pub legacy_cursor_update: bool,
        #[bits(1)]
        pub async_update: bool,
        #[bits(1)]
        pub duplicated: bool,
        #[bits(1)]
        pub checked: bool,
        #[bits(1)]
        pub plane_color_pipeline: bool,
        #[bits(2, access = na)]
        pub __slate_pad_6: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits1245U0 {
        #[bits(1)]
        pub planes_changed: bool,
        #[bits(1)]
        pub mode_changed: bool,
        #[bits(1)]
        pub active_changed: bool,
        #[bits(1)]
        pub connectors_changed: bool,
        #[bits(1)]
        pub zpos_changed: bool,
        #[bits(1)]
        pub color_mgmt_changed: bool,
        #[bits(2, access = na)]
        pub __slate_pad_6: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits1234U0 {
        #[bits(1)]
        pub color_mgmt_changed: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u32, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits750U0 {
        #[bits(18)]
        pub lineno: u32,
        #[bits(6)]
        pub class_id: u32,
        #[bits(8)]
        pub flags: u32,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits987U0 {
        pub bytes: [u8; 9],
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits990U0 {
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
    pub struct __SlateBits1225U0 {
        #[bits(1)]
        pub lsb_reg_used: bool,
        #[bits(1)]
        pub aux_enable: bool,
        #[bits(1)]
        pub aux_set: bool,
        #[bits(1)]
        pub luminance_set: bool,
        #[bits(4, access = na)]
        pub __slate_pad_4: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits1334U0 {
        #[bits(1)]
        pub lvds_dither: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits1309U0 {
        pub bytes: [u8; 4],
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits1310U0 {
        pub bytes: [u8; 2],
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits1311U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits1312U0 {
        #[bits(2)]
        pub byte_clk_sel: u8,
        #[bits(6)]
        pub rsvd6: u8,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits1313U0 {
        pub bytes: [u8; 2],
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits1314U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits1345U0 {
        #[bits(1)]
        pub dsc_hblank_expansion_quirk: u8,
        #[bits(1)]
        pub dsc_throughput_quirk: u8,
        #[bits(1)]
        pub dsc_decompression_enabled: u8,
        #[bits(5, access = na)]
        pub __slate_pad_3: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits1257U0 {
        #[bits(1)]
        pub mst_state: bool,
        #[bits(1)]
        pub payload_id_table_cleared: bool,
        #[bits(1)]
        pub reset_rx_state: bool,
        #[bits(5, access = na)]
        pub __slate_pad_3: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits1351U0 {
        #[bits(1)]
        pub tunnel_suspended: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits1065U0 {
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
    #[derive(Clone, Copy)]
    pub struct __SlateBits1295U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits460U0 {
        #[bits(1)]
        pub is_added: u32,
        #[bits(1)]
        pub unsafe_warn: u32,
        #[bits(1)]
        pub flit_mode: u32,
        #[bits(5, access = na)]
        pub __slate_pad_3: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits806U0 {
        #[bits(1)]
        pub per_func_slot: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits483U0 {
        #[bits(3)]
        pub pcie_mpss: u8,
        #[bits(5, access = na)]
        pub __slate_pad_1: u8,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits483U1 {
        pub bytes: [u8; 3],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits483U2 {
        #[bits(1)]
        pub aspm_l0s_support: u32,
        #[bits(1)]
        pub aspm_l1_support: u32,
        #[bits(1)]
        pub ltr_path: u32,
        #[bits(1)]
        pub pasid_no_tlp: u32,
        #[bits(3)]
        pub eetlp_prefix_max: u32,
        #[bits(1, access = na)]
        pub __slate_pad_5: u8,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits483U3 {
        pub bytes: [u8; 6],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits483U4 {
        #[bits(1)]
        pub pasid_required: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits105U0 {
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

impl __slate_bits::__SlateBits104U0 {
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

impl __slate_bits::__SlateBits987U0 {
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

impl __slate_bits::__SlateBits1309U0 {
    const fn __get_enable_dithering(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 1) as u32
    }
    const fn __set_enable_dithering(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 1, value as u128)
    }
    const fn __get_rsvd1(&self) -> u32 {
        bitint::load_bits(&self.bytes, 1, 1) as u32
    }
    const fn __set_rsvd1(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 1, 1, value as u128)
    }
    const fn __get_is_bridge(&self) -> u32 {
        bitint::load_bits(&self.bytes, 2, 1) as u32
    }
    const fn __set_is_bridge(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 2, 1, value as u128)
    }
    const fn __get_panel_arch_type(&self) -> u32 {
        bitint::load_bits(&self.bytes, 3, 2) as u32
    }
    const fn __set_panel_arch_type(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 3, 2, value as u128)
    }
    const fn __get_is_cmd_mode(&self) -> u32 {
        bitint::load_bits(&self.bytes, 5, 1) as u32
    }
    const fn __set_is_cmd_mode(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 5, 1, value as u128)
    }
    const fn __get_video_transfer_mode(&self) -> u32 {
        bitint::load_bits(&self.bytes, 6, 2) as u32
    }
    const fn __set_video_transfer_mode(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 6, 2, value as u128)
    }
    const fn __get_cabc_supported(&self) -> u32 {
        bitint::load_bits(&self.bytes, 8, 1) as u32
    }
    const fn __set_cabc_supported(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 8, 1, value as u128)
    }
    const fn __get_pwm_blc(&self) -> u32 {
        bitint::load_bits(&self.bytes, 9, 1) as u32
    }
    const fn __set_pwm_blc(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 9, 1, value as u128)
    }
    const fn __get_videomode_color_format(&self) -> u32 {
        bitint::load_bits(&self.bytes, 10, 4) as u32
    }
    const fn __set_videomode_color_format(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 10, 4, value as u128)
    }
    const fn __get_rotation(&self) -> u32 {
        bitint::load_bits(&self.bytes, 14, 2) as u32
    }
    const fn __set_rotation(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 14, 2, value as u128)
    }
    const fn __get_bta_disable(&self) -> u32 {
        bitint::load_bits(&self.bytes, 16, 1) as u32
    }
    const fn __set_bta_disable(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 16, 1, value as u128)
    }
    const fn __get_rsvd2(&self) -> u32 {
        bitint::load_bits(&self.bytes, 17, 15) as u32
    }
    const fn __set_rsvd2(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 17, 15, value as u128)
    }
}

impl __slate_bits::__SlateBits1310U0 {
    const fn __get_dual_link(&self) -> u16 {
        bitint::load_bits(&self.bytes, 0, 2) as u16
    }
    const fn __set_dual_link(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 0, 2, value as u128)
    }
    const fn __get_lane_cnt(&self) -> u16 {
        bitint::load_bits(&self.bytes, 2, 2) as u16
    }
    const fn __set_lane_cnt(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 2, 2, value as u128)
    }
    const fn __get_pixel_overlap(&self) -> u16 {
        bitint::load_bits(&self.bytes, 4, 3) as u16
    }
    const fn __set_pixel_overlap(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 4, 3, value as u128)
    }
    const fn __get_rgb_flip(&self) -> u16 {
        bitint::load_bits(&self.bytes, 7, 1) as u16
    }
    const fn __set_rgb_flip(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 7, 1, value as u128)
    }
    const fn __get_dl_dcs_cabc_ports(&self) -> u16 {
        bitint::load_bits(&self.bytes, 8, 2) as u16
    }
    const fn __set_dl_dcs_cabc_ports(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 8, 2, value as u128)
    }
    const fn __get_dl_dcs_backlight_ports(&self) -> u16 {
        bitint::load_bits(&self.bytes, 10, 2) as u16
    }
    const fn __set_dl_dcs_backlight_ports(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 10, 2, value as u128)
    }
    const fn __get_port_sync(&self) -> u16 {
        bitint::load_bits(&self.bytes, 12, 1) as u16
    }
    const fn __set_port_sync(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 12, 1, value as u128)
    }
    const fn __get_rsvd3(&self) -> u16 {
        bitint::load_bits(&self.bytes, 13, 3) as u16
    }
    const fn __set_rsvd3(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 13, 3, value as u128)
    }
}

impl __slate_bits::__SlateBits1311U0 {
    const fn __get_dsi_usage(&self) -> u16 {
        bitint::load_bits(&self.bytes, 0, 1) as u16
    }
    const fn __set_dsi_usage(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 0, 1, value as u128)
    }
    const fn __get_rsvd4(&self) -> u16 {
        bitint::load_bits(&self.bytes, 1, 15) as u16
    }
    const fn __set_rsvd4(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 1, 15, value as u128)
    }
}

impl __slate_bits::__SlateBits1313U0 {
    const fn __get_dphy_param_valid(&self) -> u16 {
        bitint::load_bits(&self.bytes, 0, 1) as u16
    }
    const fn __set_dphy_param_valid(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 0, 1, value as u128)
    }
    const fn __get_eot_pkt_disabled(&self) -> u16 {
        bitint::load_bits(&self.bytes, 1, 1) as u16
    }
    const fn __set_eot_pkt_disabled(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 1, 1, value as u128)
    }
    const fn __get_enable_clk_stop(&self) -> u16 {
        bitint::load_bits(&self.bytes, 2, 1) as u16
    }
    const fn __set_enable_clk_stop(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 2, 1, value as u128)
    }
    const fn __get_blanking_packets_during_bllp(&self) -> u16 {
        bitint::load_bits(&self.bytes, 3, 1) as u16
    }
    const fn __set_blanking_packets_during_bllp(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 3, 1, value as u128)
    }
    const fn __get_lp_clock_during_lpm(&self) -> u16 {
        bitint::load_bits(&self.bytes, 4, 1) as u16
    }
    const fn __set_lp_clock_during_lpm(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 4, 1, value as u128)
    }
    const fn __get_rsvd7(&self) -> u16 {
        bitint::load_bits(&self.bytes, 5, 11) as u16
    }
    const fn __set_rsvd7(&mut self, value: u16) {
        bitint::store_bits(&mut self.bytes, 5, 11, value as u128)
    }
}

impl __slate_bits::__SlateBits1314U0 {
    const fn __get_prepare_cnt(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 6) as u32
    }
    const fn __set_prepare_cnt(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 6, value as u128)
    }
    const fn __get_rsvd8(&self) -> u32 {
        bitint::load_bits(&self.bytes, 6, 2) as u32
    }
    const fn __set_rsvd8(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 6, 2, value as u128)
    }
    const fn __get_clk_zero_cnt(&self) -> u32 {
        bitint::load_bits(&self.bytes, 8, 8) as u32
    }
    const fn __set_clk_zero_cnt(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 8, 8, value as u128)
    }
    const fn __get_trail_cnt(&self) -> u32 {
        bitint::load_bits(&self.bytes, 16, 5) as u32
    }
    const fn __set_trail_cnt(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 16, 5, value as u128)
    }
    const fn __get_rsvd9(&self) -> u32 {
        bitint::load_bits(&self.bytes, 21, 3) as u32
    }
    const fn __set_rsvd9(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 21, 3, value as u128)
    }
    const fn __get_exit_zero_cnt(&self) -> u32 {
        bitint::load_bits(&self.bytes, 24, 6) as u32
    }
    const fn __set_exit_zero_cnt(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 24, 6, value as u128)
    }
    const fn __get_rsvd10(&self) -> u32 {
        bitint::load_bits(&self.bytes, 30, 2) as u32
    }
    const fn __set_rsvd10(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 30, 2, value as u128)
    }
}

impl __slate_bits::__SlateBits1295U0 {
    const fn __get_offset(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 31) as u32
    }
    const fn __set_offset(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 31, value as u128)
    }
    const fn __get_linear(&self) -> u32 {
        bitint::load_bits(&self.bytes, 31, 1) as u32
    }
    const fn __set_linear(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 31, 1, value as u128)
    }
}

impl __slate_bits::__SlateBits483U1 {
    const fn __get_pme_support(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 5) as u32
    }
    const fn __set_pme_support(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 5, value as u128)
    }
    const fn __get_pme_poll(&self) -> u32 {
        bitint::load_bits(&self.bytes, 5, 1) as u32
    }
    const fn __set_pme_poll(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 5, 1, value as u128)
    }
    const fn __get_pinned(&self) -> u32 {
        bitint::load_bits(&self.bytes, 6, 1) as u32
    }
    const fn __set_pinned(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 6, 1, value as u128)
    }
    const fn __get_config_rrs_sv(&self) -> u32 {
        bitint::load_bits(&self.bytes, 7, 1) as u32
    }
    const fn __set_config_rrs_sv(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 7, 1, value as u128)
    }
    const fn __get_imm_ready(&self) -> u32 {
        bitint::load_bits(&self.bytes, 8, 1) as u32
    }
    const fn __set_imm_ready(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 8, 1, value as u128)
    }
    const fn __get_d1_support(&self) -> u32 {
        bitint::load_bits(&self.bytes, 9, 1) as u32
    }
    const fn __set_d1_support(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 9, 1, value as u128)
    }
    const fn __get_d2_support(&self) -> u32 {
        bitint::load_bits(&self.bytes, 10, 1) as u32
    }
    const fn __set_d2_support(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 10, 1, value as u128)
    }
    const fn __get_no_d1d2(&self) -> u32 {
        bitint::load_bits(&self.bytes, 11, 1) as u32
    }
    const fn __set_no_d1d2(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 11, 1, value as u128)
    }
    const fn __get_no_d3cold(&self) -> u32 {
        bitint::load_bits(&self.bytes, 12, 1) as u32
    }
    const fn __set_no_d3cold(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 12, 1, value as u128)
    }
    const fn __get_bridge_d3(&self) -> u32 {
        bitint::load_bits(&self.bytes, 13, 1) as u32
    }
    const fn __set_bridge_d3(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 13, 1, value as u128)
    }
    const fn __get_d3cold_allowed(&self) -> u32 {
        bitint::load_bits(&self.bytes, 14, 1) as u32
    }
    const fn __set_d3cold_allowed(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 14, 1, value as u128)
    }
    const fn __get_mmio_always_on(&self) -> u32 {
        bitint::load_bits(&self.bytes, 15, 1) as u32
    }
    const fn __set_mmio_always_on(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 15, 1, value as u128)
    }
    const fn __get_wakeup_prepared(&self) -> u32 {
        bitint::load_bits(&self.bytes, 16, 1) as u32
    }
    const fn __set_wakeup_prepared(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 16, 1, value as u128)
    }
    const fn __get_skip_bus_pm(&self) -> u32 {
        bitint::load_bits(&self.bytes, 17, 1) as u32
    }
    const fn __set_skip_bus_pm(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 17, 1, value as u128)
    }
    const fn __get_ignore_hotplug(&self) -> u32 {
        bitint::load_bits(&self.bytes, 18, 1) as u32
    }
    const fn __set_ignore_hotplug(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 18, 1, value as u128)
    }
    const fn __get_hotplug_user_indicators(&self) -> u32 {
        bitint::load_bits(&self.bytes, 19, 1) as u32
    }
    const fn __set_hotplug_user_indicators(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 19, 1, value as u128)
    }
    const fn __get_clear_retrain_link(&self) -> u32 {
        bitint::load_bits(&self.bytes, 20, 1) as u32
    }
    const fn __set_clear_retrain_link(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 20, 1, value as u128)
    }
    const fn __get_no_bw_notif(&self) -> u32 {
        bitint::load_bits(&self.bytes, 21, 1) as u32
    }
    const fn __set_no_bw_notif(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 21, 1, value as u128)
    }
}

impl __slate_bits::__SlateBits483U3 {
    const fn __get_transparent(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 1) as u32
    }
    const fn __set_transparent(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 1, value as u128)
    }
    const fn __get_io_window(&self) -> u32 {
        bitint::load_bits(&self.bytes, 1, 1) as u32
    }
    const fn __set_io_window(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 1, 1, value as u128)
    }
    const fn __get_pref_window(&self) -> u32 {
        bitint::load_bits(&self.bytes, 2, 1) as u32
    }
    const fn __set_pref_window(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 2, 1, value as u128)
    }
    const fn __get_pref_64_window(&self) -> u32 {
        bitint::load_bits(&self.bytes, 3, 1) as u32
    }
    const fn __set_pref_64_window(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 3, 1, value as u128)
    }
    const fn __get_multifunction(&self) -> u32 {
        bitint::load_bits(&self.bytes, 4, 1) as u32
    }
    const fn __set_multifunction(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 4, 1, value as u128)
    }
    const fn __get_is_busmaster(&self) -> u32 {
        bitint::load_bits(&self.bytes, 5, 1) as u32
    }
    const fn __set_is_busmaster(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 5, 1, value as u128)
    }
    const fn __get_no_msi(&self) -> u32 {
        bitint::load_bits(&self.bytes, 6, 1) as u32
    }
    const fn __set_no_msi(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 6, 1, value as u128)
    }
    const fn __get_block_cfg_access(&self) -> u32 {
        bitint::load_bits(&self.bytes, 7, 1) as u32
    }
    const fn __set_block_cfg_access(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 7, 1, value as u128)
    }
    const fn __get_broken_parity_status(&self) -> u32 {
        bitint::load_bits(&self.bytes, 8, 1) as u32
    }
    const fn __set_broken_parity_status(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 8, 1, value as u128)
    }
    const fn __get_irq_reroute_variant(&self) -> u32 {
        bitint::load_bits(&self.bytes, 9, 2) as u32
    }
    const fn __set_irq_reroute_variant(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 9, 2, value as u128)
    }
    const fn __get_msi_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 11, 1) as u32
    }
    const fn __set_msi_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 11, 1, value as u128)
    }
    const fn __get_msix_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 12, 1) as u32
    }
    const fn __set_msix_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 12, 1, value as u128)
    }
    const fn __get_ari_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 13, 1) as u32
    }
    const fn __set_ari_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 13, 1, value as u128)
    }
    const fn __get_ats_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 14, 1) as u32
    }
    const fn __set_ats_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 14, 1, value as u128)
    }
    const fn __get_pasid_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 15, 1) as u32
    }
    const fn __set_pasid_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 15, 1, value as u128)
    }
    const fn __get_pri_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 16, 1) as u32
    }
    const fn __set_pri_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 16, 1, value as u128)
    }
    const fn __get_tph_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 17, 1) as u32
    }
    const fn __set_tph_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 17, 1, value as u128)
    }
    const fn __get_fm_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 18, 1) as u32
    }
    const fn __set_fm_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 18, 1, value as u128)
    }
    const fn __get_is_managed(&self) -> u32 {
        bitint::load_bits(&self.bytes, 19, 1) as u32
    }
    const fn __set_is_managed(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 19, 1, value as u128)
    }
    const fn __get_is_msi_managed(&self) -> u32 {
        bitint::load_bits(&self.bytes, 20, 1) as u32
    }
    const fn __set_is_msi_managed(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 20, 1, value as u128)
    }
    const fn __get_needs_freset(&self) -> u32 {
        bitint::load_bits(&self.bytes, 21, 1) as u32
    }
    const fn __set_needs_freset(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 21, 1, value as u128)
    }
    const fn __get_state_saved(&self) -> u32 {
        bitint::load_bits(&self.bytes, 22, 1) as u32
    }
    const fn __set_state_saved(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 22, 1, value as u128)
    }
    const fn __get_is_physfn(&self) -> u32 {
        bitint::load_bits(&self.bytes, 23, 1) as u32
    }
    const fn __set_is_physfn(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 23, 1, value as u128)
    }
    const fn __get_is_virtfn(&self) -> u32 {
        bitint::load_bits(&self.bytes, 24, 1) as u32
    }
    const fn __set_is_virtfn(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 24, 1, value as u128)
    }
    const fn __get_is_hotplug_bridge(&self) -> u32 {
        bitint::load_bits(&self.bytes, 25, 1) as u32
    }
    const fn __set_is_hotplug_bridge(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 25, 1, value as u128)
    }
    const fn __get_is_pciehp(&self) -> u32 {
        bitint::load_bits(&self.bytes, 26, 1) as u32
    }
    const fn __set_is_pciehp(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 26, 1, value as u128)
    }
    const fn __get_shpc_managed(&self) -> u32 {
        bitint::load_bits(&self.bytes, 27, 1) as u32
    }
    const fn __set_shpc_managed(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 27, 1, value as u128)
    }
    const fn __get_is_thunderbolt(&self) -> u32 {
        bitint::load_bits(&self.bytes, 28, 1) as u32
    }
    const fn __set_is_thunderbolt(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 28, 1, value as u128)
    }
    const fn __get_is_cxl(&self) -> u32 {
        bitint::load_bits(&self.bytes, 29, 1) as u32
    }
    const fn __set_is_cxl(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 29, 1, value as u128)
    }
    const fn __get_untrusted(&self) -> u32 {
        bitint::load_bits(&self.bytes, 30, 1) as u32
    }
    const fn __set_untrusted(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 30, 1, value as u128)
    }
    const fn __get_external_facing(&self) -> u32 {
        bitint::load_bits(&self.bytes, 31, 1) as u32
    }
    const fn __set_external_facing(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 31, 1, value as u128)
    }
    const fn __get_broken_intx_masking(&self) -> u32 {
        bitint::load_bits(&self.bytes, 32, 1) as u32
    }
    const fn __set_broken_intx_masking(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 32, 1, value as u128)
    }
    const fn __get_io_window_1k(&self) -> u32 {
        bitint::load_bits(&self.bytes, 33, 1) as u32
    }
    const fn __set_io_window_1k(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 33, 1, value as u128)
    }
    const fn __get_irq_managed(&self) -> u32 {
        bitint::load_bits(&self.bytes, 34, 1) as u32
    }
    const fn __set_irq_managed(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 34, 1, value as u128)
    }
    const fn __get_non_compliant_bars(&self) -> u32 {
        bitint::load_bits(&self.bytes, 35, 1) as u32
    }
    const fn __set_non_compliant_bars(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 35, 1, value as u128)
    }
    const fn __get_is_probed(&self) -> u32 {
        bitint::load_bits(&self.bytes, 36, 1) as u32
    }
    const fn __set_is_probed(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 36, 1, value as u128)
    }
    const fn __get_link_active_reporting(&self) -> u32 {
        bitint::load_bits(&self.bytes, 37, 1) as u32
    }
    const fn __set_link_active_reporting(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 37, 1, value as u128)
    }
    const fn __get_no_vf_scan(&self) -> u32 {
        bitint::load_bits(&self.bytes, 38, 1) as u32
    }
    const fn __set_no_vf_scan(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 38, 1, value as u128)
    }
    const fn __get_no_command_memory(&self) -> u32 {
        bitint::load_bits(&self.bytes, 39, 1) as u32
    }
    const fn __set_no_command_memory(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 39, 1, value as u128)
    }
    const fn __get_rom_bar_overlap(&self) -> u32 {
        bitint::load_bits(&self.bytes, 40, 1) as u32
    }
    const fn __set_rom_bar_overlap(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 40, 1, value as u128)
    }
    const fn __get_rom_attr_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 41, 1) as u32
    }
    const fn __set_rom_attr_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 41, 1, value as u128)
    }
    const fn __get_non_mappable_bars(&self) -> u32 {
        bitint::load_bits(&self.bytes, 42, 1) as u32
    }
    const fn __set_non_mappable_bars(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 42, 1, value as u128)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_lc_init {
    msg_id: u8,
    r_n: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_lc_send_lprime {
    msg_id: u8,
    l_prime: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_ske_send_eks {
    msg_id: u8,
    e_dkey_ks: [u8; 16],
    riv: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_rep_send_receiverid_list {
    msg_id: u8,
    rx_info: [u8; 2],
    seq_num_v: [u8; 3],
    v_prime: [u8; 16],
    receiver_ids: [u8; 155],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_rep_send_ack {
    msg_id: u8,
    v: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp2_rep_stream_ready {
    msg_id: u8,
    m_prime: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdcp_port_data {
    hdcp_ddi: u32,
    hdcp_transcoder: u32,
    port_type: u8,
    protocol: u8,
    k: u16,
    seq_num_m: u32,
    streams: *mut hdcp2_streamid_type,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i915_hdcp_ops {
    owner: *mut module,
    initiate_hdcp2_session: Option<unsafe extern "C" fn(*mut device, *mut hdcp_port_data, *mut hdcp2_ake_init) -> i32>,
    verify_receiver_cert_prepare_km: Option<unsafe extern "C" fn(*mut device, *mut hdcp_port_data, *mut hdcp2_ake_send_cert, *mut bool, *mut hdcp2_ake_no_stored_km, *mut u64) -> i32>,
    verify_hprime: Option<unsafe extern "C" fn(*mut device, *mut hdcp_port_data, *mut hdcp2_ake_send_hprime) -> i32>,
    store_pairing_info: Option<unsafe extern "C" fn(*mut device, *mut hdcp_port_data, *mut hdcp2_ake_send_pairing_info) -> i32>,
    initiate_locality_check: Option<unsafe extern "C" fn(*mut device, *mut hdcp_port_data, *mut hdcp2_lc_init) -> i32>,
    verify_lprime: Option<unsafe extern "C" fn(*mut device, *mut hdcp_port_data, *mut hdcp2_lc_send_lprime) -> i32>,
    get_session_key: Option<unsafe extern "C" fn(*mut device, *mut hdcp_port_data, *mut hdcp2_ske_send_eks) -> i32>,
    repeater_check_flow_prepare_ack: Option<unsafe extern "C" fn(*mut device, *mut hdcp_port_data, *mut hdcp2_rep_send_receiverid_list, *mut hdcp2_rep_send_ack) -> i32>,
    verify_mprime: Option<unsafe extern "C" fn(*mut device, *mut hdcp_port_data, *mut hdcp2_rep_stream_ready) -> i32>,
    enable_hdcp_authentication: Option<unsafe extern "C" fn(*mut device, *mut hdcp_port_data) -> i32>,
    close_hdcp_session: Option<unsafe extern "C" fn(*mut device, *mut hdcp_port_data) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i915_hdcp_arbiter {
    hdcp_dev: *mut device,
    ops: *const i915_hdcp_ops,
    mutex: mutex,
}

// table size 2k - maximum due to use
// of chars for next/prev indices
#[repr(C)]
#[derive(Clone, Copy)]
struct drm_intel_sprite_colorkey {
    plane_id: u32,
    min_value: u32,
    channel_mask: u32,
    max_value: u32,
    flags: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct intel_remapped_plane_info {
    __slate_bits_0: __slate_bits::__SlateBits1295U0,
    __slate_anon_2: __SlateRecord_i915_gtt_view_types_h_13,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_rotation_info {
    plane: [intel_remapped_plane_info; 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct intel_partial_info {
    offset: u64,
    size: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct intel_remapped_info {
    plane: [intel_remapped_plane_info; 4],
    plane_alignment: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct i915_gtt_view {
    r#type: u32,
    __slate_anon_1: __SlateRecord_i915_gtt_view_types_h_51,
}

fn i915_gtt_view_is_normal(view: *const i915_gtt_view) -> bool {
    (unsafe { (*view).r#type }) == I915_GTT_VIEW_NORMAL
}

fn i915_gtt_view_is_remapped(view: *const i915_gtt_view) -> bool {
    (unsafe { (*view).r#type }) == I915_GTT_VIEW_REMAPPED
}

fn i915_gtt_view_is_rotated(view: *const i915_gtt_view) -> bool {
    (unsafe { (*view).r#type }) == I915_GTT_VIEW_ROTATED
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct mipi_config {
    panel_id: u16,
    __slate_anon_1: __SlateRecord_intel_dsi_vbt_defs_h_50,
    __slate_anon_2: __SlateRecord_intel_dsi_vbt_defs_h_84,
    __slate_anon_3: __SlateRecord_intel_dsi_vbt_defs_h_102,
    rsvd5: u8,
    target_burst_mode_freq: u32,
    dsi_ddr_clk: u32,
    bridge_ref_clk: u32,
    __slate_anon_8: __SlateRecord_intel_dsi_vbt_defs_h_113,
    __slate_anon_9: __SlateRecord_intel_dsi_vbt_defs_h_122,
    hs_tx_timeout: u32,
    lp_rx_timeout: u32,
    turn_around_timeout: u32,
    device_reset_timer: u32,
    master_init_timer: u32,
    dbi_bw_timer: u32,
    lp_byte_clk_val: u32,
    __slate_anon_17: __SlateRecord_intel_dsi_vbt_defs_h_140,
    clk_lane_switch_cnt: u32,
    hl_switch_cnt: u32,
    rsvd11: [u32; 6],
    tclk_miss: u8,
    tclk_post: u8,
    rsvd12: u8,
    tclk_pre: u8,
    tclk_prepare: u8,
    tclk_settle: u8,
    tclk_term_enable: u8,
    tclk_trail: u8,
    tclk_prepare_clkzero: u16,
    rsvd13: u8,
    td_term_enable: u8,
    teot: u8,
    ths_exit: u8,
    ths_prepare: u8,
    ths_prepare_hszero: u16,
    rsvd14: u8,
    ths_settle: u8,
    ths_skip: u8,
    ths_trail: u8,
    tinit: u8,
    tlpx: u8,
    rsvd15: [u8; 3],
    panel_enable: u8,
    bl_enable: u8,
    pwm_enable: u8,
    reset_r_n: u8,
    pwr_down_r: u8,
    stdby_r_n: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct mipi_pps_data {
    panel_on_delay: u16,
    bl_enable_delay: u16,
    bl_disable_delay: u16,
    panel_off_delay: u16,
    panel_power_cycle_delay: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_fb_view {
    gtt: i915_gtt_view,
    color_plane: [i915_color_plane_view; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_framebuffer {
    base: drm_framebuffer,
    frontbuffer: *mut intel_frontbuffer,
    normal_view: intel_fb_view,
    __slate_anon_3: __SlateRecord_intel_display_types_h_145,
    dpt: *mut intel_dpt,
    min_alignment: u32,
    vtd_guard: u32,
    panic: *mut intel_panic,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_encoder {
    base: drm_encoder,
    r#type: u32,
    port: i32,
    cloneable: u16,
    pipe_mask: u8,
    link_check_work: delayed_work,
    link_check: Option<unsafe extern "C" fn(*mut intel_encoder)>,
    hotplug: Option<unsafe extern "C" fn(*mut intel_encoder, *mut intel_connector) -> u32>,
    compute_output_type: Option<unsafe extern "C" fn(*mut intel_encoder, *mut intel_crtc_state, *mut drm_connector_state) -> u32>,
    compute_config: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_encoder, *mut intel_crtc_state, *mut drm_connector_state) -> i32>,
    compute_config_late: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_encoder, *mut intel_crtc_state, *mut drm_connector_state) -> i32>,
    pre_pll_enable: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_encoder, *const intel_crtc_state, *const drm_connector_state)>,
    pre_enable: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_encoder, *const intel_crtc_state, *const drm_connector_state)>,
    enable: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_encoder, *const intel_crtc_state, *const drm_connector_state)>,
    disable: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_encoder, *const intel_crtc_state, *const drm_connector_state)>,
    post_disable: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_encoder, *const intel_crtc_state, *const drm_connector_state)>,
    post_pll_disable: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_encoder, *const intel_crtc_state, *const drm_connector_state)>,
    update_pipe: Option<unsafe extern "C" fn(*mut intel_atomic_state, *mut intel_encoder, *const intel_crtc_state, *const drm_connector_state)>,
    audio_enable: Option<unsafe extern "C" fn(*mut intel_encoder, *const intel_crtc_state, *const drm_connector_state)>,
    audio_disable: Option<unsafe extern "C" fn(*mut intel_encoder, *const intel_crtc_state, *const drm_connector_state)>,
    get_hw_state: Option<unsafe extern "C" fn(*mut intel_encoder, *mut i32) -> bool>,
    get_config: Option<unsafe extern "C" fn(*mut intel_encoder, *mut intel_crtc_state)>,
    sync_state: Option<unsafe extern "C" fn(*mut intel_encoder, *const intel_crtc_state)>,
    initial_fastset_check: Option<unsafe extern "C" fn(*mut intel_encoder, *mut intel_crtc_state) -> bool>,
    get_power_domains: Option<unsafe extern "C" fn(*mut intel_encoder, *mut intel_crtc_state)>,
    suspend: Option<unsafe extern "C" fn(*mut intel_encoder)>,
    suspend_complete: Option<unsafe extern "C" fn(*mut intel_encoder)>,
    shutdown: Option<unsafe extern "C" fn(*mut intel_encoder)>,
    shutdown_complete: Option<unsafe extern "C" fn(*mut intel_encoder)>,
    enable_clock: Option<unsafe extern "C" fn(*mut intel_encoder, *const intel_crtc_state)>,
    disable_clock: Option<unsafe extern "C" fn(*mut intel_encoder)>,
    is_clock_enabled: Option<unsafe extern "C" fn(*mut intel_encoder) -> bool>,
    port_pll_type: Option<unsafe extern "C" fn(*mut intel_encoder, *const intel_crtc_state) -> u32>,
    get_buf_trans: Option<unsafe extern "C" fn(*mut intel_encoder, *const intel_crtc_state, *mut i32) -> *const intel_ddi_buf_trans>,
    set_signal_levels: Option<unsafe extern "C" fn(*mut intel_encoder, *const intel_crtc_state)>,
    hpd_pin: u32,
    power_domain: u32,
    devdata: *const intel_bios_encoder_data,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_panel_bl_funcs {
    setup: Option<unsafe extern "C" fn(*mut intel_connector, i32) -> i32>,
    get: Option<unsafe extern "C" fn(*mut intel_connector, i32) -> u32>,
    set: Option<unsafe extern "C" fn(*const drm_connector_state, u32)>,
    disable: Option<unsafe extern "C" fn(*const drm_connector_state, u32)>,
    enable: Option<unsafe extern "C" fn(*const intel_crtc_state, *const drm_connector_state, u32)>,
    hz_to_pwm: Option<unsafe extern "C" fn(*mut intel_connector, u32) -> u32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_pps_delays {
    power_up: u16,
    backlight_on: u16,
    backlight_off: u16,
    power_down: u16,
    power_cycle: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_vbt_panel_data {
    lfp_vbt_mode: *mut drm_display_mode,
    sdvo_lvds_vbt_mode: *mut drm_display_mode,
    panel_type: i32,
    __slate_bits_0: __slate_bits::__SlateBits1334U0,
    bios_lvds_val: u32,
    vrr: bool,
    seamless_drrs_min_refresh_rate: u8,
    drrs_type: u32,
    edp: __SlateRecord_intel_display_types_h_345,
    psr: __SlateRecord_intel_display_types_h_360,
    backlight: __SlateRecord_intel_display_types_h_370,
    dsi: __SlateRecord_intel_display_types_h_382,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_panel {
    base: *mut drm_panel,
    fixed_edid: *const drm_edid,
    fixed_modes: list_head,
    backlight: __SlateRecord_intel_display_types_h_407,
    vbt: intel_vbt_panel_data,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_hdcp {
    shim: *const intel_hdcp_shim,
    mutex: mutex,
    value: u64,
    check_work: delayed_work,
    prop_work: work_struct,
    hdcp_encrypted: bool,
    hdcp2_supported: bool,
    hdcp2_encrypted: bool,
    content_type: u8,
    is_paired: bool,
    is_repeater: bool,
    seq_num_v: u32,
    seq_num_m: u32,
    cp_irq_queue: wait_queue_head,
    cp_irq_count: __SlateRecord_types_h_188,
    cp_irq_count_cached: i32,
    cpu_transcoder: i32,
    stream_transcoder: i32,
    force_hdcp14: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_connector {
    base: drm_connector,
    encoder: *mut intel_encoder,
    acpi_device_id: u32,
    get_hw_state: Option<unsafe extern "C" fn(*mut intel_connector) -> bool>,
    sync_state: Option<unsafe extern "C" fn(*mut intel_connector, *const intel_crtc_state)>,
    panel: intel_panel,
    detect_edid: *const drm_edid,
    hotplug_retries: i32,
    polled: u8,
    force_joined_pipes: i32,
    dp: __SlateRecord_intel_display_types_h_559,
    mst: __SlateRecord_intel_display_types_h_602,
    link: __SlateRecord_intel_display_types_h_607,
    modeset_retry_work: work_struct,
    hdcp: intel_hdcp,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dpll {
    n: i32,
    m1: i32,
    m2: i32,
    p1: i32,
    p2: i32,
    dot: i32,
    vco: i32,
    m: i32,
    p: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_atomic_state {
    base: drm_atomic_commit,
    wakeref: *mut ref_tracker,
    global_objs: *mut intel_global_objs_state,
    num_global_objs: i32,
    internal: bool,
    dpll_set: bool,
    modeset: bool,
    dpll_state: [intel_dpll_state; 9],
    inherited_dp_tunnels: *mut intel_dp_tunnel_inherited_state,
    skip_intermediate_wm: bool,
    rps_interactive: bool,
    cleanup_work: work_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_plane_state {
    uapi: drm_plane_state,
    hw: __SlateRecord_intel_display_types_h_675,
    ggtt_vma: *mut i915_vma,
    dpt_vma: *mut i915_vma,
    view: intel_fb_view,
    unpin_work: drm_vblank_work,
    fence_id: i8,
    decrypt: bool,
    force_black: bool,
    is_y_plane: bool,
    ctl: u32,
    color_ctl: u32,
    cus_ctl: u32,
    surf: u32,
    scaler_id: i32,
    planar_linked_plane: *mut intel_plane,
    ckey: drm_intel_sprite_colorkey,
    psr2_sel_fetch_area: drm_rect,
    ccval: u64,
    no_fbc_reason: *const u8,
    damage: drm_rect,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_initial_plane_config {
    fb: *mut drm_framebuffer,
    vma: *mut i915_vma,
    size: i32,
    base: u32,
    rotation: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_scaler {
    mode: u32,
    in_use: bool,
    hscale: i32,
    vscale: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_crtc_scaler_state {
    scalers: [intel_scaler; 2],
    scaler_users: u32,
    scaler_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_wm_level {
    enable: bool,
    pri_val: u32,
    spr_val: u32,
    cur_val: u32,
    fbc_val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_pipe_wm {
    wm: [intel_wm_level; 5],
    fbc_wm_enabled: bool,
    pipe_enabled: bool,
    sprites_enabled: bool,
    sprites_scaled: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct skl_wm_level {
    min_ddb_alloc: u16,
    min_ddb_alloc_uv: u16,
    blocks: u16,
    lines: u8,
    enable: bool,
    ignore_lines: bool,
    auto_min_alloc_wm_enable: bool,
    can_sagv: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct skl_plane_wm {
    wm: [skl_wm_level; 8],
    trans_wm: skl_wm_level,
    sagv: __SlateRecord_intel_display_types_h_853,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct skl_pipe_wm {
    planes: [skl_plane_wm; 8],
    use_sagv_wm: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vlv_wm_state {
    wm: [g4x_pipe_wm; 3],
    sr: [g4x_sr_wm; 3],
    num_levels: u8,
    cxsr: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vlv_fifo_state {
    plane: [u16; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct g4x_wm_state {
    wm: g4x_pipe_wm,
    sr: g4x_sr_wm,
    hpll: g4x_sr_wm,
    cxsr: bool,
    hpll_en: bool,
    fbc_en: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_crtc_wm_state {
    __slate_anon_0: __SlateRecord_intel_display_types_h_899,
    need_postvbl_update: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_link_m_n {
    tu: u32,
    data_m: u32,
    data_n: u32,
    link_m: u32,
    link_n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_csc_matrix {
    coeff: [u16; 9],
    preoff: [u16; 3],
    postoff: [u16; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct scaler_filter_coeff {
    sign: u16,
    exp: u16,
    mantissa: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_casf {
    coeff: [scaler_filter_coeff; 7],
    strength: u8,
    win_size: u8,
    enable: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_crtc_state {
    uapi: drm_crtc_state,
    hw: __SlateRecord_intel_display_types_h_1036,
    pre_csc_lut: *mut drm_property_blob,
    post_csc_lut: *mut drm_property_blob,
    csc: intel_csc_matrix,
    output_csc: intel_csc_matrix,
    quirks: u64,
    fb_bits: u32,
    update_pipe: bool,
    update_m_n: bool,
    update_lrr: bool,
    disable_cxsr: bool,
    update_wm_pre: bool,
    update_wm_post: bool,
    fifo_changed: bool,
    preload_luts: bool,
    inherited: bool,
    do_async_flip: bool,
    pipe_src: drm_rect,
    pixel_rate: u32,
    pixel_rate_cdclk: u32,
    has_pch_encoder: bool,
    has_infoframe: bool,
    cpu_transcoder: i32,
    limited_color_range: bool,
    output_types: u32,
    has_hdmi_sink: bool,
    has_audio: bool,
    dither: bool,
    dither_force_disable: bool,
    clock_set: bool,
    sdvo_tv_clock: bool,
    bw_constrained: bool,
    dpll: dpll,
    intel_dpll: *mut intel_dpll,
    dpll_hw_state: intel_dpll_hw_state,
    icl_port_dplls: [icl_port_dpll; 2],
    dsi_pll: __SlateRecord_intel_display_types_h_1171,
    max_link_bpp_x16: i32,
    max_pipe_bpp: i32,
    pipe_bpp: i32,
    min_hblank: i32,
    dp_m_n: intel_link_m_n,
    dp_m2_n2: intel_link_m_n,
    has_drrs: bool,
    has_psr: bool,
    has_sel_update: bool,
    enable_psr2_sel_fetch: bool,
    enable_psr2_su_region_et: bool,
    clear_psr2_sel_fetch: bool,
    req_psr2_sdp_prior_scanline: bool,
    has_panel_replay: bool,
    link_off_after_as_sdp_when_pr_active: bool,
    disable_as_sdp_when_pr_active: bool,
    wm_level_disabled: bool,
    pkg_c_latency_used: bool,
    panel_replay_dsc_support: u32,
    su_y_granularity: u16,
    active_non_psr_pipes: u8,
    entry_setup_frames: u8,
    no_psr_reason: *const u8,
    port_clock: i32,
    pixel_multiplier: u32,
    mode_flags: u8,
    lane_count: u8,
    lane_lat_optim_mask: u8,
    min_voltage_level: u8,
    gmch_pfit: __SlateRecord_intel_display_types_h_1230,
    pch_pfit: __SlateRecord_intel_display_types_h_1237,
    fdi_lanes: i32,
    fdi_m_n: intel_link_m_n,
    ips_enabled: bool,
    crc_enabled: bool,
    double_wide: bool,
    scaler_state: intel_crtc_scaler_state,
    hsw_workaround_pipe: i32,
    wm: intel_crtc_wm_state,
    min_cdclk: i32,
    plane_min_cdclk: [i32; 8],
    data_rate: [u32; 8],
    data_rate_y: [u32; 8],
    rel_data_rate: [u64; 8],
    rel_data_rate_y: [u64; 8],
    gamma_mode: u32,
    __slate_anon_84: __SlateRecord_intel_display_types_h_1277,
    enabled_planes: u8,
    active_planes: u8,
    scaled_planes: u8,
    nv12_planes: u8,
    c8_planes: u8,
    update_planes: u8,
    async_flip_planes: u8,
    framestart_delay: u8,
    msa_timing_delay: u8,
    infoframes: __SlateRecord_intel_display_types_h_1303,
    eld: [u8; 128],
    hdmi_scrambling: bool,
    hdmi_high_tmds_clock_ratio: bool,
    output_format: u32,
    sink_format: u32,
    gamma_enable: bool,
    csc_enable: bool,
    wgc_enable: bool,
    joiner_pipes: u8,
    dsc: __SlateRecord_intel_display_types_h_1347,
    dp_tunnel_ref: drm_dp_tunnel_ref,
    linetime: u16,
    ips_linetime: u16,
    enhanced_framing: bool,
    fec_enable: bool,
    sdp_split_enable: bool,
    master_transcoder: i32,
    sync_mode_slaves_mask: u16,
    mst_master_transcoder: i32,
    dsb_color: *mut intel_dsb,
    dsb_commit: *mut intel_dsb,
    use_dsb: bool,
    use_flipq: bool,
    psr2_man_track_ctl: u32,
    pipe_srcsz_early_tpt: u32,
    psr2_su_area: drm_rect,
    vrr: __SlateRecord_intel_display_types_h_1401,
    cmrr: __SlateRecord_intel_display_types_h_1416,
    splitter: __SlateRecord_intel_display_types_h_1422,
    vblank_work: drm_vblank_work,
    has_lobf: bool,
    set_context_latency: u16,
    alpm_state: __SlateRecord_intel_display_types_h_1437,
    plane_color_changed: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_pipe_crc {
    lock: spinlock,
    skipped: i32,
    source: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_flipq {
    start_mmioaddr: u32,
    flipq_id: u32,
    tail: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_crtc {
    base: drm_crtc,
    pipe_head: list_head,
    pipe: i32,
    active: bool,
    plane_ids_mask: u8,
    mode_flags: u8,
    vmax_vblank_start: u16,
    enabled_power_domains: intel_display_power_domain_set,
    hw_readout_power_domains: intel_display_power_domain_set,
    overlay: *mut intel_overlay,
    config: *mut intel_crtc_state,
    flip_done_event: *mut drm_pending_vblank_event,
    dsb_event: *mut drm_pending_vblank_event,
    flipq_event: *mut drm_pending_vblank_event,
    cpu_fifo_underrun_disabled: bool,
    pch_fifo_underrun_disabled: bool,
    flipq: [intel_flipq; 5],
    wm: __SlateRecord_intel_display_types_h_1535,
    drrs: __SlateRecord_intel_display_types_h_1544,
    dc_balance: __SlateRecord_intel_display_types_h_1554,
    scanline_offset: i32,
    debug: __SlateRecord_intel_display_types_h_1560,
    num_scalers: i32,
    vblank_pm_qos: pm_qos_request,
    pipe_crc: intel_pipe_crc,
    vblank_psr_notify: bool,
    cmtg: __SlateRecord_intel_display_types_h_1588,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_plane_error {
    ctl: u32,
    surf: u32,
    surflive: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_plane {
    base: drm_plane,
    i9xx_plane: u32,
    id: u32,
    pipe: i32,
    need_async_flip_toggle_wa: bool,
    vtd_guard: u8,
    frontbuffer_bit: u32,
    cursor: __SlateRecord_intel_display_types_h_1606,
    fbc: *mut intel_fbc,
    min_width: Option<unsafe extern "C" fn(*const drm_framebuffer, i32, u32) -> i32>,
    max_width: Option<unsafe extern "C" fn(*const drm_framebuffer, i32, u32) -> i32>,
    max_height: Option<unsafe extern "C" fn(*const drm_framebuffer, i32, u32) -> i32>,
    min_alignment: Option<unsafe extern "C" fn(*mut intel_plane, *const drm_framebuffer, i32) -> u32>,
    max_stride: Option<unsafe extern "C" fn(*mut intel_plane, *const drm_format_info, u64, u32) -> u32>,
    can_async_flip: Option<unsafe extern "C" fn(u64) -> bool>,
    update_noarm: Option<unsafe extern "C" fn(*mut intel_dsb, *mut intel_plane, *const intel_crtc_state, *const intel_plane_state)>,
    update_arm: Option<unsafe extern "C" fn(*mut intel_dsb, *mut intel_plane, *const intel_crtc_state, *const intel_plane_state)>,
    disable_arm: Option<unsafe extern "C" fn(*mut intel_dsb, *mut intel_plane, *const intel_crtc_state)>,
    capture_error: Option<unsafe extern "C" fn(*mut intel_crtc, *mut intel_plane, *mut intel_plane_error)>,
    get_hw_state: Option<unsafe extern "C" fn(*mut intel_plane, *mut i32) -> bool>,
    check_plane: Option<unsafe extern "C" fn(*mut intel_crtc_state, *mut intel_plane_state) -> i32>,
    surf_offset: Option<unsafe extern "C" fn(*const intel_plane_state) -> u32>,
    min_cdclk: Option<unsafe extern "C" fn(*const intel_crtc_state, *const intel_plane_state) -> i32>,
    async_flip: Option<unsafe extern "C" fn(*mut intel_dsb, *mut intel_plane, *const intel_crtc_state, *const intel_plane_state, bool)>,
    enable_flip_done: Option<unsafe extern "C" fn(*mut intel_plane)>,
    disable_flip_done: Option<unsafe extern "C" fn(*mut intel_plane)>,
    disable_tiling: Option<unsafe extern "C" fn(*mut intel_plane)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_hdmi {
    hdmi_reg: __SlateRecord_i915_reg_defs_h_12,
    dp_dual_mode: __SlateRecord_intel_display_types_h_1683,
    attached_connector: *mut intel_connector,
    cec_notifier: *mut cec_notifier,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dp_compliance_data {
    edid: u64,
    video_pattern: u8,
    hdisplay: u16,
    vdisplay: u16,
    bpc: u8,
    phytest: drm_dp_phy_test_params,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dp_compliance {
    test_type: u64,
    test_data: intel_dp_compliance_data,
    test_active: bool,
    test_link_rate: i32,
    test_lane_count: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dp_pcon_frl {
    is_trained: bool,
    trained_rate_gbps: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_pps {
    panel_power_up_delay: i32,
    panel_power_down_delay: i32,
    panel_power_cycle_delay: i32,
    backlight_on_delay: i32,
    backlight_off_delay: i32,
    panel_vdd_work: delayed_work,
    want_panel_vdd: bool,
    initializing: bool,
    last_power_on: u64,
    last_backlight_off: u64,
    panel_power_off_time: i64,
    vdd_wakeref: *mut ref_tracker,
    __slate_anon_12: __SlateRecord_intel_display_types_h_1728,
    vlv_active_pipe: i32,
    bxt_pps_reset: bool,
    pps_delays: intel_pps_delays,
    bios_pps_delays: intel_pps_delays,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_psr {
    lock: mutex,
    debug: u32,
    sink_support: bool,
    source_support: bool,
    enabled: bool,
    pause_counter: i32,
    pipe: i32,
    transcoder: i32,
    active: bool,
    work: work_struct,
    busy_frontbuffer_bits: u32,
    link_standby: bool,
    sel_update_enabled: bool,
    psr2_sel_fetch_enabled: bool,
    psr2_sel_fetch_cff_enabled: bool,
    su_region_et_enabled: bool,
    req_psr2_sdp_prior_scanline: bool,
    last_entry_attempt: i64,
    last_exit: i64,
    sink_not_reliable: bool,
    irq_aux_error: bool,
    dc3co_allowed: bool,
    dc3co_work: delayed_work,
    su_w_granularity: u16,
    su_y_granularity: u16,
    source_panel_replay_support: bool,
    sink_panel_replay_support: bool,
    panel_replay_enabled: bool,
    dc3co_exit_delay: u32,
    entry_setup_frames: u8,
    io_wake_lines: u8,
    fast_wake_lines: u8,
    link_ok: bool,
    pkg_c_latency_used: bool,
    active_non_psr_pipes: u8,
    no_psr_reason: *const u8,
    vblank_wakeref: *mut ref_tracker,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dp {
    output_reg: __SlateRecord_i915_reg_defs_h_12,
    DP: u32,
    link_rate: i32,
    lane_count: u8,
    sink_count: u8,
    downstream_port_changed: bool,
    needs_modeset_retry: bool,
    use_max_params: bool,
    dpcd: [u8; 15],
    downstream_ports: [u8; 16],
    edp_dpcd: [u8; 5],
    lttpr_common_caps: [u8; 8],
    lttpr_phy_caps: [[u8; 3]; 8],
    pcon_dsc_dpcd: [u8; 13],
    num_source_rates: i32,
    source_rates: *const i32,
    num_sink_rates: i32,
    sink_rates: [i32; 8],
    use_rate_select: bool,
    max_sink_lane_count: i32,
    link: __SlateRecord_intel_display_types_h_1848,
    reset_link_params: bool,
    mso_link_count: i32,
    mso_pixel_overlap: i32,
    desc: drm_dp_desc,
    aux: drm_dp_aux,
    aux_busy_last_status: u32,
    train_set: [u8; 4],
    pps: intel_pps,
    is_mst: bool,
    mst_detect: u32,
    attached_connector: *mut intel_connector,
    as_sdp_supported: bool,
    as_sdp_v2_supported: bool,
    tunnel: *mut drm_dp_tunnel,
    __slate_bits_0: __slate_bits::__SlateBits1351U0,
    disabled_uhbr_lane_mask: u8,
    mst: __SlateRecord_intel_display_types_h_1885,
    get_aux_clock_divider: Option<unsafe extern "C" fn(*mut intel_dp, i32) -> u32>,
    get_aux_send_ctl: Option<unsafe extern "C" fn(*mut intel_dp, i32, u32) -> u32>,
    aux_ch_ctl_reg: Option<unsafe extern "C" fn(*mut intel_dp) -> __SlateRecord_i915_reg_defs_h_12>,
    aux_ch_data_reg: Option<unsafe extern "C" fn(*mut intel_dp, i32) -> __SlateRecord_i915_reg_defs_h_12>,
    prepare_link_retrain: Option<unsafe extern "C" fn(*mut intel_dp, *const intel_crtc_state)>,
    set_link_train: Option<unsafe extern "C" fn(*mut intel_dp, *const intel_crtc_state, u8)>,
    set_idle_link_train: Option<unsafe extern "C" fn(*mut intel_dp, *const intel_crtc_state)>,
    preemph_max: Option<unsafe extern "C" fn(*mut intel_dp) -> u8>,
    voltage_max: Option<unsafe extern "C" fn(*mut intel_dp, *const intel_crtc_state) -> u8>,
    compliance: intel_dp_compliance,
    dfp: __SlateRecord_intel_display_types_h_1919,
    pm_qos: pm_qos_request,
    force_dsc_en: bool,
    force_dsc_output_format: i32,
    force_dsc_fractional_bpp_en: bool,
    force_dsc_bpc: i32,
    hobl_failed: bool,
    hobl_active: bool,
    frl: intel_dp_pcon_frl,
    psr: intel_psr,
    last_oui_write: u64,
    oui_valid: bool,
    colorimetry_support: bool,
    sst_split_sdp_support: bool,
    alpm: __SlateRecord_intel_display_types_h_1953,
    alpm_dpcd: u8,
    quirks: __SlateRecord_intel_display_types_h_1963,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_lspcon {
    active: bool,
    hdr_supported: bool,
    mode: u32,
    vendor: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_digital_port {
    base: intel_encoder,
    dp: intel_dp,
    hdmi: intel_hdmi,
    lspcon: intel_lspcon,
    hpd_pulse: Option<unsafe extern "C" fn(*mut intel_digital_port, bool) -> u32>,
    lane_reversal: bool,
    ddi_a_4_lanes: bool,
    release_cl2_override: bool,
    dedicated_external: bool,
    max_lanes: u8,
    aux_ch: i32,
    ddi_io_power_domain: u32,
    ddi_io_wakeref: *mut ref_tracker,
    aux_wakeref: *mut ref_tracker,
    tc: *mut intel_tc_port,
    hdcp: __SlateRecord_intel_display_types_h_2000,
    write_infoframe: Option<unsafe extern "C" fn(*mut intel_encoder, *const intel_crtc_state, u32, *const (), i64)>,
    read_infoframe: Option<unsafe extern "C" fn(*mut intel_encoder, *const intel_crtc_state, u32, *mut (), i64)>,
    set_infoframes: Option<unsafe extern "C" fn(*mut intel_encoder, bool, *const intel_crtc_state, *const drm_connector_state)>,
    infoframes_enabled: Option<unsafe extern "C" fn(*mut intel_encoder, *const intel_crtc_state) -> u32>,
    connected: Option<unsafe extern "C" fn(*mut intel_encoder) -> bool>,
    lock: Option<unsafe extern "C" fn(*mut intel_digital_port)>,
    unlock: Option<unsafe extern "C" fn(*mut intel_digital_port)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_dp_mst_encoder {
    base: intel_encoder,
    pipe: i32,
    primary: *mut intel_digital_port,
    connector: *mut intel_connector,
}

fn dp_to_dig_port(intel_dp: &[intel_dp]) -> *mut intel_digital_port {
    container_of__2!(intel_dp.as_ptr() as *mut intel_dp, intel_digital_port)
}

fn hdmi_to_dig_port(intel_hdmi: &[intel_hdmi]) -> *mut intel_digital_port {
    container_of!(intel_hdmi.as_ptr() as *mut intel_hdmi, intel_digital_port)
}

fn to_intel_frontbuffer(fb: *mut drm_framebuffer) -> *mut intel_frontbuffer {
    let __v0: *mut intel_frontbuffer = if !::slate_support::opaque_is_null(fb) {
        unsafe { (*to_intel_framebuffer!(fb)).frontbuffer }
    } else {
        core::ptr::null_mut::<intel_frontbuffer>()
    };
    __v0
}

// Helper for generic association. Map types to conversion functions/macros.
#[unsafe(no_mangle)]
extern "C" fn intel_fill_fb_info(
    display: *mut intel_display,
    fb: *mut intel_framebuffer,
) -> i32 {
    let obj: *mut drm_gem_object = intel_fb_bo(
        unsafe { core::ptr::addr_of_mut!((*fb).base) as *const drm_framebuffer },
    );
    let mut gtt_offset_rotated: u32 = 0;
    let mut gtt_offset_remapped: u32 = 0;
    let mut max_size: u32 = 0;
    let num_planes: i32 = unsafe { (*(*fb).base.format).num_planes as i32 };
    let tile_size: u32 = intel_tile_size(display);
    intel_fb_view_init(
        display,
        unsafe { core::ptr::addr_of_mut!((*fb).normal_view) },
        I915_GTT_VIEW_NORMAL,
        fb as *const intel_framebuffer,
    );
    let __ret_warn_on: i32 = (intel_fb_supports_90_270_rotation(
        fb as *const intel_framebuffer,
    ) && intel_fb_needs_pot_stride_remap(fb as *const intel_framebuffer)) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                dev_name(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                c"drm_WARN_ON(intel_fb_supports_90_270_rotation(fb) && intel_fb_needs_pot_stride_remap(fb))"
                    .as_ptr() as *mut u8,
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
                sym __slate_asm_string_intel_fill_fb_info_2,
                sym __slate_asm_string_intel_fill_fb_info_3,
                const 1713i32,
                const 2321i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe {
            __v0
                .unwrap()(
                __v1,
                dev_driver_string(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                dev_name(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                c"drm_WARN_ON(intel_fb_supports_90_270_rotation(fb) && intel_fb_needs_pot_stride_remap(fb))"
                    .as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    (__ret_warn_on != 0) as i64;
    if intel_fb_supports_90_270_rotation(fb as *const intel_framebuffer) {
        intel_fb_view_init(
            display,
            unsafe { core::ptr::addr_of_mut!((*fb).__slate_anon_3.rotated_view) },
            I915_GTT_VIEW_ROTATED,
            fb as *const intel_framebuffer,
        );
    }
    if intel_fb_needs_pot_stride_remap(fb as *const intel_framebuffer) {
        intel_fb_view_init(
            display,
            unsafe { core::ptr::addr_of_mut!((*fb).__slate_anon_3.remapped_view) },
            I915_GTT_VIEW_REMAPPED,
            fb as *const intel_framebuffer,
        );
    }
    for i in 0..num_planes {
        let mut view_dims: fb_plane_view_dims = fb_plane_view_dims::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(view_dims) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize)
            };
        }
        let mut width: u32 = 0;
        let mut height: u32 = 0;
        let mut size: u32 = 0;
        let mut offset: u32 = 0;
        let mut x: i32 = 0;
        let mut y: i32 = 0;
        let mut ret: i32 = 0;
        // Plane 2 of Render Compression with Clear Color fb modifier
        // is consumed by the driver and not passed to DE. Skip the
        // arithmetic related to alignment and offset calculation.
        if is_gen12_ccs_cc_plane(
            unsafe { core::ptr::addr_of_mut!((*fb).base) as *const drm_framebuffer },
            i,
        ) {
            let mut end: u32 = 0;
            if !unsafe {
                IS_ALIGNED!(
                    *(*fb).base.offsets.as_mut_ptr().wrapping_offset(i as isize),
                    64i32
                )
            } {
                unsafe {
                    drm_dbg_kms__3!(
                        (*display).drm,
                        c"fb misaligned clear color plane %d offset (0x%x)\n".as_ptr()
                            as *mut u8,
                        i,
                        *(*fb).base.offsets.as_mut_ptr().wrapping_offset(i as isize)
                    );
                }
                return EINVAL.wrapping_neg();
            }
            if unsafe {
                check_add_overflow__2!(
                    *(*fb).base.offsets.as_mut_ptr().wrapping_offset(i as isize),
                    64i32,
                    core::ptr::addr_of_mut!(end)
                )
            } {
                unsafe {
                    drm_dbg_kms__3!(
                        (*display).drm,
                        c"fb bad clear color plane %d offset (0x%x)\n".as_ptr()
                            as *mut u8,
                        i,
                        *(*fb).base.offsets.as_mut_ptr().wrapping_offset(i as isize)
                    );
                }
                return EINVAL.wrapping_neg();
            }
            let mut __v4: u32;
            let __UNIQUE_ID_x__749: u32 = max_size;
            let __UNIQUE_ID_y__750: u32 = end.wrapping_add(tile_size).wrapping_sub(1)
                / tile_size;
            if __types_ok__2!(__UNIQUE_ID_x__749, __UNIQUE_ID_y__750) == 0 {
                unsafe { __compiletime_assert_751() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v4 = if __UNIQUE_ID_x__749 > __UNIQUE_ID_y__750 {
                __UNIQUE_ID_x__749
            } else {
                __UNIQUE_ID_y__750
            };
            max_size = __v4;
            continue;
        }
        intel_fb_plane_dims(
            fb as *const intel_framebuffer,
            i,
            core::ptr::addr_of_mut!(width) as *mut i32,
            core::ptr::addr_of_mut!(height) as *mut i32,
        );
        ret = convert_plane_offset_to_xy(
            fb as *const intel_framebuffer,
            i,
            width as i32,
            core::ptr::addr_of_mut!(x),
            core::ptr::addr_of_mut!(y),
        );
        if ret != 0 {
            return ret;
        }
        init_plane_view_dims(
            fb as *const intel_framebuffer,
            i,
            width,
            height,
            &mut view_dims,
        );
        // First pixel of the framebuffer from
        // the start of the normal gtt mapping.
        unsafe {
            (*(*fb).normal_view.color_plane
                .as_mut_ptr()
                .wrapping_offset(i as isize)).x = x as u32;
            (*(*fb).normal_view.color_plane
                .as_mut_ptr()
                .wrapping_offset(i as isize)).y = y as u32;
            (*(*fb).normal_view.color_plane
                .as_mut_ptr()
                .wrapping_offset(i as isize)).mapping_stride = *(*fb).base.pitches
                .as_mut_ptr()
                .wrapping_offset(i as isize);
            (*(*fb).normal_view.color_plane
                .as_mut_ptr()
                .wrapping_offset(i as isize)).scanout_stride = (*(*fb).normal_view.color_plane
                .as_mut_ptr()
                .wrapping_offset(i as isize)).mapping_stride;
        }
        offset = calc_plane_aligned_offset(
            fb as *const intel_framebuffer,
            i,
            core::ptr::addr_of_mut!(x),
            core::ptr::addr_of_mut!(y),
        );
        if intel_fb_supports_90_270_rotation(fb as *const intel_framebuffer) {
            gtt_offset_rotated = gtt_offset_rotated
                .wrapping_add(
                    {
                        let __t1 = unsafe {
                            core::ptr::addr_of_mut!((*fb).__slate_anon_3.rotated_view)
                        };
                        calc_plane_remap_info(
                            fb as *const intel_framebuffer,
                            i,
                            &view_dims,
                            offset,
                            gtt_offset_rotated,
                            x,
                            y,
                            __t1,
                        )
                    },
                );
        }
        if intel_fb_needs_pot_stride_remap(fb as *const intel_framebuffer) {
            gtt_offset_remapped = gtt_offset_remapped
                .wrapping_add(
                    {
                        let __t2 = unsafe {
                            core::ptr::addr_of_mut!((*fb).__slate_anon_3.remapped_view)
                        };
                        calc_plane_remap_info(
                            fb as *const intel_framebuffer,
                            i,
                            &view_dims,
                            offset,
                            gtt_offset_remapped,
                            x,
                            y,
                            __t2,
                        )
                    },
                );
        }
        size = calc_plane_normal_size(
            fb as *const intel_framebuffer,
            i,
            &view_dims,
            x,
            y,
        );
        // how many tiles in total needed in the bo
        let mut __v6: u32;
        let __UNIQUE_ID_x__752: u32 = max_size;
        let __UNIQUE_ID_y__753: u32 = offset.wrapping_add(size);
        if __types_ok__2!(__UNIQUE_ID_x__752, __UNIQUE_ID_y__753) == 0 {
            unsafe { __compiletime_assert_754() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v6 = if __UNIQUE_ID_x__752 > __UNIQUE_ID_y__753 {
            __UNIQUE_ID_x__752
        } else {
            __UNIQUE_ID_y__753
        };
        max_size = __v6;
    }
    if mul_u32_u32(max_size, tile_size) > unsafe { (*obj).size } {
        unsafe {
            drm_dbg_kms__3!(
                (*display).drm,
                c"fb too big for bo (need %llu bytes, have %zu bytes)\n".as_ptr()
                    as *mut u8,
                mul_u32_u32(max_size, tile_size),
                (*obj).size
            );
        }
        return EINVAL.wrapping_neg();
    }
    unsafe {
        (*fb).min_alignment = intel_fb_min_alignment(
            core::ptr::addr_of_mut!((*fb).base) as *const drm_framebuffer,
        );
        (*fb).vtd_guard = intel_fb_vtd_guard(
            core::ptr::addr_of_mut!((*fb).base) as *const drm_framebuffer,
        );
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn intel_fb_view_vtd_guard(
    fb: *const drm_framebuffer,
    view: *const intel_fb_view,
    rotation: u32,
) -> u32 {
    let mut vtd_guard: u32 = 0;
    let mut color_plane: i32 = 0;
    vtd_guard = unsafe {
        (*(container_of__4!(fb, intel_framebuffer)
            as *const intel_framebuffer)).vtd_guard
    };
    if vtd_guard == 0 {
        return 0;
    }
    color_plane = 0;
    while color_plane < unsafe { (*(*fb).format).num_planes as i32 } {
        let mut stride: u32 = 0;
        let mut tile: u32 = 0;
        if !(intel_fb_is_ccs_aux_plane(fb, color_plane)
            || is_gen12_ccs_cc_plane(fb, color_plane)) {
            stride = unsafe {
                (*(*view).color_plane
                    .as_ptr()
                    .wrapping_offset(color_plane as isize)).mapping_stride
            };
            if drm_rotation_90_or_270(rotation) {
                tile = intel_tile_height(fb, color_plane);
            } else {
                tile = intel_tile_width_bytes(fb, color_plane);
            }
            let mut __v2: u32;
            let __UNIQUE_ID_x__755: u32 = vtd_guard;
            let __UNIQUE_ID_y__756: u32 = stride.wrapping_add(tile).wrapping_sub(1)
                / tile;
            if __types_ok__2!(__UNIQUE_ID_x__755, __UNIQUE_ID_y__756) == 0 {
                unsafe { __compiletime_assert_757() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v2 = if __UNIQUE_ID_x__755 > __UNIQUE_ID_y__756 {
                __UNIQUE_ID_x__755
            } else {
                __UNIQUE_ID_y__756
            };
            vtd_guard = __v2;
        }
        color_plane = color_plane.wrapping_add(1);
    }
    vtd_guard
}

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_frontbuffer {
    display: *mut intel_display,
    bits: __SlateRecord_types_h_188,
    flush_work: work_struct,
}

fn intel_frontbuffer_invalidate(front: *mut intel_frontbuffer, origin: u32) -> bool {
    let mut frontbuffer_bits: u32 = 0;
    if ::slate_support::opaque_is_null(front) {
        return false;
    }
    frontbuffer_bits = atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*front).bits) as *const __SlateRecord_types_h_188
        },
    ) as u32;
    if frontbuffer_bits == 0 {
        return false;
    }
    unsafe { __intel_frontbuffer_invalidate(front, origin, frontbuffer_bits) };
    true
}

fn intel_frontbuffer_flush(front: *mut intel_frontbuffer, origin: u32) {
    let mut frontbuffer_bits: u32 = 0;
    if ::slate_support::opaque_is_null(front) {
        return;
    }
    frontbuffer_bits = atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*front).bits) as *const __SlateRecord_types_h_188
        },
    ) as u32;
    if frontbuffer_bits == 0 {
        return;
    }
    unsafe { __intel_frontbuffer_flush(front, origin, frontbuffer_bits) };
}

/// From the Sky Lake PRM:
/// "The Color Control Surface (CCS) contains the compression status of
///  the cache-line pairs. The compression state of the cache-line pair
///  is specified by 2 bits in the CCS. Each CCS cache-line represents
///  an area on the main surface of 16 x16 sets of 128 byte Y-tiled
///  cache-line-pairs. CCS is always Y tiled."
///
/// Since cache line pairs refers to horizontally adjacent cache lines,
/// each cache line in the CCS corresponds to an area of 32x16 cache
/// lines on the main surface. Since each pixel is 4 bytes, this gives
/// us a ratio of one byte in the CCS for each 8x16 pixels in the
/// main surface.
static skl_ccs_formats: __SlateAlign16<[drm_format_info; 8]> = __SlateAlign16(
    [
        {
            let mut __t0: drm_format_info = unsafe { core::mem::zeroed() };
            __t0.format = ((b'X' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t0.depth = 24u8;
            __t0.num_planes = 2u8;
            __t0.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                cpp: [4u8, 1u8, 0u8, 0u8],
            };
            __t0.hsub = 8u8;
            __t0.vsub = 16u8;
            __t0
        },
        {
            let mut __t1: drm_format_info = unsafe { core::mem::zeroed() };
            __t1.format = ((b'X' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t1.depth = 24u8;
            __t1.num_planes = 2u8;
            __t1.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                cpp: [4u8, 1u8, 0u8, 0u8],
            };
            __t1.hsub = 8u8;
            __t1.vsub = 16u8;
            __t1
        },
        {
            let mut __t2: drm_format_info = unsafe { core::mem::zeroed() };
            __t2.format = ((b'A' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t2.depth = 32u8;
            __t2.num_planes = 2u8;
            __t2.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                cpp: [4u8, 1u8, 0u8, 0u8],
            };
            __t2.hsub = 8u8;
            __t2.vsub = 16u8;
            __t2.has_alpha = true;
            __t2
        },
        {
            let mut __t3: drm_format_info = unsafe { core::mem::zeroed() };
            __t3.format = ((b'A' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t3.depth = 32u8;
            __t3.num_planes = 2u8;
            __t3.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                cpp: [4u8, 1u8, 0u8, 0u8],
            };
            __t3.hsub = 8u8;
            __t3.vsub = 16u8;
            __t3.has_alpha = true;
            __t3
        },
        {
            let mut __t4: drm_format_info = unsafe { core::mem::zeroed() };
            __t4.format = ((b'X' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t4.depth = 30u8;
            __t4.num_planes = 2u8;
            __t4.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                cpp: [4u8, 1u8, 0u8, 0u8],
            };
            __t4.hsub = 8u8;
            __t4.vsub = 16u8;
            __t4
        },
        {
            let mut __t5: drm_format_info = unsafe { core::mem::zeroed() };
            __t5.format = ((b'X' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t5.depth = 30u8;
            __t5.num_planes = 2u8;
            __t5.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                cpp: [4u8, 1u8, 0u8, 0u8],
            };
            __t5.hsub = 8u8;
            __t5.vsub = 16u8;
            __t5
        },
        {
            let mut __t6: drm_format_info = unsafe { core::mem::zeroed() };
            __t6.format = ((b'A' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t6.depth = 30u8;
            __t6.num_planes = 2u8;
            __t6.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                cpp: [4u8, 1u8, 0u8, 0u8],
            };
            __t6.hsub = 8u8;
            __t6.vsub = 16u8;
            __t6.has_alpha = true;
            __t6
        },
        {
            let mut __t7: drm_format_info = unsafe { core::mem::zeroed() };
            __t7.format = ((b'A' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t7.depth = 30u8;
            __t7.num_planes = 2u8;
            __t7.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                cpp: [4u8, 1u8, 0u8, 0u8],
            };
            __t7.hsub = 8u8;
            __t7.vsub = 16u8;
            __t7.has_alpha = true;
            __t7
        },
    ],
);

/// Gen-12 compression uses 4 bits of CCS data for each cache line pair in the
/// main surface. And each 64B CCS cache line represents an area of 4x1 Y-tiles
/// in the main surface. With 4 byte pixels and each Y-tile having dimensions of
/// 32x32 pixels, the ratio turns out to 1B in the CCS for every 2x32 pixels in
/// the main surface.
static gen12_ccs_formats: __SlateAlign16<[drm_format_info; 21]> = __SlateAlign16(
    [
        {
            let mut __t0: drm_format_info = unsafe { core::mem::zeroed() };
            __t0.format = ((b'X' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t0.depth = 24u8;
            __t0.num_planes = 2u8;
            __t0.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t0.block_w = [1u8, 2u8, 0u8, 0u8];
            __t0.block_h = [1u8, 1u8, 0u8, 0u8];
            __t0.hsub = 1u8;
            __t0.vsub = 1u8;
            __t0
        },
        {
            let mut __t1: drm_format_info = unsafe { core::mem::zeroed() };
            __t1.format = ((b'X' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t1.depth = 24u8;
            __t1.num_planes = 2u8;
            __t1.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t1.block_w = [1u8, 2u8, 0u8, 0u8];
            __t1.block_h = [1u8, 1u8, 0u8, 0u8];
            __t1.hsub = 1u8;
            __t1.vsub = 1u8;
            __t1
        },
        {
            let mut __t2: drm_format_info = unsafe { core::mem::zeroed() };
            __t2.format = ((b'A' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t2.depth = 32u8;
            __t2.num_planes = 2u8;
            __t2.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t2.block_w = [1u8, 2u8, 0u8, 0u8];
            __t2.block_h = [1u8, 1u8, 0u8, 0u8];
            __t2.hsub = 1u8;
            __t2.vsub = 1u8;
            __t2.has_alpha = true;
            __t2
        },
        {
            let mut __t3: drm_format_info = unsafe { core::mem::zeroed() };
            __t3.format = ((b'A' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t3.depth = 32u8;
            __t3.num_planes = 2u8;
            __t3.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t3.block_w = [1u8, 2u8, 0u8, 0u8];
            __t3.block_h = [1u8, 1u8, 0u8, 0u8];
            __t3.hsub = 1u8;
            __t3.vsub = 1u8;
            __t3.has_alpha = true;
            __t3
        },
        {
            let mut __t4: drm_format_info = unsafe { core::mem::zeroed() };
            __t4.format = ((b'X' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t4.depth = 30u8;
            __t4.num_planes = 2u8;
            __t4.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t4.block_w = [1u8, 2u8, 0u8, 0u8];
            __t4.block_h = [1u8, 1u8, 0u8, 0u8];
            __t4.hsub = 1u8;
            __t4.vsub = 1u8;
            __t4
        },
        {
            let mut __t5: drm_format_info = unsafe { core::mem::zeroed() };
            __t5.format = ((b'X' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t5.depth = 30u8;
            __t5.num_planes = 2u8;
            __t5.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t5.block_w = [1u8, 2u8, 0u8, 0u8];
            __t5.block_h = [1u8, 1u8, 0u8, 0u8];
            __t5.hsub = 1u8;
            __t5.vsub = 1u8;
            __t5
        },
        {
            let mut __t6: drm_format_info = unsafe { core::mem::zeroed() };
            __t6.format = ((b'A' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t6.depth = 30u8;
            __t6.num_planes = 2u8;
            __t6.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t6.block_w = [1u8, 2u8, 0u8, 0u8];
            __t6.block_h = [1u8, 1u8, 0u8, 0u8];
            __t6.hsub = 1u8;
            __t6.vsub = 1u8;
            __t6.has_alpha = true;
            __t6
        },
        {
            let mut __t7: drm_format_info = unsafe { core::mem::zeroed() };
            __t7.format = ((b'A' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t7.depth = 30u8;
            __t7.num_planes = 2u8;
            __t7.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t7.block_w = [1u8, 2u8, 0u8, 0u8];
            __t7.block_h = [1u8, 1u8, 0u8, 0u8];
            __t7.hsub = 1u8;
            __t7.vsub = 1u8;
            __t7.has_alpha = true;
            __t7
        },
        {
            let mut __t8: drm_format_info = unsafe { core::mem::zeroed() };
            __t8.format = ((b'X' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t8.depth = 0u8;
            __t8.num_planes = 2u8;
            __t8.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 1u8, 0u8, 0u8],
            };
            __t8.block_w = [1u8, 1u8, 0u8, 0u8];
            __t8.block_h = [1u8, 1u8, 0u8, 0u8];
            __t8.hsub = 1u8;
            __t8.vsub = 1u8;
            __t8
        },
        {
            let mut __t9: drm_format_info = unsafe { core::mem::zeroed() };
            __t9.format = ((b'X' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t9.depth = 0u8;
            __t9.num_planes = 2u8;
            __t9.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 1u8, 0u8, 0u8],
            };
            __t9.block_w = [1u8, 1u8, 0u8, 0u8];
            __t9.block_h = [1u8, 1u8, 0u8, 0u8];
            __t9.hsub = 1u8;
            __t9.vsub = 1u8;
            __t9
        },
        {
            let mut __t10: drm_format_info = unsafe { core::mem::zeroed() };
            __t10.format = ((b'A' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t10.depth = 0u8;
            __t10.num_planes = 2u8;
            __t10.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 1u8, 0u8, 0u8],
            };
            __t10.block_w = [1u8, 1u8, 0u8, 0u8];
            __t10.block_h = [1u8, 1u8, 0u8, 0u8];
            __t10.hsub = 1u8;
            __t10.vsub = 1u8;
            __t10.has_alpha = true;
            __t10
        },
        {
            let mut __t11: drm_format_info = unsafe { core::mem::zeroed() };
            __t11.format = ((b'A' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t11.depth = 0u8;
            __t11.num_planes = 2u8;
            __t11.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 1u8, 0u8, 0u8],
            };
            __t11.block_w = [1u8, 1u8, 0u8, 0u8];
            __t11.block_h = [1u8, 1u8, 0u8, 0u8];
            __t11.hsub = 1u8;
            __t11.vsub = 1u8;
            __t11.has_alpha = true;
            __t11
        },
        {
            let mut __t12: drm_format_info = unsafe { core::mem::zeroed() };
            __t12.format = ((b'Y' as i32) as u32) | ((b'U' as i32) as u32) << 8i32
                | ((b'Y' as i32) as u32) << 16i32 | ((b'V' as i32) as u32) << 24i32;
            __t12.num_planes = 2u8;
            __t12.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [2u8, 1u8, 0u8, 0u8],
            };
            __t12.block_w = [1u8, 2u8, 0u8, 0u8];
            __t12.block_h = [1u8, 1u8, 0u8, 0u8];
            __t12.hsub = 2u8;
            __t12.vsub = 1u8;
            __t12.is_yuv = true;
            __t12
        },
        {
            let mut __t13: drm_format_info = unsafe { core::mem::zeroed() };
            __t13.format = ((b'Y' as i32) as u32) | ((b'V' as i32) as u32) << 8i32
                | ((b'Y' as i32) as u32) << 16i32 | ((b'U' as i32) as u32) << 24i32;
            __t13.num_planes = 2u8;
            __t13.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [2u8, 1u8, 0u8, 0u8],
            };
            __t13.block_w = [1u8, 2u8, 0u8, 0u8];
            __t13.block_h = [1u8, 1u8, 0u8, 0u8];
            __t13.hsub = 2u8;
            __t13.vsub = 1u8;
            __t13.is_yuv = true;
            __t13
        },
        {
            let mut __t14: drm_format_info = unsafe { core::mem::zeroed() };
            __t14.format = ((b'U' as i32) as u32) | ((b'Y' as i32) as u32) << 8i32
                | ((b'V' as i32) as u32) << 16i32 | ((b'Y' as i32) as u32) << 24i32;
            __t14.num_planes = 2u8;
            __t14.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [2u8, 1u8, 0u8, 0u8],
            };
            __t14.block_w = [1u8, 2u8, 0u8, 0u8];
            __t14.block_h = [1u8, 1u8, 0u8, 0u8];
            __t14.hsub = 2u8;
            __t14.vsub = 1u8;
            __t14.is_yuv = true;
            __t14
        },
        {
            let mut __t15: drm_format_info = unsafe { core::mem::zeroed() };
            __t15.format = ((b'V' as i32) as u32) | ((b'Y' as i32) as u32) << 8i32
                | ((b'U' as i32) as u32) << 16i32 | ((b'Y' as i32) as u32) << 24i32;
            __t15.num_planes = 2u8;
            __t15.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [2u8, 1u8, 0u8, 0u8],
            };
            __t15.block_w = [1u8, 2u8, 0u8, 0u8];
            __t15.block_h = [1u8, 1u8, 0u8, 0u8];
            __t15.hsub = 2u8;
            __t15.vsub = 1u8;
            __t15.is_yuv = true;
            __t15
        },
        {
            let mut __t16: drm_format_info = unsafe { core::mem::zeroed() };
            __t16.format = ((b'X' as i32) as u32) | ((b'Y' as i32) as u32) << 8i32
                | ((b'U' as i32) as u32) << 16i32 | ((b'V' as i32) as u32) << 24i32;
            __t16.num_planes = 2u8;
            __t16.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t16.block_w = [1u8, 2u8, 0u8, 0u8];
            __t16.block_h = [1u8, 1u8, 0u8, 0u8];
            __t16.hsub = 1u8;
            __t16.vsub = 1u8;
            __t16.is_yuv = true;
            __t16
        },
        {
            let mut __t17: drm_format_info = unsafe { core::mem::zeroed() };
            __t17.format = ((b'N' as i32) as u32) | ((b'V' as i32) as u32) << 8i32
                | ((b'1' as i32) as u32) << 16i32 | ((b'2' as i32) as u32) << 24i32;
            __t17.num_planes = 4u8;
            __t17.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [1u8, 2u8, 1u8, 1u8],
            };
            __t17.block_w = [1u8, 1u8, 4u8, 4u8];
            __t17.block_h = [1u8, 1u8, 1u8, 1u8];
            __t17.hsub = 2u8;
            __t17.vsub = 2u8;
            __t17.is_yuv = true;
            __t17
        },
        {
            let mut __t18: drm_format_info = unsafe { core::mem::zeroed() };
            __t18.format = ((b'P' as i32) as u32) | ((b'0' as i32) as u32) << 8i32
                | ((b'1' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t18.num_planes = 4u8;
            __t18.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [2u8, 4u8, 1u8, 1u8],
            };
            __t18.block_w = [1u8, 1u8, 2u8, 2u8];
            __t18.block_h = [1u8, 1u8, 1u8, 1u8];
            __t18.hsub = 2u8;
            __t18.vsub = 2u8;
            __t18.is_yuv = true;
            __t18
        },
        {
            let mut __t19: drm_format_info = unsafe { core::mem::zeroed() };
            __t19.format = ((b'P' as i32) as u32) | ((b'0' as i32) as u32) << 8i32
                | ((b'1' as i32) as u32) << 16i32 | ((b'2' as i32) as u32) << 24i32;
            __t19.num_planes = 4u8;
            __t19.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [2u8, 4u8, 1u8, 1u8],
            };
            __t19.block_w = [1u8, 1u8, 2u8, 2u8];
            __t19.block_h = [1u8, 1u8, 1u8, 1u8];
            __t19.hsub = 2u8;
            __t19.vsub = 2u8;
            __t19.is_yuv = true;
            __t19
        },
        {
            let mut __t20: drm_format_info = unsafe { core::mem::zeroed() };
            __t20.format = ((b'P' as i32) as u32) | ((b'0' as i32) as u32) << 8i32
                | ((b'1' as i32) as u32) << 16i32 | ((b'6' as i32) as u32) << 24i32;
            __t20.num_planes = 4u8;
            __t20.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [2u8, 4u8, 1u8, 1u8],
            };
            __t20.block_w = [1u8, 1u8, 2u8, 2u8];
            __t20.block_h = [1u8, 1u8, 1u8, 1u8];
            __t20.hsub = 2u8;
            __t20.vsub = 2u8;
            __t20.is_yuv = true;
            __t20
        },
    ],
);

/// Same as gen12_ccs_formats[] above, but with additional surface used
/// to pass Clear Color information in plane 2 with 64 bits of data.
static gen12_ccs_cc_formats: __SlateAlign16<[drm_format_info; 12]> = __SlateAlign16(
    [
        {
            let mut __t0: drm_format_info = unsafe { core::mem::zeroed() };
            __t0.format = ((b'X' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t0.depth = 24u8;
            __t0.num_planes = 3u8;
            __t0.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t0.block_w = [1u8, 2u8, 0u8, 0u8];
            __t0.block_h = [1u8, 1u8, 0u8, 0u8];
            __t0.hsub = 1u8;
            __t0.vsub = 1u8;
            __t0
        },
        {
            let mut __t1: drm_format_info = unsafe { core::mem::zeroed() };
            __t1.format = ((b'X' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t1.depth = 24u8;
            __t1.num_planes = 3u8;
            __t1.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t1.block_w = [1u8, 2u8, 0u8, 0u8];
            __t1.block_h = [1u8, 1u8, 0u8, 0u8];
            __t1.hsub = 1u8;
            __t1.vsub = 1u8;
            __t1
        },
        {
            let mut __t2: drm_format_info = unsafe { core::mem::zeroed() };
            __t2.format = ((b'A' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t2.depth = 32u8;
            __t2.num_planes = 3u8;
            __t2.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t2.block_w = [1u8, 2u8, 0u8, 0u8];
            __t2.block_h = [1u8, 1u8, 0u8, 0u8];
            __t2.hsub = 1u8;
            __t2.vsub = 1u8;
            __t2.has_alpha = true;
            __t2
        },
        {
            let mut __t3: drm_format_info = unsafe { core::mem::zeroed() };
            __t3.format = ((b'A' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t3.depth = 32u8;
            __t3.num_planes = 3u8;
            __t3.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t3.block_w = [1u8, 2u8, 0u8, 0u8];
            __t3.block_h = [1u8, 1u8, 0u8, 0u8];
            __t3.hsub = 1u8;
            __t3.vsub = 1u8;
            __t3.has_alpha = true;
            __t3
        },
        {
            let mut __t4: drm_format_info = unsafe { core::mem::zeroed() };
            __t4.format = ((b'X' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t4.depth = 30u8;
            __t4.num_planes = 3u8;
            __t4.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t4.block_w = [1u8, 2u8, 0u8, 0u8];
            __t4.block_h = [1u8, 1u8, 0u8, 0u8];
            __t4.hsub = 1u8;
            __t4.vsub = 1u8;
            __t4
        },
        {
            let mut __t5: drm_format_info = unsafe { core::mem::zeroed() };
            __t5.format = ((b'X' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t5.depth = 30u8;
            __t5.num_planes = 3u8;
            __t5.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t5.block_w = [1u8, 2u8, 0u8, 0u8];
            __t5.block_h = [1u8, 1u8, 0u8, 0u8];
            __t5.hsub = 1u8;
            __t5.vsub = 1u8;
            __t5
        },
        {
            let mut __t6: drm_format_info = unsafe { core::mem::zeroed() };
            __t6.format = ((b'A' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t6.depth = 30u8;
            __t6.num_planes = 3u8;
            __t6.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t6.block_w = [1u8, 2u8, 0u8, 0u8];
            __t6.block_h = [1u8, 1u8, 0u8, 0u8];
            __t6.hsub = 1u8;
            __t6.vsub = 1u8;
            __t6.has_alpha = true;
            __t6
        },
        {
            let mut __t7: drm_format_info = unsafe { core::mem::zeroed() };
            __t7.format = ((b'A' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t7.depth = 30u8;
            __t7.num_planes = 3u8;
            __t7.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 1u8, 0u8, 0u8],
            };
            __t7.block_w = [1u8, 2u8, 0u8, 0u8];
            __t7.block_h = [1u8, 1u8, 0u8, 0u8];
            __t7.hsub = 1u8;
            __t7.vsub = 1u8;
            __t7.has_alpha = true;
            __t7
        },
        {
            let mut __t8: drm_format_info = unsafe { core::mem::zeroed() };
            __t8.format = ((b'X' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t8.depth = 0u8;
            __t8.num_planes = 3u8;
            __t8.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 1u8, 0u8, 0u8],
            };
            __t8.block_w = [1u8, 1u8, 0u8, 0u8];
            __t8.block_h = [1u8, 1u8, 0u8, 0u8];
            __t8.hsub = 1u8;
            __t8.vsub = 1u8;
            __t8
        },
        {
            let mut __t9: drm_format_info = unsafe { core::mem::zeroed() };
            __t9.format = ((b'X' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t9.depth = 0u8;
            __t9.num_planes = 3u8;
            __t9.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 1u8, 0u8, 0u8],
            };
            __t9.block_w = [1u8, 1u8, 0u8, 0u8];
            __t9.block_h = [1u8, 1u8, 0u8, 0u8];
            __t9.hsub = 1u8;
            __t9.vsub = 1u8;
            __t9
        },
        {
            let mut __t10: drm_format_info = unsafe { core::mem::zeroed() };
            __t10.format = ((b'A' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t10.depth = 0u8;
            __t10.num_planes = 3u8;
            __t10.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 1u8, 0u8, 0u8],
            };
            __t10.block_w = [1u8, 1u8, 0u8, 0u8];
            __t10.block_h = [1u8, 1u8, 0u8, 0u8];
            __t10.hsub = 1u8;
            __t10.vsub = 1u8;
            __t10.has_alpha = true;
            __t10
        },
        {
            let mut __t11: drm_format_info = unsafe { core::mem::zeroed() };
            __t11.format = ((b'A' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t11.depth = 0u8;
            __t11.num_planes = 3u8;
            __t11.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 1u8, 0u8, 0u8],
            };
            __t11.block_w = [1u8, 1u8, 0u8, 0u8];
            __t11.block_h = [1u8, 1u8, 0u8, 0u8];
            __t11.hsub = 1u8;
            __t11.vsub = 1u8;
            __t11.has_alpha = true;
            __t11
        },
    ],
);

static gen12_flat_ccs_cc_formats: __SlateAlign16<[drm_format_info; 12]> = __SlateAlign16(
    [
        {
            let mut __t0: drm_format_info = unsafe { core::mem::zeroed() };
            __t0.format = ((b'X' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t0.depth = 24u8;
            __t0.num_planes = 2u8;
            __t0.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 0u8, 0u8, 0u8],
            };
            __t0.block_w = [1u8, 0u8, 0u8, 0u8];
            __t0.block_h = [1u8, 0u8, 0u8, 0u8];
            __t0.hsub = 1u8;
            __t0.vsub = 1u8;
            __t0
        },
        {
            let mut __t1: drm_format_info = unsafe { core::mem::zeroed() };
            __t1.format = ((b'X' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t1.depth = 24u8;
            __t1.num_planes = 2u8;
            __t1.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 0u8, 0u8, 0u8],
            };
            __t1.block_w = [1u8, 0u8, 0u8, 0u8];
            __t1.block_h = [1u8, 0u8, 0u8, 0u8];
            __t1.hsub = 1u8;
            __t1.vsub = 1u8;
            __t1
        },
        {
            let mut __t2: drm_format_info = unsafe { core::mem::zeroed() };
            __t2.format = ((b'A' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t2.depth = 32u8;
            __t2.num_planes = 2u8;
            __t2.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 0u8, 0u8, 0u8],
            };
            __t2.block_w = [1u8, 0u8, 0u8, 0u8];
            __t2.block_h = [1u8, 0u8, 0u8, 0u8];
            __t2.hsub = 1u8;
            __t2.vsub = 1u8;
            __t2.has_alpha = true;
            __t2
        },
        {
            let mut __t3: drm_format_info = unsafe { core::mem::zeroed() };
            __t3.format = ((b'A' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'2' as i32) as u32) << 16i32 | ((b'4' as i32) as u32) << 24i32;
            __t3.depth = 32u8;
            __t3.num_planes = 2u8;
            __t3.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 0u8, 0u8, 0u8],
            };
            __t3.block_w = [1u8, 0u8, 0u8, 0u8];
            __t3.block_h = [1u8, 0u8, 0u8, 0u8];
            __t3.hsub = 1u8;
            __t3.vsub = 1u8;
            __t3.has_alpha = true;
            __t3
        },
        {
            let mut __t4: drm_format_info = unsafe { core::mem::zeroed() };
            __t4.format = ((b'X' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t4.depth = 30u8;
            __t4.num_planes = 2u8;
            __t4.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 0u8, 0u8, 0u8],
            };
            __t4.block_w = [1u8, 0u8, 0u8, 0u8];
            __t4.block_h = [1u8, 0u8, 0u8, 0u8];
            __t4.hsub = 1u8;
            __t4.vsub = 1u8;
            __t4
        },
        {
            let mut __t5: drm_format_info = unsafe { core::mem::zeroed() };
            __t5.format = ((b'X' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t5.depth = 30u8;
            __t5.num_planes = 2u8;
            __t5.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 0u8, 0u8, 0u8],
            };
            __t5.block_w = [1u8, 0u8, 0u8, 0u8];
            __t5.block_h = [1u8, 0u8, 0u8, 0u8];
            __t5.hsub = 1u8;
            __t5.vsub = 1u8;
            __t5
        },
        {
            let mut __t6: drm_format_info = unsafe { core::mem::zeroed() };
            __t6.format = ((b'A' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t6.depth = 30u8;
            __t6.num_planes = 2u8;
            __t6.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 0u8, 0u8, 0u8],
            };
            __t6.block_w = [1u8, 0u8, 0u8, 0u8];
            __t6.block_h = [1u8, 0u8, 0u8, 0u8];
            __t6.hsub = 1u8;
            __t6.vsub = 1u8;
            __t6.has_alpha = true;
            __t6
        },
        {
            let mut __t7: drm_format_info = unsafe { core::mem::zeroed() };
            __t7.format = ((b'A' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'3' as i32) as u32) << 16i32 | ((b'0' as i32) as u32) << 24i32;
            __t7.depth = 30u8;
            __t7.num_planes = 2u8;
            __t7.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [4u8, 0u8, 0u8, 0u8],
            };
            __t7.block_w = [1u8, 0u8, 0u8, 0u8];
            __t7.block_h = [1u8, 0u8, 0u8, 0u8];
            __t7.hsub = 1u8;
            __t7.vsub = 1u8;
            __t7.has_alpha = true;
            __t7
        },
        {
            let mut __t8: drm_format_info = unsafe { core::mem::zeroed() };
            __t8.format = ((b'X' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t8.depth = 0u8;
            __t8.num_planes = 2u8;
            __t8.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 0u8, 0u8, 0u8],
            };
            __t8.block_w = [1u8, 0u8, 0u8, 0u8];
            __t8.block_h = [1u8, 0u8, 0u8, 0u8];
            __t8.hsub = 1u8;
            __t8.vsub = 1u8;
            __t8
        },
        {
            let mut __t9: drm_format_info = unsafe { core::mem::zeroed() };
            __t9.format = ((b'X' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t9.depth = 0u8;
            __t9.num_planes = 2u8;
            __t9.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 0u8, 0u8, 0u8],
            };
            __t9.block_w = [1u8, 0u8, 0u8, 0u8];
            __t9.block_h = [1u8, 0u8, 0u8, 0u8];
            __t9.hsub = 1u8;
            __t9.vsub = 1u8;
            __t9
        },
        {
            let mut __t10: drm_format_info = unsafe { core::mem::zeroed() };
            __t10.format = ((b'A' as i32) as u32) | ((b'R' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t10.depth = 0u8;
            __t10.num_planes = 2u8;
            __t10.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 0u8, 0u8, 0u8],
            };
            __t10.block_w = [1u8, 0u8, 0u8, 0u8];
            __t10.block_h = [1u8, 0u8, 0u8, 0u8];
            __t10.hsub = 1u8;
            __t10.vsub = 1u8;
            __t10.has_alpha = true;
            __t10
        },
        {
            let mut __t11: drm_format_info = unsafe { core::mem::zeroed() };
            __t11.format = ((b'A' as i32) as u32) | ((b'B' as i32) as u32) << 8i32
                | ((b'4' as i32) as u32) << 16i32 | ((b'H' as i32) as u32) << 24i32;
            __t11.depth = 0u8;
            __t11.num_planes = 2u8;
            __t11.__slate_anon_3 = __SlateRecord_drm_fourcc_h_77 {
                char_per_block: [8u8, 0u8, 0u8, 0u8],
            };
            __t11.block_w = [1u8, 0u8, 0u8, 0u8];
            __t11.block_h = [1u8, 0u8, 0u8, 0u8];
            __t11.hsub = 1u8;
            __t11.vsub = 1u8;
            __t11.has_alpha = true;
            __t11
        },
    ],
);

#[repr(C)]
#[derive(Clone, Copy)]
struct intel_modifier_desc {
    modifier: u64,
    display_ver: __SlateRecord_intel_fb_c_216,
    formats: *const drm_format_info,
    format_count: i32,
    plane_caps: u8,
    ccs: __SlateRecord_intel_fb_c_230,
}

static intel_modifiers: __SlateAlign16<[intel_modifier_desc; 18]> = __SlateAlign16(
    [
        {
            let mut __t0: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t0.modifier = (0x01i32 as u64) << 56i32 | 16u64 & 0x00ffffffffffffffu64;
            __t0.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 20u8,
                until: 255u8,
            };
            __t0.plane_caps = (1u64 << 6i32) as u8;
            __t0
        },
        {
            let mut __t1: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t1.modifier = (0x01i32 as u64) << 56i32 | 17u64 & 0x00ffffffffffffffu64;
            __t1.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 14u8,
                until: 255u8,
            };
            __t1.plane_caps = (1u64 << 6i32 | 1u64 << 7i32) as u8;
            __t1
        },
        {
            let mut __t2: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t2.modifier = (0x01i32 as u64) << 56i32 | 14u64 & 0x00ffffffffffffffu64;
            __t2.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 14u8,
                until: 14u8,
            };
            __t2.formats = core::ptr::addr_of!(gen12_ccs_formats.0)
                as *const drm_format_info;
            __t2.format_count = ((core::mem::size_of::<[drm_format_info; 21]>() as u64)
                    / (core::mem::size_of::<drm_format_info>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_intel_fb_c_263>() as i32) as u64,
                ) as i32;
            __t2.plane_caps = (1u64 << 6i32 | 1u64 << 2i32) as u8;
            __t2.ccs = {
                let mut __t3: __SlateRecord_intel_fb_c_230 = unsafe {
                    core::mem::zeroed()
                };
                __t3.__slate_bits_0.__set_packed_aux_planes((1u64 << 1i32) as u8);
                __t3.__slate_bits_1
                    .__set_planar_aux_planes((1u64 << 2i32 | 1u64 << 3i32) as u8);
                __t3
            };
            __t2
        },
        {
            let mut __t4: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t4.modifier = (0x01i32 as u64) << 56i32 | 13u64 & 0x00ffffffffffffffu64;
            __t4.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 14u8,
                until: 14u8,
            };
            __t4.formats = core::ptr::addr_of!(gen12_ccs_formats.0)
                as *const drm_format_info;
            __t4.format_count = ((core::mem::size_of::<[drm_format_info; 21]>() as u64)
                    / (core::mem::size_of::<drm_format_info>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_intel_fb_c_271>() as i32) as u64,
                ) as i32;
            __t4.plane_caps = (1u64 << 6i32 | 1u64 << 0i32) as u8;
            __t4.ccs = {
                let mut __t5: __SlateRecord_intel_fb_c_230 = unsafe {
                    core::mem::zeroed()
                };
                __t5.__slate_bits_0.__set_packed_aux_planes((1u64 << 1i32) as u8);
                __t5
            };
            __t4
        },
        {
            let mut __t6: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t6.modifier = (0x01i32 as u64) << 56i32 | 15u64 & 0x00ffffffffffffffu64;
            __t6.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 14u8,
                until: 14u8,
            };
            __t6.formats = core::ptr::addr_of!(gen12_ccs_cc_formats.0)
                as *const drm_format_info;
            __t6.format_count = ((core::mem::size_of::<[drm_format_info; 12]>() as u64)
                    / (core::mem::size_of::<drm_format_info>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_intel_fb_c_280>() as i32) as u64,
                ) as i32;
            __t6.plane_caps = (1u64 << 6i32 | 1u64 << 1i32) as u8;
            __t6.ccs = {
                let mut __t7: __SlateRecord_intel_fb_c_230 = unsafe {
                    core::mem::zeroed()
                };
                __t7.__slate_bits_0.__set_cc_planes((1u64 << 2i32) as u8);
                __t7.__slate_bits_0.__set_packed_aux_planes((1u64 << 1i32) as u8);
                __t7
            };
            __t6
        },
        {
            let mut __t8: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t8.modifier = (0x01i32 as u64) << 56i32 | 11u64 & 0x00ffffffffffffffu64;
            __t8.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 13u8,
                until: 13u8,
            };
            __t8.plane_caps = (1u64 << 6i32 | 1u64 << 2i32) as u8;
            __t8
        },
        {
            let mut __t9: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t9.modifier = (0x01i32 as u64) << 56i32 | 12u64 & 0x00ffffffffffffffu64;
            __t9.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 13u8,
                until: 13u8,
            };
            __t9.formats = core::ptr::addr_of!(gen12_flat_ccs_cc_formats.0)
                as *const drm_format_info;
            __t9.format_count = ((core::mem::size_of::<[drm_format_info; 12]>() as u64)
                    / (core::mem::size_of::<drm_format_info>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_intel_fb_c_292>() as i32) as u64,
                ) as i32;
            __t9.plane_caps = (1u64 << 6i32 | 1u64 << 1i32) as u8;
            __t9.ccs = {
                let mut __t10: __SlateRecord_intel_fb_c_230 = unsafe {
                    core::mem::zeroed()
                };
                __t10.__slate_bits_0.__set_cc_planes((1u64 << 1i32) as u8);
                __t10
            };
            __t9
        },
        {
            let mut __t11: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t11.modifier = (0x01i32 as u64) << 56i32 | 10u64 & 0x00ffffffffffffffu64;
            __t11.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 13u8,
                until: 13u8,
            };
            __t11.plane_caps = (1u64 << 6i32 | 1u64 << 0i32) as u8;
            __t11
        },
        {
            let mut __t12: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t12.modifier = (0x01i32 as u64) << 56i32 | 9u64 & 0x00ffffffffffffffu64;
            __t12.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 13u8,
                until: 255u8,
            };
            __t12.plane_caps = (1u64 << 6i32) as u8;
            __t12
        },
        {
            let mut __t13: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t13.modifier = (0x01i32 as u64) << 56i32 | 7u64 & 0x00ffffffffffffffu64;
            __t13.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 12u8,
                until: 13u8,
            };
            __t13.formats = core::ptr::addr_of!(gen12_ccs_formats.0)
                as *const drm_format_info;
            __t13.format_count = ((core::mem::size_of::<[drm_format_info; 21]>() as u64)
                    / (core::mem::size_of::<drm_format_info>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_intel_fb_c_309>() as i32) as u64,
                ) as i32;
            __t13.plane_caps = (1u64 << 4i32 | 1u64 << 2i32) as u8;
            __t13.ccs = {
                let mut __t14: __SlateRecord_intel_fb_c_230 = unsafe {
                    core::mem::zeroed()
                };
                __t14.__slate_bits_0.__set_packed_aux_planes((1u64 << 1i32) as u8);
                __t14.__slate_bits_1
                    .__set_planar_aux_planes((1u64 << 2i32 | 1u64 << 3i32) as u8);
                __t14
            };
            __t13
        },
        {
            let mut __t15: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t15.modifier = (0x01i32 as u64) << 56i32 | 6u64 & 0x00ffffffffffffffu64;
            __t15.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 12u8,
                until: 13u8,
            };
            __t15.formats = core::ptr::addr_of!(gen12_ccs_formats.0)
                as *const drm_format_info;
            __t15.format_count = ((core::mem::size_of::<[drm_format_info; 21]>() as u64)
                    / (core::mem::size_of::<drm_format_info>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_intel_fb_c_317>() as i32) as u64,
                ) as i32;
            __t15.plane_caps = (1u64 << 4i32 | 1u64 << 0i32) as u8;
            __t15.ccs = {
                let mut __t16: __SlateRecord_intel_fb_c_230 = unsafe {
                    core::mem::zeroed()
                };
                __t16.__slate_bits_0.__set_packed_aux_planes((1u64 << 1i32) as u8);
                __t16
            };
            __t15
        },
        {
            let mut __t17: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t17.modifier = (0x01i32 as u64) << 56i32 | 8u64 & 0x00ffffffffffffffu64;
            __t17.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 12u8,
                until: 13u8,
            };
            __t17.formats = core::ptr::addr_of!(gen12_ccs_cc_formats.0)
                as *const drm_format_info;
            __t17.format_count = ((core::mem::size_of::<[drm_format_info; 12]>() as u64)
                    / (core::mem::size_of::<drm_format_info>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_intel_fb_c_326>() as i32) as u64,
                ) as i32;
            __t17.plane_caps = (1u64 << 4i32 | 1u64 << 1i32) as u8;
            __t17.ccs = {
                let mut __t18: __SlateRecord_intel_fb_c_230 = unsafe {
                    core::mem::zeroed()
                };
                __t18.__slate_bits_0.__set_cc_planes((1u64 << 2i32) as u8);
                __t18.__slate_bits_0.__set_packed_aux_planes((1u64 << 1i32) as u8);
                __t18
            };
            __t17
        },
        {
            let mut __t19: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t19.modifier = (0x01i32 as u64) << 56i32 | 5u64 & 0x00ffffffffffffffu64;
            __t19.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 9u8,
                until: 11u8,
            };
            __t19.formats = core::ptr::addr_of!(skl_ccs_formats.0)
                as *const drm_format_info;
            __t19.format_count = ((core::mem::size_of::<[drm_format_info; 8]>() as u64)
                    / (core::mem::size_of::<drm_format_info>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_intel_fb_c_334>() as i32) as u64,
                ) as i32;
            __t19.plane_caps = (1u64 << 5i32 | 1u64 << 0i32) as u8;
            __t19.ccs = {
                let mut __t20: __SlateRecord_intel_fb_c_230 = unsafe {
                    core::mem::zeroed()
                };
                __t20.__slate_bits_0.__set_packed_aux_planes((1u64 << 1i32) as u8);
                __t20
            };
            __t19
        },
        {
            let mut __t21: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t21.modifier = (0x01i32 as u64) << 56i32 | 4u64 & 0x00ffffffffffffffu64;
            __t21.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 9u8,
                until: 11u8,
            };
            __t21.formats = core::ptr::addr_of!(skl_ccs_formats.0)
                as *const drm_format_info;
            __t21.format_count = ((core::mem::size_of::<[drm_format_info; 8]>() as u64)
                    / (core::mem::size_of::<drm_format_info>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_intel_fb_c_342>() as i32) as u64,
                ) as i32;
            __t21.plane_caps = (1u64 << 4i32 | 1u64 << 0i32) as u8;
            __t21.ccs = {
                let mut __t22: __SlateRecord_intel_fb_c_230 = unsafe {
                    core::mem::zeroed()
                };
                __t22.__slate_bits_0.__set_packed_aux_planes((1u64 << 1i32) as u8);
                __t22
            };
            __t21
        },
        {
            let mut __t23: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t23.modifier = (0x01i32 as u64) << 56i32 | 3u64 & 0x00ffffffffffffffu64;
            __t23.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 9u8,
                until: 11u8,
            };
            __t23.plane_caps = (1u64 << 5i32) as u8;
            __t23
        },
        {
            let mut __t24: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t24.modifier = (0x01i32 as u64) << 56i32 | 2u64 & 0x00ffffffffffffffu64;
            __t24.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 9u8,
                until: 13u8,
            };
            __t24.plane_caps = (1u64 << 4i32) as u8;
            __t24
        },
        {
            let mut __t25: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t25.modifier = (0x01i32 as u64) << 56i32 | 1u64 & 0x00ffffffffffffffu64;
            __t25.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 0u8,
                until: 29u8,
            };
            __t25.plane_caps = (1u64 << 3i32) as u8;
            __t25
        },
        {
            let mut __t26: intel_modifier_desc = unsafe { core::mem::zeroed() };
            __t26.modifier = (0i32 as u64) << 56i32 | 0u64 & 0x00ffffffffffffffu64;
            __t26.display_ver = __SlateRecord_intel_fb_c_216 {
                from: 0u8,
                until: 255u8,
            };
            __t26
        },
    ],
);

fn lookup_modifier_or_null(modifier: u64) -> *const intel_modifier_desc {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__177!() {
        if intel_modifiers.0[i as usize].modifier == modifier {
            return (core::ptr::addr_of!(intel_modifiers.0) as *const intel_modifier_desc)
                .wrapping_offset(i as isize);
        }
        i = i.wrapping_add(1);
    }
    core::ptr::null::<intel_modifier_desc>()
}

fn lookup_modifier(modifier: u64) -> *const intel_modifier_desc {
    let md: *const intel_modifier_desc = lookup_modifier_or_null(modifier);
    let mut __v0: i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(md) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "712: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 712b - ., 3; .popsection\n# {0}",
                const 712i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_lookup_modifier_1,
                sym __slate_asm_string_lookup_modifier_2,
                const 376i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "713: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 713b - ., 4; .popsection\n# {0}",
                const 713i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return (core::ptr::addr_of!(intel_modifiers.0) as *const intel_modifier_desc)
            .wrapping_offset(0 as isize);
    }
    md
}

fn lookup_format_info(
    formats: *const drm_format_info,
    num_formats: i32,
    format: u32,
) -> *const drm_format_info {
    for i in 0..num_formats {
        if (unsafe { (*formats.wrapping_offset(i as isize)).format }) == format {
            return formats.wrapping_offset(i as isize);
        }
    }
    core::ptr::null::<drm_format_info>()
}

#[unsafe(no_mangle)]
extern "C" fn intel_fb_modifier_to_tiling(fb_modifier: u64) -> u32 {
    let mut md: *const intel_modifier_desc = core::ptr::null();
    let mut tiling_caps: u8 = 0;
    md = lookup_modifier_or_null(fb_modifier);
    if ::slate_support::opaque_is_null(md) {
        return I915_TILING_NONE as u32;
    }
    tiling_caps = ((unsafe { (*lookup_modifier_or_null(fb_modifier)).plane_caps as u64 })
        & INTEL_PLANE_CAP_TILING_MASK!()) as u8;
    match tiling_caps as i32 {
        16 => {
            return I915_TILING_Y as u32;
        }
        8 => {
            return I915_TILING_X as u32;
        }
        0 | 32 | 64 => {
            return I915_TILING_NONE as u32;
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                        c"tiling_caps".as_ptr() as *mut u8,
                        tiling_caps as i64,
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
                        sym __slate_asm_string_intel_fb_modifier_to_tiling_2,
                        sym __slate_asm_string_intel_fb_modifier_to_tiling_3,
                        const 418i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v1 = bug;
                unsafe {
                    __v0
                        .unwrap()(
                        __v1,
                        c"tiling_caps".as_ptr() as *mut u8,
                        tiling_caps as i64,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            return I915_TILING_NONE as u32;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_714: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

/// intel_fb_get_format_info: Get a modifier specific format information
/// @pixel_format: pixel format
/// @modifier: modifier
///
/// Returns:
/// Returns the format information for @pixel_format specific to @modifier,
/// or %NULL if the modifier doesn't override the format.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.intel_fb.intel_fb_get_format_info")]
extern "C" fn intel_fb_get_format_info(
    pixel_format: u32,
    modifier: u64,
) -> *const drm_format_info {
    let md: *const intel_modifier_desc = lookup_modifier_or_null(modifier);
    if ::slate_support::opaque_is_null(md)
        || ::slate_support::opaque_is_null(unsafe { (*md).formats }) {
        return core::ptr::null::<drm_format_info>();
    }
    unsafe { lookup_format_info((*md).formats, (*md).format_count, pixel_format) }
}

fn plane_caps_contain_any(caps: u8, mask: u8) -> bool {
    (caps as i32) & (mask as i32) != 0
}

fn plane_caps_contain_all(caps: u8, mask: u8) -> bool {
    (caps as i32) & (mask as i32) == (mask as i32)
}

/// intel_fb_is_tiled_modifier: Check if a modifier is a tiled modifier type
/// @modifier: Modifier to check
///
/// Returns:
/// Returns %true if @modifier is a tiled modifier.
#[unsafe(no_mangle)]
extern "C" fn intel_fb_is_tiled_modifier(modifier: u64) -> bool {
    plane_caps_contain_any(
        unsafe { (*lookup_modifier(modifier)).plane_caps },
        INTEL_PLANE_CAP_TILING_MASK!() as u8,
    )
}

/// intel_fb_is_ccs_modifier: Check if a modifier is a CCS modifier type
/// @modifier: Modifier to check
///
/// Returns:
/// Returns %true if @modifier is a render, render with color clear or
/// media compression modifier.
#[unsafe(no_mangle)]
extern "C" fn intel_fb_is_ccs_modifier(modifier: u64) -> bool {
    plane_caps_contain_any(
        unsafe { (*lookup_modifier(modifier)).plane_caps },
        INTEL_PLANE_CAP_CCS_MASK!() as u8,
    )
}

/// intel_fb_is_rc_ccs_cc_modifier: Check if a modifier is an RC CCS CC modifier type
/// @modifier: Modifier to check
///
/// Returns:
/// Returns %true if @modifier is a render with color clear modifier.
#[unsafe(no_mangle)]
extern "C" fn intel_fb_is_rc_ccs_cc_modifier(modifier: u64) -> bool {
    plane_caps_contain_any(
        unsafe { (*lookup_modifier(modifier)).plane_caps },
        INTEL_PLANE_CAP_CCS_RC_CC!() as u8,
    )
}

/// intel_fb_is_mc_ccs_modifier: Check if a modifier is an MC CCS modifier type
/// @modifier: Modifier to check
///
/// Returns:
/// Returns %true if @modifier is a media compression modifier.
#[unsafe(no_mangle)]
extern "C" fn intel_fb_is_mc_ccs_modifier(modifier: u64) -> bool {
    plane_caps_contain_any(
        unsafe { (*lookup_modifier(modifier)).plane_caps },
        INTEL_PLANE_CAP_CCS_MC!() as u8,
    )
}

/// intel_fb_needs_64k_phys: Check if modifier requires 64k physical placement.
/// @modifier: Modifier to check
///
/// Returns:
/// Returns %true if @modifier requires 64k aligned physical pages.
#[unsafe(no_mangle)]
extern "C" fn intel_fb_needs_64k_phys(modifier: u64) -> bool {
    let md: *const intel_modifier_desc = lookup_modifier_or_null(modifier);
    if ::slate_support::opaque_is_null(md) {
        return false;
    }
    plane_caps_contain_any(
        unsafe { (*md).plane_caps },
        INTEL_PLANE_CAP_NEED64K_PHYS!() as u8,
    )
}

#[unsafe(no_mangle)]
extern "C" fn intel_fb_needs_cpu_access(fb: *const drm_framebuffer) -> bool {
    intel_fb_rc_ccs_cc_plane(fb) >= 0
}

/// intel_fb_is_tile4_modifier: Check if a modifier is a tile4 modifier type
/// @modifier: Modifier to check
///
/// Returns:
/// Returns %true if @modifier is a tile4 modifier.
#[unsafe(no_mangle)]
extern "C" fn intel_fb_is_tile4_modifier(modifier: u64) -> bool {
    plane_caps_contain_any(
        unsafe { (*lookup_modifier(modifier)).plane_caps },
        INTEL_PLANE_CAP_TILING_4!() as u8,
    )
}

fn check_modifier_display_ver_range(
    md: *const intel_modifier_desc,
    display_ver_from: u8,
    display_ver_until: u8,
) -> bool {
    (unsafe { (*md).display_ver.from as i32 }) <= (display_ver_until as i32)
        && (display_ver_from as i32) <= unsafe { (*md).display_ver.until as i32 }
}

fn plane_has_modifier(
    display: *mut intel_display,
    plane_caps: u8,
    md: *const intel_modifier_desc,
) -> bool {
    if !unsafe {
        IS_DISPLAY_VER__2!(display, (*md).display_ver.from, (*md).display_ver.until)
    } {
        return false;
    }
    if !plane_caps_contain_all(plane_caps, unsafe { (*md).plane_caps }) {
        return false;
    }
    // Separate AuxCCS and Flat CCS modifiers to be run only on platforms
    // where supported.
    if intel_fb_is_ccs_modifier(unsafe { (*md).modifier })
        && (unsafe { intel_parent_has_auxccs(display) as i32 })
            != (((unsafe { (*md).ccs.__slate_bits_0.__get_packed_aux_planes() as i32 })
                != 0) as i32) {
        return false;
    }
    if (unsafe { (*md).modifier }) == I915_FORMAT_MOD_4_TILED_BMG_CCS!()
        && ((DISPLAY_VER!(display) as i32) < 14
            || (unsafe {
                (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                    .__get_dgfx() as i32
            }) == 0) {
        return false;
    }
    if (unsafe { (*md).modifier }) == I915_FORMAT_MOD_4_TILED_LNL_CCS!()
        && ((DISPLAY_VER!(display) as i32) < 20
            || (unsafe {
                (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                    .__get_dgfx() as i32
            }) != 0) {
        return false;
    }
    true
}

/// intel_fb_plane_get_modifiers: Get the modifiers for the given platform and plane capabilities
/// @display: display instance
/// @plane_caps: capabilities for the plane the modifiers are queried for
///
/// Returns:
/// Returns the list of modifiers allowed by the @display platform and @plane_caps.
/// The caller must free the returned buffer.
#[unsafe(no_mangle)]
extern "C" fn intel_fb_plane_get_modifiers(
    display: *mut intel_display,
    plane_caps: u8,
) -> *mut u64 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut list: *mut u64 = core::ptr::null_mut();
    let mut p: *mut u64 = core::ptr::null_mut();
    let mut count: i32 = 1; // +1 for invalid modifier terminator
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__206!() {
        if plane_has_modifier(
            display,
            plane_caps,
            (core::ptr::addr_of!(intel_modifiers.0) as *const intel_modifier_desc)
                .wrapping_offset(i as isize),
        ) {
            count = count.wrapping_add(1);
        }
        i = i.wrapping_add(1);
    }
    let mut __v1: *mut ();
    let mut __v2: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = _kmalloc_array_noprof(
            count as u64,
            core::mem::size_of::<u64>() as u64,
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
        _res = _kmalloc_array_noprof(
            count as u64,
            core::mem::size_of::<u64>() as u64,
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
    list = __v1 as *mut u64;
    let mut __v5: i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(list) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                dev_name(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                c"drm_WARN_ON(!list)".as_ptr() as *mut u8,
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
                sym __slate_asm_string_intel_fb_plane_get_modifiers_8,
                sym __slate_asm_string_intel_fb_plane_get_modifiers_9,
                const 600i32,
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
                dev_driver_string(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                dev_name(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                c"drm_WARN_ON(!list)".as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __v5 = (__ret_warn_on != 0) as i64;
    if __v5 != 0 {
        return core::ptr::null_mut::<u64>();
    }
    p = list;
    i = 0;
    while (i as u64) < ARRAY_SIZE__2!() {
        if plane_has_modifier(
            display,
            plane_caps,
            (core::ptr::addr_of!(intel_modifiers.0) as *const intel_modifier_desc)
                .wrapping_offset(i as isize),
        ) {
            let __v10: *mut u64 = p;
            p = __v10.wrapping_offset(1 as isize);
            unsafe {
                *__v10 = intel_modifiers.0[i as usize].modifier;
            }
        }
        i = i.wrapping_add(1);
    }
    let __v12: *mut u64 = p;
    p = __v12.wrapping_offset(1 as isize);
    unsafe {
        *__v12 = DRM_FORMAT_MOD_INVALID!();
    }
    list
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_715: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

/// intel_fb_plane_supports_modifier: Determine if a modifier is supported by the given plane
/// @plane: Plane to check the modifier support for
/// @modifier: The modifier to check the support for
///
/// Returns:
/// %true if the @modifier is supported on @plane.
#[unsafe(no_mangle)]
extern "C" fn intel_fb_plane_supports_modifier(
    plane: *mut intel_plane,
    modifier: u64,
) -> bool {
    let mut i: i32 = 0;
    i = 0;
    while (i as u32) < unsafe { (*plane).base.modifier_count } {
        if (unsafe { *(*plane).base.modifiers.wrapping_offset(i as isize) })
            == modifier {
            return true;
        }
        i = i.wrapping_add(1);
    }
    false
}

fn format_is_yuv_semiplanar(
    md: *const intel_modifier_desc,
    info: *const drm_format_info,
) -> bool {
    if !unsafe { (*info).is_yuv } {
        return false;
    }
    if (unsafe {
        hweight8__2!((*md).ccs.__slate_bits_1.__get_planar_aux_planes() as i32)
    }) == 2 {
        return (unsafe { (*info).num_planes as i32 }) == 4;
    } else {
        return (unsafe { (*info).num_planes as i32 }) == 2;
    }
}

/// intel_format_info_is_yuv_semiplanar: Check if the given format is YUV semiplanar
/// @info: format to check
/// @modifier: modifier used with the format
///
/// Returns:
/// %true if @info / @modifier is YUV semiplanar.
#[unsafe(no_mangle)]
extern "C" fn intel_format_info_is_yuv_semiplanar(
    info: *const drm_format_info,
    modifier: u64,
) -> bool {
    format_is_yuv_semiplanar(lookup_modifier(modifier), info)
}

fn ccs_aux_plane_mask(
    md: *const intel_modifier_desc,
    format: *const drm_format_info,
) -> u8 {
    if format_is_yuv_semiplanar(md, format) {
        return unsafe { (*md).ccs.__slate_bits_1.__get_planar_aux_planes() };
    } else {
        return unsafe { (*md).ccs.__slate_bits_0.__get_packed_aux_planes() };
    }
}

/// intel_fb_is_ccs_aux_plane: Check if a framebuffer color plane is a CCS AUX plane
/// @fb: Framebuffer
/// @color_plane: color plane index to check
///
/// Returns:
/// Returns %true if @fb's color plane at index @color_plane is a CCS AUX plane.
#[unsafe(no_mangle)]
extern "C" fn intel_fb_is_ccs_aux_plane(
    fb: *const drm_framebuffer,
    color_plane: i32,
) -> bool {
    let md: *const intel_modifier_desc = lookup_modifier(unsafe { (*fb).modifier });
    (ccs_aux_plane_mask(md, unsafe { (*fb).format }) as u64) & BIT!(color_plane) != 0
}

/// intel_fb_is_gen12_ccs_aux_plane: Check if a framebuffer color plane is a GEN12 CCS AUX plane
/// @fb: Framebuffer
/// @color_plane: color plane index to check
///
/// Returns:
/// Returns %true if @fb's color plane at index @color_plane is a GEN12 CCS AUX plane.
fn intel_fb_is_gen12_ccs_aux_plane(
    fb: *const drm_framebuffer,
    color_plane: i32,
) -> bool {
    let md: *const intel_modifier_desc = lookup_modifier(unsafe { (*fb).modifier });
    check_modifier_display_ver_range(md, 12u8, 14u8)
        && (ccs_aux_plane_mask(md, unsafe { (*fb).format }) as u64) & BIT!(color_plane)
            != 0
}

/// intel_fb_rc_ccs_cc_plane: Get the CCS CC color plane index for a framebuffer
/// @fb: Framebuffer
///
/// Returns:
/// Returns the index of the color clear plane for @fb, or -1 if @fb is not a
/// framebuffer using a render compression/color clear modifier.
#[unsafe(no_mangle)]
extern "C" fn intel_fb_rc_ccs_cc_plane(fb: *const drm_framebuffer) -> i32 {
    let md: *const intel_modifier_desc = lookup_modifier(unsafe { (*fb).modifier });
    if (unsafe { (*md).ccs.__slate_bits_0.__get_cc_planes() as i32 }) == 0 {
        return -1;
    }
    let __ret_warn_on: i32 = ((unsafe {
        hweight8__2!((*md).ccs.__slate_bits_0.__get_cc_planes() as i32)
    }) > 1) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev((*fb).dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev((*fb).dev as *const drm_device) as *const device),
                c"drm_WARN_ON_ONCE((__builtin_constant_p(md->ccs.cc_planes) ? ((unsigned int) ((!!((md->ccs.cc_planes) & (1ULL << 0))) + (!!((md->ccs.cc_planes) & (1ULL << 1))) + (!!((md->ccs.cc_planes) & (1ULL << 2))) + (!!((md->ccs.cc_planes) & (1ULL << 3))) + (!!((md->ccs.cc_planes) & (1ULL << 4))) + (!!((md->ccs.cc_planes) & (1ULL << 5))) + (!!((md->ccs.cc_planes) & (1ULL << 6))) + (!!((md->ccs.cc_planes) & (1ULL << 7))))) : __arch_hweight8(md->ccs.cc_planes)) > 1)"
                    .as_ptr() as *mut u8,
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
                sym __slate_asm_string_intel_fb_rc_ccs_cc_plane_3,
                sym __slate_asm_string_intel_fb_rc_ccs_cc_plane_4,
                const 713i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v2 = bug;
        unsafe {
            __v1
                .unwrap()(
                __v2,
                dev_driver_string(
                    __drm_to_dev((*fb).dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev((*fb).dev as *const drm_device) as *const device),
                c"drm_WARN_ON_ONCE((__builtin_constant_p(md->ccs.cc_planes) ? ((unsigned int) ((!!((md->ccs.cc_planes) & (1ULL << 0))) + (!!((md->ccs.cc_planes) & (1ULL << 1))) + (!!((md->ccs.cc_planes) & (1ULL << 2))) + (!!((md->ccs.cc_planes) & (1ULL << 3))) + (!!((md->ccs.cc_planes) & (1ULL << 4))) + (!!((md->ccs.cc_planes) & (1ULL << 5))) + (!!((md->ccs.cc_planes) & (1ULL << 6))) + (!!((md->ccs.cc_planes) & (1ULL << 7))))) : __arch_hweight8(md->ccs.cc_planes)) > 1)"
                    .as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __ret_warn_on;
    unsafe { ilog2__3!((*md).ccs.__slate_bits_0.__get_cc_planes() as i32) }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_716: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn is_gen12_ccs_cc_plane(fb: *const drm_framebuffer, color_plane: i32) -> bool {
    intel_fb_rc_ccs_cc_plane(fb) == color_plane
}

#[unsafe(no_mangle)]
extern "C" fn is_surface_linear(fb: *const drm_framebuffer, color_plane: i32) -> bool {
    let __v0: bool = (unsafe { (*fb).modifier }) == DRM_FORMAT_MOD_LINEAR!()
        || intel_fb_is_gen12_ccs_aux_plane(fb, color_plane);
    __v0 || is_gen12_ccs_cc_plane(fb, color_plane)
}

#[unsafe(no_mangle)]
extern "C" fn main_to_ccs_plane(fb: *const drm_framebuffer, main_plane: i32) -> i32 {
    let __ret_warn_on: i32 = (!intel_fb_is_ccs_modifier(unsafe { (*fb).modifier })
        || main_plane != 0
            && main_plane >= (unsafe { (*(*fb).format).num_planes as i32 }) / 2) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev((*fb).dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev((*fb).dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!intel_fb_is_ccs_modifier(fb->modifier) || (main_plane && main_plane >= fb->format->num_planes / 2))"
                    .as_ptr() as *mut u8,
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
                sym __slate_asm_string_main_to_ccs_plane_2,
                sym __slate_asm_string_main_to_ccs_plane_3,
                const 733i32,
                const 2321i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe {
            __v0
                .unwrap()(
                __v1,
                dev_driver_string(
                    __drm_to_dev((*fb).dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev((*fb).dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!intel_fb_is_ccs_modifier(fb->modifier) || (main_plane && main_plane >= fb->format->num_planes / 2))"
                    .as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    (__ret_warn_on != 0) as i64;
    ((unsafe { (*(*fb).format).num_planes as i32 }) / 2).wrapping_add(main_plane)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_717: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[unsafe(no_mangle)]
extern "C" fn skl_ccs_to_main_plane(fb: *const drm_framebuffer, ccs_plane: i32) -> i32 {
    let __ret_warn_on: i32 = (!intel_fb_is_ccs_modifier(unsafe { (*fb).modifier })
        || ccs_plane < (unsafe { (*(*fb).format).num_planes as i32 }) / 2) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev((*fb).dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev((*fb).dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!intel_fb_is_ccs_modifier(fb->modifier) || ccs_plane < fb->format->num_planes / 2)"
                    .as_ptr() as *mut u8,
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
                sym __slate_asm_string_skl_ccs_to_main_plane_2,
                sym __slate_asm_string_skl_ccs_to_main_plane_3,
                const 741i32,
                const 2321i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe {
            __v0
                .unwrap()(
                __v1,
                dev_driver_string(
                    __drm_to_dev((*fb).dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev((*fb).dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!intel_fb_is_ccs_modifier(fb->modifier) || ccs_plane < fb->format->num_planes / 2)"
                    .as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    (__ret_warn_on != 0) as i64;
    if is_gen12_ccs_cc_plane(fb, ccs_plane) {
        return 0;
    }
    ccs_plane.wrapping_sub((unsafe { (*(*fb).format).num_planes as i32 }) / 2)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_718: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn gen12_ccs_aux_stride(fb: *mut intel_framebuffer, ccs_plane: i32) -> u32 {
    let main_plane: i32 = skl_ccs_to_main_plane(
        unsafe { core::ptr::addr_of_mut!((*fb).base) as *const drm_framebuffer },
        ccs_plane,
    );
    let main_stride: u32 = unsafe {
        *(*fb).base.pitches.as_mut_ptr().wrapping_offset(main_plane as isize)
    };
    let main_tile_width: u32 = intel_tile_width_bytes(
        unsafe { core::ptr::addr_of_mut!((*fb).base) as *const drm_framebuffer },
        main_plane,
    );
    (main_stride.wrapping_add(4u32.wrapping_mul(main_tile_width)).wrapping_sub(1)
            / 4u32.wrapping_mul(main_tile_width))
        .wrapping_mul(64)
}

#[unsafe(no_mangle)]
extern "C" fn skl_main_to_aux_plane(fb: *const drm_framebuffer, main_plane: i32) -> i32 {
    let md: *const intel_modifier_desc = lookup_modifier(unsafe { (*fb).modifier });
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).dev) };
    if (unsafe {
        ((*md).ccs.__slate_bits_0.__get_packed_aux_planes() as i32)
            | ((*md).ccs.__slate_bits_1.__get_planar_aux_planes() as i32)
    }) != 0 {
        return main_to_ccs_plane(fb, main_plane);
    } else {
        if (DISPLAY_VER!(display) as i32) < 11
            && format_is_yuv_semiplanar(md, unsafe { (*fb).format }) {
            return 1;
        } else {
            return 0;
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn intel_tile_size(display: *mut intel_display) -> u32 {
    (if (DISPLAY_VER!(display) as i32) == 2 { 2048i32 } else { 4096i32 }) as u32
}

#[unsafe(no_mangle)]
extern "C" fn intel_tile_width_bytes(
    fb: *const drm_framebuffer,
    color_plane: i32,
) -> u32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).dev) };
    let cpp: u32 = unsafe {
        *(*(*fb).format).__slate_anon_3.cpp
            .as_ptr()
            .wrapping_offset(color_plane as isize) as u32
    };
    match unsafe { (*fb).modifier } {
        0 => {
            return intel_tile_size(display);
        }
        72057594037927937 => {
            if (DISPLAY_VER!(display) as i32) == 2 {
                return 128;
            } else {
                return 512;
            }
            return 128;
            // Each 4K tile consists of 64B(8*8) subtiles, with
            // same shape as Y Tile(i.e 4*16B OWords)
        }
        72057594037927945..=72057594037927948 | 72057594037927952
            | 72057594037927953 => {
            return 128;
            // Each 4K tile consists of 64B(8*8) subtiles, with
            // same shape as Y Tile(i.e 4*16B OWords)
        }
        72057594037927940 => {
            if intel_fb_is_ccs_aux_plane(fb, color_plane) {
                return 128;
            }
            if intel_fb_is_ccs_aux_plane(fb, color_plane)
                || is_gen12_ccs_cc_plane(fb, color_plane) {
                return 64;
            }
            if HAS_128B_Y_TILING!(display) {
                return 128;
            } else {
                return 512;
            }
            if intel_fb_is_ccs_aux_plane(fb, color_plane) {
                return 128;
            }
            match cpp {
                1 => {
                    return 64;
                }
                2 | 4 => {
                    return 128;
                }
                8 | 16 => {
                    return 256;
                }
                _ => {
                    let __ret_warn_on: i32 = true as i32;
                    if unlikely!(__ret_warn_on) != 0 {
                        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                            | 1i32 << 4i32;
                        unsafe {
                            __WARN_validate_printf(
                                c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                                c"cpp".as_ptr() as *mut u8,
                                cpp as i64,
                            )
                        };
                        let mut __t1: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                        __t1 = unsafe {
                            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                                __SCT__WARN_trap as *const (),
                            )
                        };
                        let mut __t2: *mut bug_entry;
                        let mut bug: *mut bug_entry = core::ptr::null_mut();
                        unsafe {
                            core::arch::asm!(
                                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                                lateout(reg) bug,
                                sym __slate_asm_string_intel_tile_width_bytes_3,
                                sym __slate_asm_string_intel_tile_width_bytes_4,
                                const 836i32,
                                const 2321i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                        }
                        __t2 = bug;
                        unsafe {
                            __t1.unwrap()(__t2, c"cpp".as_ptr() as *mut u8, cpp as i64)
                        };
                        unsafe {
                            core::arch::asm!("", options(att_syntax));
                        }
                    }
                    (__ret_warn_on != 0) as i64;
                    return cpp;
                }
            }
        }
        72057594037927942..=72057594037927944
            | 72057594037927949..=72057594037927951 => {
            if intel_fb_is_ccs_aux_plane(fb, color_plane)
                || is_gen12_ccs_cc_plane(fb, color_plane) {
                return 64;
            }
            if HAS_128B_Y_TILING!(display) {
                return 128;
            } else {
                return 512;
            }
            if intel_fb_is_ccs_aux_plane(fb, color_plane) {
                return 128;
            }
            match cpp {
                1 => {
                    return 64;
                }
                2 | 4 => {
                    return 128;
                }
                8 | 16 => {
                    return 256;
                }
                _ => {
                    let __ret_warn_on: i32 = true as i32;
                    if unlikely!(__ret_warn_on) != 0 {
                        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                            | 1i32 << 4i32;
                        unsafe {
                            __WARN_validate_printf(
                                c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                                c"cpp".as_ptr() as *mut u8,
                                cpp as i64,
                            )
                        };
                        let mut __t3: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                        __t3 = unsafe {
                            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                                __SCT__WARN_trap as *const (),
                            )
                        };
                        let mut __t4: *mut bug_entry;
                        let mut bug: *mut bug_entry = core::ptr::null_mut();
                        unsafe {
                            core::arch::asm!(
                                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                                lateout(reg) bug,
                                sym __slate_asm_string_intel_tile_width_bytes_3,
                                sym __slate_asm_string_intel_tile_width_bytes_4,
                                const 836i32,
                                const 2321i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                        }
                        __t4 = bug;
                        unsafe {
                            __t3.unwrap()(__t4, c"cpp".as_ptr() as *mut u8, cpp as i64)
                        };
                        unsafe {
                            core::arch::asm!("", options(att_syntax));
                        }
                    }
                    (__ret_warn_on != 0) as i64;
                    return cpp;
                }
            }
        }
        72057594037927938 => {
            if HAS_128B_Y_TILING!(display) {
                return 128;
            } else {
                return 512;
            }
            if intel_fb_is_ccs_aux_plane(fb, color_plane) {
                return 128;
            }
            match cpp {
                1 => {
                    return 64;
                }
                2 | 4 => {
                    return 128;
                }
                8 | 16 => {
                    return 256;
                }
                _ => {
                    let __ret_warn_on: i32 = true as i32;
                    if unlikely!(__ret_warn_on) != 0 {
                        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                            | 1i32 << 4i32;
                        unsafe {
                            __WARN_validate_printf(
                                c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                                c"cpp".as_ptr() as *mut u8,
                                cpp as i64,
                            )
                        };
                        let mut __t5: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                        __t5 = unsafe {
                            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                                __SCT__WARN_trap as *const (),
                            )
                        };
                        let mut __t6: *mut bug_entry;
                        let mut bug: *mut bug_entry = core::ptr::null_mut();
                        unsafe {
                            core::arch::asm!(
                                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                                lateout(reg) bug,
                                sym __slate_asm_string_intel_tile_width_bytes_3,
                                sym __slate_asm_string_intel_tile_width_bytes_4,
                                const 836i32,
                                const 2321i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                        }
                        __t6 = bug;
                        unsafe {
                            __t5.unwrap()(__t6, c"cpp".as_ptr() as *mut u8, cpp as i64)
                        };
                        unsafe {
                            core::arch::asm!("", options(att_syntax));
                        }
                    }
                    (__ret_warn_on != 0) as i64;
                    return cpp;
                }
            }
        }
        72057594037927941 => {
            if intel_fb_is_ccs_aux_plane(fb, color_plane) {
                return 128;
            }
            match cpp {
                1 => {
                    return 64;
                }
                2 | 4 => {
                    return 128;
                }
                8 | 16 => {
                    return 256;
                }
                _ => {
                    let __ret_warn_on: i32 = true as i32;
                    if unlikely!(__ret_warn_on) != 0 {
                        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                            | 1i32 << 4i32;
                        unsafe {
                            __WARN_validate_printf(
                                c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                                c"cpp".as_ptr() as *mut u8,
                                cpp as i64,
                            )
                        };
                        let mut __t7: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                        __t7 = unsafe {
                            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                                __SCT__WARN_trap as *const (),
                            )
                        };
                        let mut __t8: *mut bug_entry;
                        let mut bug: *mut bug_entry = core::ptr::null_mut();
                        unsafe {
                            core::arch::asm!(
                                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                                lateout(reg) bug,
                                sym __slate_asm_string_intel_tile_width_bytes_3,
                                sym __slate_asm_string_intel_tile_width_bytes_4,
                                const 836i32,
                                const 2321i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                        }
                        __t8 = bug;
                        unsafe {
                            __t7.unwrap()(__t8, c"cpp".as_ptr() as *mut u8, cpp as i64)
                        };
                        unsafe {
                            core::arch::asm!("", options(att_syntax));
                        }
                    }
                    (__ret_warn_on != 0) as i64;
                    return cpp;
                }
            }
        }
        72057594037927939 => {
            match cpp {
                1 => {
                    return 64;
                }
                2 | 4 => {
                    return 128;
                }
                8 | 16 => {
                    return 256;
                }
                _ => {
                    let __ret_warn_on: i32 = true as i32;
                    if unlikely!(__ret_warn_on) != 0 {
                        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                            | 1i32 << 4i32;
                        unsafe {
                            __WARN_validate_printf(
                                c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                                c"cpp".as_ptr() as *mut u8,
                                cpp as i64,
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
                                sym __slate_asm_string_intel_tile_width_bytes_3,
                                sym __slate_asm_string_intel_tile_width_bytes_4,
                                const 836i32,
                                const 2321i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                        }
                        __v2 = bug;
                        unsafe {
                            __v1.unwrap()(__v2, c"cpp".as_ptr() as *mut u8, cpp as i64)
                        };
                        unsafe {
                            core::arch::asm!("", options(att_syntax));
                        }
                    }
                    (__ret_warn_on != 0) as i64;
                    return cpp;
                }
            }
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
                unsafe {
                    __WARN_validate_printf(
                        c"Missing case (%s == %ld)\n".as_ptr() as *const u8,
                        c"fb->modifier".as_ptr() as *mut u8,
                        (*fb).modifier as i64,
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
                        sym __slate_asm_string_intel_tile_width_bytes_9,
                        sym __slate_asm_string_intel_tile_width_bytes_10,
                        const 841i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v8 = bug;
                unsafe {
                    __v7
                        .unwrap()(
                        __v8,
                        c"fb->modifier".as_ptr() as *mut u8,
                        (*fb).modifier as i64,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            return cpp;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_719: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_720: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[unsafe(no_mangle)]
extern "C" fn intel_tile_height(fb: *const drm_framebuffer, color_plane: i32) -> u32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).dev) };
    intel_tile_size(display) / intel_tile_width_bytes(fb, color_plane)
}

/// Return the tile dimensions in pixel units, based on the (2 or 4 kbyte) GTT
/// page tile size.
fn intel_tile_dims(
    fb: *const drm_framebuffer,
    color_plane: i32,
    tile_width: *mut u32,
    tile_height: *mut u32,
) {
    let tile_width_bytes: u32 = intel_tile_width_bytes(fb, color_plane);
    let cpp: u32 = unsafe {
        *(*(*fb).format).__slate_anon_3.cpp
            .as_ptr()
            .wrapping_offset(color_plane as isize) as u32
    };
    unsafe {
        *tile_width = tile_width_bytes / cpp;
        *tile_height = intel_tile_height(fb, color_plane);
    }
}

/// Return the tile dimensions in pixel units, based on the tile block size.
/// The block covers the full GTT page sized tile on all tiled surfaces and
/// it's a 64 byte portion of the tile on TGL+ CCS surfaces.
fn intel_tile_block_dims(
    fb: *const drm_framebuffer,
    color_plane: i32,
    tile_width: *mut u32,
    tile_height: *mut u32,
) {
    intel_tile_dims(fb, color_plane, tile_width, tile_height);
    if intel_fb_is_gen12_ccs_aux_plane(fb, color_plane) {
        unsafe {
            *tile_height = 1;
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn intel_fb_align_height(
    fb: *const drm_framebuffer,
    color_plane: i32,
    height: u32,
) -> u32 {
    let tile_height: u32 = intel_tile_height(fb, color_plane);
    ALIGN__2!(height, tile_height)
}

#[unsafe(no_mangle)]
extern "C" fn intel_fb_modifier_uses_dpt(
    display: *mut intel_display,
    modifier: u64,
) -> bool {
    HAS_DPT!(display) && modifier != DRM_FORMAT_MOD_LINEAR!()
}

#[unsafe(no_mangle)]
extern "C" fn intel_fb_uses_dpt(fb: *const drm_framebuffer) -> bool {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).dev) };
    (unsafe { (*display).params.enable_dpt })
        && intel_fb_modifier_uses_dpt(display, unsafe { (*fb).modifier })
}

#[unsafe(no_mangle)]
extern "C" fn intel_fb_plane_get_subsampling(
    hsub: *mut i32,
    vsub: *mut i32,
    fb: *const drm_framebuffer,
    color_plane: i32,
) {
    let mut main_plane: i32 = 0;
    if color_plane == 0 {
        unsafe {
            *hsub = 1;
            *vsub = 1;
        }
        return;
    }
    // TODO: Deduct the subsampling from the char block for all CCS
    // formats and planes.
    if !intel_fb_is_gen12_ccs_aux_plane(fb, color_plane) {
        unsafe {
            *hsub = (*(*fb).format).hsub as i32;
            *vsub = (*(*fb).format).vsub as i32;
        }
        return;
    }
    main_plane = skl_ccs_to_main_plane(fb, color_plane);
    unsafe {
        *hsub = (drm_format_info_block_width((*fb).format, color_plane)
            / drm_format_info_block_width((*fb).format, main_plane)) as i32;
    }
    // The min stride check in the core framebuffer_check() function
    // assumes that format->hsub applies to every plane except for the
    // first plane. That's incorrect for the CCS AUX plane of the first
    // plane, but for the above check to pass we must define the block
    // width with that subsampling applied to it. Adjust the width here
    // accordingly, so we can calculate the actual subsampling factor.
    if main_plane == 0 {
        unsafe {
            *hsub = (*hsub).wrapping_mul((*(*fb).format).hsub as i32);
        }
    }
    unsafe {
        *vsub = 32;
    }
}

fn intel_fb_plane_dims(
    fb: *const intel_framebuffer,
    color_plane: i32,
    w: *mut i32,
    h: *mut i32,
) {
    let main_plane: i32 = if intel_fb_is_ccs_aux_plane(
        unsafe { core::ptr::addr_of!((*fb).base) },
        color_plane,
    ) {
        skl_ccs_to_main_plane(unsafe { core::ptr::addr_of!((*fb).base) }, color_plane)
    } else {
        0
    };
    let main_width: u32 = unsafe { (*fb).base.width };
    let main_height: u32 = unsafe { (*fb).base.height };
    let mut main_hsub: i32 = 0;
    let mut main_vsub: i32 = 0;
    let mut hsub: i32 = 0;
    let mut vsub: i32 = 0;
    intel_fb_plane_get_subsampling(
        core::ptr::addr_of_mut!(main_hsub),
        core::ptr::addr_of_mut!(main_vsub),
        unsafe { core::ptr::addr_of!((*fb).base) },
        main_plane,
    );
    intel_fb_plane_get_subsampling(
        core::ptr::addr_of_mut!(hsub),
        core::ptr::addr_of_mut!(vsub),
        unsafe { core::ptr::addr_of!((*fb).base) },
        color_plane,
    );
    unsafe {
        *w = (main_width
            .wrapping_add(main_hsub.wrapping_mul(hsub) as u32)
            .wrapping_sub(1) / (main_hsub.wrapping_mul(hsub) as u32)) as i32;
        *h = (main_height
            .wrapping_add(main_vsub.wrapping_mul(vsub) as u32)
            .wrapping_sub(1) / (main_vsub.wrapping_mul(vsub) as u32)) as i32;
    }
}

fn intel_adjust_tile_offset(
    x: *mut i32,
    y: *mut i32,
    tile_width: u32,
    tile_height: u32,
    tile_size: u32,
    pitch_tiles: u32,
    old_offset: u32,
    new_offset: u32,
) -> u32 {
    let pitch_pixels: u32 = pitch_tiles.wrapping_mul(tile_width);
    let mut tiles: u32 = 0;
    let __ret_warn_on: i32 = (old_offset & tile_size.wrapping_sub(1) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "721: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 721b - ., 3; .popsection\n# {0}",
                const 721i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_intel_adjust_tile_offset_0,
                sym __slate_asm_string_intel_adjust_tile_offset_1,
                const 975i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "722: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 722b - ., 4; .popsection\n# {0}",
                const 722i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let __ret_warn_on: i32 = (new_offset & tile_size.wrapping_sub(1) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "723: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 723b - ., 3; .popsection\n# {0}",
                const 723i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_intel_adjust_tile_offset_2,
                sym __slate_asm_string_intel_adjust_tile_offset_3,
                const 976i32,
                const 2305i32,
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
    (__ret_warn_on != 0) as i64;
    let __ret_warn_on: i32 = (new_offset > old_offset) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "725: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 725b - ., 3; .popsection\n# {0}",
                const 725i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_intel_adjust_tile_offset_4,
                sym __slate_asm_string_intel_adjust_tile_offset_5,
                const 977i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "726: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 726b - ., 4; .popsection\n# {0}",
                const 726i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    tiles = old_offset.wrapping_sub(new_offset) / tile_size;
    unsafe {
        *y = (*y as u32).wrapping_add((tiles / pitch_tiles).wrapping_mul(tile_height))
            as i32;
        *x = (*x as u32).wrapping_add((tiles % pitch_tiles).wrapping_mul(tile_width))
            as i32;
    }
    // minimize x in case it got needlessly big
    unsafe {
        *y = (*y as u32)
            .wrapping_add(((*x as u32) / pitch_pixels).wrapping_mul(tile_height)) as i32;
        *x = ((*x as u32) % pitch_pixels) as i32;
    }
    new_offset
}

fn intel_adjust_linear_offset(
    x: *mut i32,
    y: *mut i32,
    cpp: u32,
    pitch: u32,
    mut old_offset: u32,
    new_offset: u32,
) -> u32 {
    old_offset = old_offset
        .wrapping_add(
            unsafe {
                (*y as u32)
                    .wrapping_mul(pitch)
                    .wrapping_add((*x as u32).wrapping_mul(cpp))
            },
        );
    unsafe {
        *y = (old_offset.wrapping_sub(new_offset) / pitch) as i32;
        *x = (old_offset
            .wrapping_sub(new_offset)
            .wrapping_sub((*y as u32).wrapping_mul(pitch)) / cpp) as i32;
    }
    new_offset
}

fn intel_adjust_aligned_offset(
    x: *mut i32,
    y: *mut i32,
    fb: *const drm_framebuffer,
    color_plane: i32,
    rotation: u32,
    pitch: u32,
    old_offset: u32,
    new_offset: u32,
) -> u32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).dev) };
    let cpp: u32 = unsafe {
        *(*(*fb).format).__slate_anon_3.cpp
            .as_ptr()
            .wrapping_offset(color_plane as isize) as u32
    };
    let __ret_warn_on: i32 = (new_offset > old_offset) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                dev_name(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                c"drm_WARN_ON(new_offset > old_offset)".as_ptr() as *mut u8,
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
                sym __slate_asm_string_intel_adjust_aligned_offset_3,
                sym __slate_asm_string_intel_adjust_aligned_offset_4,
                const 1015i32,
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
                dev_driver_string(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                dev_name(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                c"drm_WARN_ON(new_offset > old_offset)".as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    (__ret_warn_on != 0) as i64;
    if !is_surface_linear(fb, color_plane) {
        let mut tile_size: u32 = 0;
        let mut tile_width: u32 = 0;
        let mut tile_height: u32 = 0;
        let mut pitch_tiles: u32 = 0;
        tile_size = intel_tile_size(display);
        intel_tile_dims(
            fb,
            color_plane,
            core::ptr::addr_of_mut!(tile_width),
            core::ptr::addr_of_mut!(tile_height),
        );
        if drm_rotation_90_or_270(rotation) {
            pitch_tiles = pitch / tile_height;
            swap!(tile_width, tile_height);
        } else {
            pitch_tiles = pitch / tile_width.wrapping_mul(cpp);
        }
        intel_adjust_tile_offset(
            x,
            y,
            tile_width,
            tile_height,
            tile_size,
            pitch_tiles,
            old_offset,
            new_offset,
        );
    } else {
        intel_adjust_linear_offset(x, y, cpp, pitch, old_offset, new_offset);
    }
    new_offset
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_727: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

/// Adjust the tile offset by moving the difference into
/// the x/y offsets.
#[unsafe(no_mangle)]
extern "C" fn intel_plane_adjust_aligned_offset(
    x: *mut i32,
    y: *mut i32,
    plane_state: *const intel_plane_state,
    color_plane: i32,
    old_offset: u32,
    new_offset: u32,
) -> u32 {
    unsafe {
        intel_adjust_aligned_offset(
            x,
            y,
            (*plane_state).hw.fb as *const drm_framebuffer,
            color_plane,
            (*plane_state).hw.rotation,
            (*(*plane_state).view.color_plane
                .as_ptr()
                .wrapping_offset(color_plane as isize)).mapping_stride,
            old_offset,
            new_offset,
        )
    }
}

/// Computes the aligned offset to the base tile and adjusts
/// x, y. bytes per pixel is assumed to be a power-of-two.
///
/// In the 90/270 rotated case, x and y are assumed
/// to be already rotated to match the rotated GTT view, and
/// pitch is the tile_height aligned framebuffer height.
///
/// This function is used when computing the derived information
/// under intel_framebuffer, so using any of that information
/// here is not allowed. Anything under drm_framebuffer can be
/// used. This is why the user has to pass in the pitch since it
/// is specified in the rotated orientation.
fn intel_compute_aligned_offset(
    display: *mut intel_display,
    x: *mut i32,
    y: *mut i32,
    fb: *const drm_framebuffer,
    color_plane: i32,
    pitch: u32,
    rotation: u32,
    alignment: u32,
) -> u32 {
    let cpp: u32 = unsafe {
        *(*(*fb).format).__slate_anon_3.cpp
            .as_ptr()
            .wrapping_offset(color_plane as isize) as u32
    };
    let mut offset: u32 = 0;
    let mut offset_aligned: u32 = 0;
    if !is_surface_linear(fb, color_plane) {
        let mut tile_size: u32 = 0;
        let mut tile_width: u32 = 0;
        let mut tile_height: u32 = 0;
        let mut tile_rows: u32 = 0;
        let mut tiles: u32 = 0;
        let mut pitch_tiles: u32 = 0;
        tile_size = intel_tile_size(display);
        intel_tile_dims(
            fb,
            color_plane,
            core::ptr::addr_of_mut!(tile_width),
            core::ptr::addr_of_mut!(tile_height),
        );
        if drm_rotation_90_or_270(rotation) {
            pitch_tiles = pitch / tile_height;
            swap!(tile_width, tile_height);
        } else {
            pitch_tiles = pitch / tile_width.wrapping_mul(cpp);
        }
        tile_rows = (unsafe { *y as u32 }) / tile_height;
        unsafe {
            *y = ((*y as u32) % tile_height) as i32;
        }
        tiles = (unsafe { *x as u32 }) / tile_width;
        unsafe {
            *x = ((*x as u32) % tile_width) as i32;
        }
        offset = tile_rows
            .wrapping_mul(pitch_tiles)
            .wrapping_add(tiles)
            .wrapping_mul(tile_size);
        offset_aligned = offset;
        if alignment != 0 {
            offset_aligned = rounddown__2!(offset_aligned, alignment);
        }
        intel_adjust_tile_offset(
            x,
            y,
            tile_width,
            tile_height,
            tile_size,
            pitch_tiles,
            offset,
            offset_aligned,
        );
    } else {
        offset = unsafe {
            (*y as u32).wrapping_mul(pitch).wrapping_add((*x as u32).wrapping_mul(cpp))
        };
        offset_aligned = offset;
        if alignment != 0 {
            offset_aligned = rounddown__2!(offset_aligned, alignment);
            unsafe {
                *y = (offset % alignment / pitch) as i32;
                *x = ((offset % alignment).wrapping_sub((*y as u32).wrapping_mul(pitch))
                    / cpp) as i32;
            }
        } else {
            unsafe {
                *x = 0;
                *y = 0;
            }
        }
    }
    offset_aligned
}

#[unsafe(no_mangle)]
extern "C" fn intel_plane_compute_aligned_offset(
    x: *mut i32,
    y: *mut i32,
    plane_state: *const intel_plane_state,
    color_plane: i32,
) -> u32 {
    let display: *mut intel_display = to_intel_display__7!(plane_state);
    let plane: *mut intel_plane = unsafe { to_intel_plane!((*plane_state).uapi.plane) };
    let fb: *const drm_framebuffer = unsafe {
        (*plane_state).hw.fb as *const drm_framebuffer
    };
    let rotation: u32 = unsafe { (*plane_state).hw.rotation };
    let pitch: u32 = unsafe {
        (*(*plane_state).view.color_plane
            .as_ptr()
            .wrapping_offset(color_plane as isize)).mapping_stride
    };
    let alignment: u32 = unsafe {
        (*plane).min_alignment.unwrap()(plane, fb, color_plane)
    };
    intel_compute_aligned_offset(
        display,
        x,
        y,
        fb,
        color_plane,
        pitch,
        rotation,
        alignment,
    )
}

/// Convert the fb->offset[] into x/y offsets
fn intel_fb_offset_to_xy(
    x: *mut i32,
    y: *mut i32,
    fb: *const drm_framebuffer,
    color_plane: i32,
) -> i32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).dev) };
    let mut height: u32 = 0;
    let mut alignment: u32 = 0;
    let mut unused: u32 = 0;
    if (unsafe { (*fb).modifier }) != DRM_FORMAT_MOD_LINEAR!() {
        alignment = intel_tile_size(display);
    } else {
        alignment = 0;
    }
    if alignment != 0
        && (unsafe { *(*fb).offsets.as_ptr().wrapping_offset(color_plane as isize) })
            % alignment != 0 {
        unsafe {
            drm_dbg_kms__3!(
                (*display).drm,
                c"Misaligned offset 0x%08x for color plane %d\n".as_ptr() as *mut u8,
                *(*fb).offsets.as_ptr().wrapping_offset(color_plane as isize),
                color_plane
            );
        }
        return EINVAL.wrapping_neg();
    }
    height = unsafe {
        drm_format_info_plane_height((*fb).format, (*fb).height as i32, color_plane)
            as u32
    };
    height = ALIGN__2!(height, intel_tile_height(fb, color_plane));
    // Catch potential overflows early
    if unsafe {
        check_add_overflow__2!(
            mul_u32_u32(
                height,
                *(*fb).pitches.as_ptr().wrapping_offset(color_plane as isize),
            ),
            *(*fb).offsets.as_ptr().wrapping_offset(color_plane as isize),
            core::ptr::addr_of_mut!(unused)
        )
    } {
        unsafe {
            drm_dbg_kms__4!(
                (*display).drm,
                c"Bad offset 0x%08x or pitch %d for color plane %d\n".as_ptr()
                    as *mut u8,
                *(*fb).offsets.as_ptr().wrapping_offset(color_plane as isize),
                *(*fb).pitches.as_ptr().wrapping_offset(color_plane as isize),
                color_plane
            );
        }
        return ERANGE.wrapping_neg();
    }
    unsafe {
        *x = 0;
        *y = 0;
    }
    unsafe {
        intel_adjust_aligned_offset(
            x,
            y,
            fb,
            color_plane,
            DRM_MODE_ROTATE_0 as u32,
            *(*fb).pitches.as_ptr().wrapping_offset(color_plane as isize),
            *(*fb).offsets.as_ptr().wrapping_offset(color_plane as isize),
            0u32,
        )
    };
    0
}

fn intel_fb_check_ccs_xy(
    fb: *const drm_framebuffer,
    ccs_plane: i32,
    x: i32,
    y: i32,
) -> i32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).dev) };
    let intel_fb: *const intel_framebuffer = container_of__4!(fb, intel_framebuffer)
        as *const intel_framebuffer;
    let mut main_plane: i32 = 0;
    let mut hsub: i32 = 0;
    let mut vsub: i32 = 0;
    let mut tile_width: i32 = 0;
    let mut tile_height: i32 = 0;
    let mut ccs_x: i32 = 0;
    let mut ccs_y: i32 = 0;
    let mut main_x: i32 = 0;
    let mut main_y: i32 = 0;
    if !intel_fb_is_ccs_aux_plane(fb, ccs_plane) {
        return 0;
    }
    // While all the tile dimensions are based on a 2k or 4k GTT page size
    // here the main and CCS coordinates must match only within a (64 byte
    // on TGL+) block inside the tile.
    intel_tile_block_dims(
        fb,
        ccs_plane,
        core::ptr::addr_of_mut!(tile_width) as *mut u32,
        core::ptr::addr_of_mut!(tile_height) as *mut u32,
    );
    intel_fb_plane_get_subsampling(
        core::ptr::addr_of_mut!(hsub),
        core::ptr::addr_of_mut!(vsub),
        fb,
        ccs_plane,
    );
    tile_width = tile_width.wrapping_mul(hsub);
    tile_height = tile_height.wrapping_mul(vsub);
    ccs_x = x.wrapping_mul(hsub) % tile_width;
    ccs_y = y.wrapping_mul(vsub) % tile_height;
    main_plane = skl_ccs_to_main_plane(fb, ccs_plane);
    main_x = ((unsafe {
        (*(*intel_fb).normal_view.color_plane
            .as_ptr()
            .wrapping_offset(main_plane as isize)).x
    }) % (tile_width as u32)) as i32;
    main_y = ((unsafe {
        (*(*intel_fb).normal_view.color_plane
            .as_ptr()
            .wrapping_offset(main_plane as isize)).y
    }) % (tile_height as u32)) as i32;
    // CCS doesn't have its own x/y offset register, so the intra CCS tile
    // x/y offsets must match between CCS and the main surface.
    if main_x != ccs_x || main_y != ccs_y {
        unsafe {
            drm_dbg_kms__10!(
                (*display).drm,
                c"Bad CCS x/y (main %d,%d ccs %d,%d) full (main %d,%d ccs %d,%d)\n"
                    .as_ptr() as *mut u8,
                main_x,
                main_y,
                ccs_x,
                ccs_y,
                (*(*intel_fb).normal_view.color_plane
                    .as_ptr()
                    .wrapping_offset(main_plane as isize)).x,
                (*(*intel_fb).normal_view.color_plane
                    .as_ptr()
                    .wrapping_offset(main_plane as isize)).y,
                x,
                y
            );
        }
        return EINVAL.wrapping_neg();
    }
    0
}

fn intel_plane_can_remap(plane_state: *const intel_plane_state) -> bool {
    let display: *mut intel_display = to_intel_display__7!(plane_state);
    let plane: *mut intel_plane = unsafe { to_intel_plane!((*plane_state).uapi.plane) };
    let fb: *const drm_framebuffer = unsafe {
        (*plane_state).hw.fb as *const drm_framebuffer
    };
    let mut i: i32 = 0;
    // We don't want to deal with remapping with cursors
    if (unsafe { (*plane).id }) == PLANE_CURSOR {
        return false;
    }
    // The display engine limits already match/exceed the
    // render engine limits, so not much point in remapping.
    // Would also need to deal with the fence POT alignment
    // and gen2 2KiB GTT tile size.
    if (DISPLAY_VER!(display) as i32) < 4 {
        return false;
    }
    // The new CCS hash mode isn't compatible with remapping as
    // the virtual address of the pages affects the compressed data.
    if intel_fb_is_ccs_modifier(unsafe { (*fb).modifier }) {
        return false;
    }
    // TODO implement remapping with DPT
    if intel_fb_uses_dpt(fb) {
        return false;
    }
    // Linear needs a page aligned stride for remapping
    if (unsafe { (*fb).modifier }) == DRM_FORMAT_MOD_LINEAR!() {
        let alignment: u32 = intel_tile_size(display).wrapping_sub(1);
        i = 0;
        while i < unsafe { (*(*fb).format).num_planes as i32 } {
            if (unsafe { *(*fb).pitches.as_ptr().wrapping_offset(i as isize) })
                & alignment != 0 {
                return false;
            }
            i = i.wrapping_add(1);
        }
    }
    true
}

fn intel_fb_needs_pot_stride_remap(fb: *const intel_framebuffer) -> bool {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).base.dev) };
    ((unsafe {
        (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
            .__get_alderlake_p() as i32
    }) != 0 || (DISPLAY_VER!(display) as i32) >= 14)
        && intel_fb_uses_dpt(unsafe { core::ptr::addr_of!((*fb).base) })
}

#[unsafe(no_mangle)]
extern "C" fn intel_plane_uses_fence(plane_state: *const intel_plane_state) -> bool {
    let display: *mut intel_display = to_intel_display__7!(plane_state);
    let plane: *mut intel_plane = unsafe { to_intel_plane!((*plane_state).uapi.plane) };
    (unsafe { intel_plane_needs_fence(display) })
        || !::slate_support::opaque_is_null(unsafe { (*plane).fbc })
            && ::slate_support::opaque_is_null(unsafe { (*plane_state).no_fbc_reason })
            && i915_gtt_view_is_normal(
                unsafe { core::ptr::addr_of!((*plane_state).view.gtt) },
            )
}

fn intel_fb_pitch(fb: *const intel_framebuffer, color_plane: i32, rotation: u32) -> i32 {
    if drm_rotation_90_or_270(rotation) {
        return unsafe {
            (*(*fb).__slate_anon_3.rotated_view.color_plane
                .as_ptr()
                .wrapping_offset(color_plane as isize)).mapping_stride as i32
        };
    } else {
        if intel_fb_needs_pot_stride_remap(fb) {
            return unsafe {
                (*(*fb).__slate_anon_3.remapped_view.color_plane
                    .as_ptr()
                    .wrapping_offset(color_plane as isize)).mapping_stride as i32
            };
        } else {
            return unsafe {
                (*(*fb).normal_view.color_plane
                    .as_ptr()
                    .wrapping_offset(color_plane as isize)).mapping_stride as i32
            };
        }
    }
}

fn intel_plane_needs_remap(plane_state: *const intel_plane_state) -> bool {
    let plane: *mut intel_plane = unsafe { to_intel_plane!((*plane_state).uapi.plane) };
    let fb: *const intel_framebuffer = unsafe {
        to_intel_framebuffer!((*plane_state).hw.fb) as *const intel_framebuffer
    };
    let rotation: u32 = unsafe { (*plane_state).hw.rotation };
    let mut stride: u32 = 0;
    let mut max_stride: u32 = 0;
    // No remapping for invisible planes since we don't have
    // an actual source viewport to remap.
    if !unsafe { (*plane_state).uapi.visible } {
        return false;
    }
    if !intel_plane_can_remap(plane_state) {
        return false;
    }
    // FIXME: aux plane limits on gen9+ are
    // unclear in Bspec, for now no checking.
    stride = intel_fb_pitch(fb, 0i32, rotation) as u32;
    max_stride = unsafe {
        (*plane).max_stride
            .unwrap()(plane, (*fb).base.format, (*fb).base.modifier, rotation)
    };
    stride > max_stride
}

fn convert_plane_offset_to_xy(
    fb: *const intel_framebuffer,
    color_plane: i32,
    plane_width: i32,
    x: *mut i32,
    y: *mut i32,
) -> i32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).base.dev) };
    let obj: *mut drm_gem_object = intel_fb_bo(
        unsafe { core::ptr::addr_of!((*fb).base) },
    );
    let mut ret: i32 = 0;
    ret = intel_fb_offset_to_xy(
        x,
        y,
        unsafe { core::ptr::addr_of!((*fb).base) },
        color_plane,
    );
    if ret != 0 {
        unsafe {
            drm_dbg_kms__3!(
                (*display).drm,
                c"bad fb plane %d offset: 0x%x\n".as_ptr() as *mut u8,
                color_plane,
                *(*fb).base.offsets.as_ptr().wrapping_offset(color_plane as isize)
            );
        }
        return ret;
    }
    ret = unsafe {
        intel_fb_check_ccs_xy(core::ptr::addr_of!((*fb).base), color_plane, *x, *y)
    };
    if ret != 0 {
        return ret;
    }
    // The fence (if used) is aligned to the start of the object
    // so having the framebuffer wrap around across the edge of the
    // fenced region doesn't really work. We have no API to configure
    // the fence start offset within the object (nor could we probably
    // on gen2/3). So it's just easier if we just require that the
    // fb layout agrees with the fence layout. We already check that the
    // fb stride matches the fence stride elsewhere.
    let __v1: bool = color_plane == 0 && unsafe { intel_bo_is_tiled(obj) };
    if __v1
        && unsafe {
            ((*x)
                .wrapping_add(plane_width)
                .wrapping_mul(
                    *(*(*fb).base.format).__slate_anon_3.cpp
                        .as_ptr()
                        .wrapping_offset(color_plane as isize) as i32,
                ) as u32)
                > *(*fb).base.pitches.as_ptr().wrapping_offset(color_plane as isize)
        } {
        unsafe {
            drm_dbg_kms__3!(
                (*display).drm,
                c"bad fb plane %d offset: 0x%x\n".as_ptr() as *mut u8,
                color_plane,
                *(*fb).base.offsets.as_ptr().wrapping_offset(color_plane as isize)
            );
        }
        return EINVAL.wrapping_neg();
    }
    0
}

fn calc_plane_aligned_offset(
    fb: *const intel_framebuffer,
    color_plane: i32,
    x: *mut i32,
    y: *mut i32,
) -> u32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).base.dev) };
    let tile_size: u32 = intel_tile_size(display);
    let mut offset: u32 = 0;
    offset = unsafe {
        intel_compute_aligned_offset(
            display,
            x,
            y,
            core::ptr::addr_of!((*fb).base),
            color_plane,
            *(*fb).base.pitches.as_ptr().wrapping_offset(color_plane as isize),
            DRM_MODE_ROTATE_0 as u32,
            tile_size,
        )
    };
    offset / tile_size
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fb_plane_view_dims {
    width: u32,
    height: u32,
    tile_width: u32,
    tile_height: u32,
}

impl fb_plane_view_dims {
    const ZERO: Self = Self {
        width: 0u32,
        height: 0u32,
        tile_width: 0u32,
        tile_height: 0u32,
    };
}

fn init_plane_view_dims(
    fb: *const intel_framebuffer,
    color_plane: i32,
    width: u32,
    height: u32,
    dims: &mut fb_plane_view_dims,
) {
    (*dims).width = width;
    (*dims).height = height;
    intel_tile_dims(
        unsafe { core::ptr::addr_of!((*fb).base) },
        color_plane,
        core::ptr::addr_of_mut!((*dims).tile_width),
        core::ptr::addr_of_mut!((*dims).tile_height),
    );
}

fn plane_view_src_stride_tiles(
    fb: *const intel_framebuffer,
    color_plane: i32,
    dims: &fb_plane_view_dims,
) -> u32 {
    (unsafe {
        (*(*fb).base.pitches.as_ptr().wrapping_offset(color_plane as isize))
            .wrapping_add(
                (*dims).tile_width
                    .wrapping_mul(
                        *(*(*fb).base.format).__slate_anon_3.cpp
                            .as_ptr()
                            .wrapping_offset(color_plane as isize) as u32,
                    ),
            )
            .wrapping_sub(1)
    })
        / (*dims).tile_width
            .wrapping_mul(
                unsafe {
                    *(*(*fb).base.format).__slate_anon_3.cpp
                        .as_ptr()
                        .wrapping_offset(color_plane as isize) as u32
                },
            )
}

fn plane_view_dst_stride_tiles(
    fb: *const intel_framebuffer,
    color_plane: i32,
    pitch_tiles: u32,
) -> u32 {
    if intel_fb_needs_pot_stride_remap(fb) {
        // ADL_P, the only platform needing a POT stride has a minimum
        // of 8 main surface tiles.
        return (if false {
            let mut __v0: u32;
            let __UNIQUE_ID_x__728: u32 = pitch_tiles;
            let __UNIQUE_ID_y__729: u32 = 8u32;
            loop {
                if (if (-1i32 as u32) < (1i32 as u32) {
                    2i32
                        .wrapping_add(
                            ((unsafe {
                                __slate_intrinsic_1cfe0293d0a2af8d(
                                    (__UNIQUE_ID_x__728 as i64) >= 0,
                                )
                            }) && (__UNIQUE_ID_x__728 as i64) >= 0) as i32,
                        )
                } else {
                    1i32
                        .wrapping_add(
                            2i32
                                .wrapping_mul(
                                    (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                        as i32,
                                ),
                        )
                })
                    & if (-1i32 as u32) < (1i32 as u32) {
                        2i32
                            .wrapping_add(
                                ((unsafe {
                                    __slate_intrinsic_1cfe0293d0a2af8d(
                                        (__UNIQUE_ID_y__729 as i64) >= 0,
                                    )
                                }) && (__UNIQUE_ID_y__729 as i64) >= 0) as i32,
                            )
                    } else {
                        1i32
                            .wrapping_add(
                                2i32
                                    .wrapping_mul(
                                        (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                            as i32,
                                    ),
                            )
                    } == 0 {
                    unsafe { __compiletime_assert_730() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                if true {
                    break;
                }
            }
            __v0 = if __UNIQUE_ID_x__728 > __UNIQUE_ID_y__729 {
                __UNIQUE_ID_x__728
            } else {
                __UNIQUE_ID_y__729
            };
            if __v0 == 1 {
                1u64
            } else {
                1u64
                    << if false {
                            {
                                let mut __v2: u32;
                                let __UNIQUE_ID_x__728: u32 = pitch_tiles;
                                let __UNIQUE_ID_y__729: u32 = 8u32;
                                loop {
                                    if (if (-1i32 as u32) < (1i32 as u32) {
                                        2i32
                                            .wrapping_add(
                                                ((unsafe {
                                                    __slate_intrinsic_1cfe0293d0a2af8d(
                                                        (__UNIQUE_ID_x__728 as i64) >= 0,
                                                    )
                                                }) && (__UNIQUE_ID_x__728 as i64) >= 0) as i32,
                                            )
                                    } else {
                                        1i32
                                            .wrapping_add(
                                                2i32
                                                    .wrapping_mul(
                                                        (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                                            as i32,
                                                    ),
                                            )
                                    })
                                        & if (-1i32 as u32) < (1i32 as u32) {
                                            2i32
                                                .wrapping_add(
                                                    ((unsafe {
                                                        __slate_intrinsic_1cfe0293d0a2af8d(
                                                            (__UNIQUE_ID_y__729 as i64) >= 0,
                                                        )
                                                    }) && (__UNIQUE_ID_y__729 as i64) >= 0) as i32,
                                                )
                                        } else {
                                            1i32
                                                .wrapping_add(
                                                    2i32
                                                        .wrapping_mul(
                                                            (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                                                as i32,
                                                        ),
                                                )
                                        } == 0 {
                                        unsafe { __compiletime_assert_730() };
                                        unsafe { core::hint::unreachable_unchecked() };
                                    }
                                    if true {
                                        break;
                                    }
                                }
                                __v2 = if __UNIQUE_ID_x__728 > __UNIQUE_ID_y__729 {
                                    __UNIQUE_ID_x__728
                                } else {
                                    __UNIQUE_ID_y__729
                                };
                                if __v2.wrapping_sub(1) < 2 {
                                    0i32
                                } else {
                                    let mut __v4: u32;
                                    let __UNIQUE_ID_x__728: u32 = pitch_tiles;
                                    let __UNIQUE_ID_y__729: u32 = 8u32;
                                    loop {
                                        if (if (-1i32 as u32) < (1i32 as u32) {
                                            2i32
                                                .wrapping_add(
                                                    ((unsafe {
                                                        __slate_intrinsic_1cfe0293d0a2af8d(
                                                            (__UNIQUE_ID_x__728 as i64) >= 0,
                                                        )
                                                    }) && (__UNIQUE_ID_x__728 as i64) >= 0) as i32,
                                                )
                                        } else {
                                            1i32
                                                .wrapping_add(
                                                    2i32
                                                        .wrapping_mul(
                                                            (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                                                as i32,
                                                        ),
                                                )
                                        })
                                            & if (-1i32 as u32) < (1i32 as u32) {
                                                2i32
                                                    .wrapping_add(
                                                        ((unsafe {
                                                            __slate_intrinsic_1cfe0293d0a2af8d(
                                                                (__UNIQUE_ID_y__729 as i64) >= 0,
                                                            )
                                                        }) && (__UNIQUE_ID_y__729 as i64) >= 0) as i32,
                                                    )
                                            } else {
                                                1i32
                                                    .wrapping_add(
                                                        2i32
                                                            .wrapping_mul(
                                                                (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                                                    as i32,
                                                            ),
                                                    )
                                            } == 0 {
                                            unsafe { __compiletime_assert_730() };
                                            unsafe { core::hint::unreachable_unchecked() };
                                        }
                                        if true {
                                            break;
                                        }
                                    }
                                    __v4 = if __UNIQUE_ID_x__728 > __UNIQUE_ID_y__729 {
                                        __UNIQUE_ID_x__728
                                    } else {
                                        __UNIQUE_ID_y__729
                                    };
                                    63i32
                                        .wrapping_sub(
                                            (__v4.wrapping_sub(1) as u64).leading_zeros() as i32,
                                        )
                                }
                            }
                        } else if (core::mem::size_of::<u32>() as u64) <= 4 {
                            {
                                let mut __v6: u32;
                                let __UNIQUE_ID_x__728: u32 = pitch_tiles;
                                let __UNIQUE_ID_y__729: u32 = 8u32;
                                loop {
                                    if (if (-1i32 as u32) < (1i32 as u32) {
                                        2i32
                                            .wrapping_add(
                                                ((unsafe {
                                                    __slate_intrinsic_1cfe0293d0a2af8d(
                                                        (__UNIQUE_ID_x__728 as i64) >= 0,
                                                    )
                                                }) && (__UNIQUE_ID_x__728 as i64) >= 0) as i32,
                                            )
                                    } else {
                                        1i32
                                            .wrapping_add(
                                                2i32
                                                    .wrapping_mul(
                                                        (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                                            as i32,
                                                    ),
                                            )
                                    })
                                        & if (-1i32 as u32) < (1i32 as u32) {
                                            2i32
                                                .wrapping_add(
                                                    ((unsafe {
                                                        __slate_intrinsic_1cfe0293d0a2af8d(
                                                            (__UNIQUE_ID_y__729 as i64) >= 0,
                                                        )
                                                    }) && (__UNIQUE_ID_y__729 as i64) >= 0) as i32,
                                                )
                                        } else {
                                            1i32
                                                .wrapping_add(
                                                    2i32
                                                        .wrapping_mul(
                                                            (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                                                as i32,
                                                        ),
                                                )
                                        } == 0 {
                                        unsafe { __compiletime_assert_730() };
                                        unsafe { core::hint::unreachable_unchecked() };
                                    }
                                    if true {
                                        break;
                                    }
                                }
                                __v6 = if __UNIQUE_ID_x__728 > __UNIQUE_ID_y__729 {
                                    __UNIQUE_ID_x__728
                                } else {
                                    __UNIQUE_ID_y__729
                                };
                                __ilog2_u32(__v6.wrapping_sub(1))
                            }
                        } else {
                            {
                                let mut __v8: u32;
                                let __UNIQUE_ID_x__728: u32 = pitch_tiles;
                                let __UNIQUE_ID_y__729: u32 = 8u32;
                                loop {
                                    if (if (-1i32 as u32) < (1i32 as u32) {
                                        2i32
                                            .wrapping_add(
                                                ((unsafe {
                                                    __slate_intrinsic_1cfe0293d0a2af8d(
                                                        (__UNIQUE_ID_x__728 as i64) >= 0,
                                                    )
                                                }) && (__UNIQUE_ID_x__728 as i64) >= 0) as i32,
                                            )
                                    } else {
                                        1i32
                                            .wrapping_add(
                                                2i32
                                                    .wrapping_mul(
                                                        (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                                            as i32,
                                                    ),
                                            )
                                    })
                                        & if (-1i32 as u32) < (1i32 as u32) {
                                            2i32
                                                .wrapping_add(
                                                    ((unsafe {
                                                        __slate_intrinsic_1cfe0293d0a2af8d(
                                                            (__UNIQUE_ID_y__729 as i64) >= 0,
                                                        )
                                                    }) && (__UNIQUE_ID_y__729 as i64) >= 0) as i32,
                                                )
                                        } else {
                                            1i32
                                                .wrapping_add(
                                                    2i32
                                                        .wrapping_mul(
                                                            (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                                                as i32,
                                                        ),
                                                )
                                        } == 0 {
                                        unsafe { __compiletime_assert_730() };
                                        unsafe { core::hint::unreachable_unchecked() };
                                    }
                                    if true {
                                        break;
                                    }
                                }
                                __v8 = if __UNIQUE_ID_x__728 > __UNIQUE_ID_y__729 {
                                    __UNIQUE_ID_x__728
                                } else {
                                    __UNIQUE_ID_y__729
                                };
                                __ilog2_u64(__v8.wrapping_sub(1) as u64)
                            }
                        }
                        .wrapping_add(1)
            }
        } else {
            let mut __v10: u32;
            let __UNIQUE_ID_x__728: u32 = pitch_tiles;
            let __UNIQUE_ID_y__729: u32 = 8u32;
            loop {
                if (if (-1i32 as u32) < (1i32 as u32) {
                    2i32
                        .wrapping_add(
                            ((unsafe {
                                __slate_intrinsic_1cfe0293d0a2af8d(
                                    (__UNIQUE_ID_x__728 as i64) >= 0,
                                )
                            }) && (__UNIQUE_ID_x__728 as i64) >= 0) as i32,
                        )
                } else {
                    1i32
                        .wrapping_add(
                            2i32
                                .wrapping_mul(
                                    (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                        as i32,
                                ),
                        )
                })
                    & if (-1i32 as u32) < (1i32 as u32) {
                        2i32
                            .wrapping_add(
                                ((unsafe {
                                    __slate_intrinsic_1cfe0293d0a2af8d(
                                        (__UNIQUE_ID_y__729 as i64) >= 0,
                                    )
                                }) && (__UNIQUE_ID_y__729 as i64) >= 0) as i32,
                            )
                    } else {
                        1i32
                            .wrapping_add(
                                2i32
                                    .wrapping_mul(
                                        (((const { core::mem::size_of::<u32>() }) as u64) < 4)
                                            as i32,
                                    ),
                            )
                    } == 0 {
                    unsafe { __compiletime_assert_730() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                if true {
                    break;
                }
            }
            __v10 = if __UNIQUE_ID_x__728 > __UNIQUE_ID_y__729 {
                __UNIQUE_ID_x__728
            } else {
                __UNIQUE_ID_y__729
            };
            __roundup_pow_of_two(__v10 as u64)
        }) as u32;
    } else {
        return pitch_tiles;
    }
}

fn plane_view_scanout_stride(
    fb: *const intel_framebuffer,
    color_plane: i32,
    tile_width: u32,
    src_stride_tiles: u32,
    dst_stride_tiles: u32,
) -> u32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).base.dev) };
    let stride_tiles: u32 = if ((unsafe {
        (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
            .__get_alderlake_p() as i32
    }) != 0 || (DISPLAY_VER!(display) as i32) >= 14)
        && src_stride_tiles < dst_stride_tiles {
        src_stride_tiles
    } else {
        dst_stride_tiles
    };
    stride_tiles
        .wrapping_mul(tile_width)
        .wrapping_mul(
            unsafe {
                *(*(*fb).base.format).__slate_anon_3.cpp
                    .as_ptr()
                    .wrapping_offset(color_plane as isize) as u32
            },
        )
}

fn plane_view_width_tiles(
    fb: *const intel_framebuffer,
    color_plane: i32,
    dims: &fb_plane_view_dims,
    x: i32,
) -> u32 {
    (x as u32)
        .wrapping_add((*dims).width)
        .wrapping_add((*dims).tile_width)
        .wrapping_sub(1) / (*dims).tile_width
}

fn plane_view_height_tiles(
    fb: *const intel_framebuffer,
    color_plane: i32,
    dims: &fb_plane_view_dims,
    y: i32,
) -> u32 {
    (y as u32)
        .wrapping_add((*dims).height)
        .wrapping_add((*dims).tile_height)
        .wrapping_sub(1) / (*dims).tile_height
}

fn plane_view_linear_tiles(
    fb: *const intel_framebuffer,
    color_plane: i32,
    dims: &fb_plane_view_dims,
    x: i32,
    y: i32,
) -> u32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).base.dev) };
    let mut size: u32 = 0;
    size = (y as u32)
        .wrapping_add((*dims).height)
        .wrapping_mul(
            unsafe { *(*fb).base.pitches.as_ptr().wrapping_offset(color_plane as isize) },
        )
        .wrapping_add(
            x
                .wrapping_mul(
                    unsafe {
                        *(*(*fb).base.format).__slate_anon_3.cpp
                            .as_ptr()
                            .wrapping_offset(color_plane as isize) as i32
                    },
                ) as u32,
        );
    size.wrapping_add(intel_tile_size(display)).wrapping_sub(1)
        / intel_tile_size(display)
}

fn calc_plane_remap_info(
    fb: *const intel_framebuffer,
    color_plane: i32,
    dims: &fb_plane_view_dims,
    obj_offset: u32,
    mut gtt_offset: u32,
    x: i32,
    y: i32,
    view: *mut intel_fb_view,
) -> u32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).base.dev) };
    let remap_info: *mut intel_remapped_plane_info = unsafe {
        (core::ptr::addr_of_mut!((*view).gtt.__slate_anon_1.remapped.plane)
                as *mut intel_remapped_plane_info)
            .wrapping_offset(color_plane as isize)
    };
    let color_plane_info: *mut i915_color_plane_view = unsafe {
        (*view).color_plane.as_mut_ptr().wrapping_offset(color_plane as isize)
    };
    let mut tile_width: u32 = (*dims).tile_width;
    let mut tile_height: u32 = (*dims).tile_height;
    let tile_size: u32 = intel_tile_size(display);
    let mut r: drm_rect = drm_rect::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(r) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut size: u32 = 0;
    unsafe { (*remap_info).__slate_bits_0.__set_offset(obj_offset) };
    let __ret_warn_on: i32 = ((unsafe { (*remap_info).__slate_bits_0.__get_offset() })
        != obj_offset) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                dev_name(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                c"drm_WARN_ON((remap_info->offset) != (obj_offset))".as_ptr() as *mut u8,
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
                sym __slate_asm_string_calc_plane_remap_info_3,
                sym __slate_asm_string_calc_plane_remap_info_4,
                const 1496i32,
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
                dev_driver_string(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                dev_name(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                c"drm_WARN_ON((remap_info->offset) != (obj_offset))".as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe { (*remap_info).__slate_bits_0.__get_offset() as i32 };
    if intel_fb_is_gen12_ccs_aux_plane(
        unsafe { core::ptr::addr_of!((*fb).base) },
        color_plane,
    ) {
        unsafe { (*remap_info).__slate_bits_0.__set_linear(1u32) };
        let __ret_warn_on: i32 = overflows_type__3!(
            plane_view_linear_tiles(fb, color_plane, dims, x, y)
        ) as i32;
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
                    c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(plane_view_linear_tiles(fb, color_plane, dims, x, y)) * 0l)) : (int *)8))), ( (!(((typeof(plane_view_linear_tiles(fb, color_plane, dims, x, y)))(-1)) < ( typeof(plane_view_linear_tiles(fb, color_plane, dims, x, y)))1)) ? (plane_view_linear_tiles(fb, color_plane, dims, x, y)) > ((typeof(remap_info->size))((((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1))) - 1) + ((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1))))) : (!(((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1)) ? (plane_view_linear_tiles(fb, color_plane, dims, x, y)) < 0 || (plane_view_linear_tiles(fb, color_plane, dims, x, y)) > ((typeof(remap_info->size))((((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1))) - 1) + ((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1))))) : (plane_view_linear_tiles(fb, color_plane, dims, x, y)) < ((typeof(remap_info->size))((typeof(remap_info->size))-((typeof(typeof(remap_info->size)))((((typeof(typeof(remap_info->size)))1 << (8*sizeof(typeof(typeof(remap_info->size))) - 1 - (((typeof(typeof(remap_info->size)))(-1)) < ( typeof(typeof(remap_info->size)))1))) - 1) + ((typeof(typeof(remap_info->size)))1 << (8*sizeof(typeof(typeof(remap_info->size))) - 1 - (((typeof(typeof(remap_info->size)))(-1)) < ( typeof(typeof(remap_info->size)))1)))))-(typeof(remap_info->size))1)) || (plane_view_linear_tiles(fb, color_plane, dims, x, y)) > ((typeof(remap_info->size))((((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1))) - 1) + ((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1)))))), ({ typeof(remap_info->size) v = 0; __must_check_overflow(__builtin_add_overflow((plane_view_linear_tiles(fb, color_plane, dims, x, y)), v, &v)); })))"
                        .as_ptr() as *mut u8,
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
                    sym __slate_asm_string_calc_plane_remap_info_8,
                    sym __slate_asm_string_calc_plane_remap_info_9,
                    const 1502i32,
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
                    dev_driver_string(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    dev_name(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(plane_view_linear_tiles(fb, color_plane, dims, x, y)) * 0l)) : (int *)8))), ( (!(((typeof(plane_view_linear_tiles(fb, color_plane, dims, x, y)))(-1)) < ( typeof(plane_view_linear_tiles(fb, color_plane, dims, x, y)))1)) ? (plane_view_linear_tiles(fb, color_plane, dims, x, y)) > ((typeof(remap_info->size))((((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1))) - 1) + ((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1))))) : (!(((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1)) ? (plane_view_linear_tiles(fb, color_plane, dims, x, y)) < 0 || (plane_view_linear_tiles(fb, color_plane, dims, x, y)) > ((typeof(remap_info->size))((((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1))) - 1) + ((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1))))) : (plane_view_linear_tiles(fb, color_plane, dims, x, y)) < ((typeof(remap_info->size))((typeof(remap_info->size))-((typeof(typeof(remap_info->size)))((((typeof(typeof(remap_info->size)))1 << (8*sizeof(typeof(typeof(remap_info->size))) - 1 - (((typeof(typeof(remap_info->size)))(-1)) < ( typeof(typeof(remap_info->size)))1))) - 1) + ((typeof(typeof(remap_info->size)))1 << (8*sizeof(typeof(typeof(remap_info->size))) - 1 - (((typeof(typeof(remap_info->size)))(-1)) < ( typeof(typeof(remap_info->size)))1)))))-(typeof(remap_info->size))1)) || (plane_view_linear_tiles(fb, color_plane, dims, x, y)) > ((typeof(remap_info->size))((((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1))) - 1) + ((typeof(remap_info->size))1 << (8*sizeof(typeof(remap_info->size)) - 1 - (((typeof(remap_info->size))(-1)) < ( typeof(remap_info->size))1)))))), ({ typeof(remap_info->size) v = 0; __must_check_overflow(__builtin_add_overflow((plane_view_linear_tiles(fb, color_plane, dims, x, y)), v, &v)); })))"
                        .as_ptr() as *mut u8,
                )
            };
            unsafe {
                core::arch::asm!("", options(att_syntax));
            }
        }
        (__ret_warn_on != 0) as i64;
        let __v10: u32 = plane_view_linear_tiles(fb, color_plane, dims, x, y);
        unsafe {
            (*remap_info).__slate_anon_2.size = __v10;
        }
    } else {
        unsafe { (*remap_info).__slate_bits_0.__set_linear(0u32) };
        let __ret_warn_on: i32 = overflows_type!(
            plane_view_src_stride_tiles(fb, color_plane, dims)
        ) as i32;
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
                    c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(plane_view_src_stride_tiles(fb, color_plane, dims)) * 0l)) : (int *)8))), ( (!(((typeof(plane_view_src_stride_tiles(fb, color_plane, dims)))(-1)) < ( typeof(plane_view_src_stride_tiles(fb, color_plane, dims)))1)) ? (plane_view_src_stride_tiles(fb, color_plane, dims)) > ((typeof(remap_info->src_stride))((((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1))) - 1) + ((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1))))) : (!(((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1)) ? (plane_view_src_stride_tiles(fb, color_plane, dims)) < 0 || (plane_view_src_stride_tiles(fb, color_plane, dims)) > ((typeof(remap_info->src_stride))((((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1))) - 1) + ((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1))))) : (plane_view_src_stride_tiles(fb, color_plane, dims)) < ((typeof(remap_info->src_stride))((typeof(remap_info->src_stride))-((typeof(typeof(remap_info->src_stride)))((((typeof(typeof(remap_info->src_stride)))1 << (8*sizeof(typeof(typeof(remap_info->src_stride))) - 1 - (((typeof(typeof(remap_info->src_stride)))(-1)) < ( typeof(typeof(remap_info->src_stride)))1))) - 1) + ((typeof(typeof(remap_info->src_stride)))1 << (8*sizeof(typeof(typeof(remap_info->src_stride))) - 1 - (((typeof(typeof(remap_info->src_stride)))(-1)) < ( typeof(typeof(remap_info->src_stride)))1)))))-(typeof(remap_info->src_stride))1)) || (plane_view_src_stride_tiles(fb, color_plane, dims)) > ((typeof(remap_info->src_stride))((((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1))) - 1) + ((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1)))))), ({ typeof(remap_info->src_stride) v = 0; __must_check_overflow(__builtin_add_overflow((plane_view_src_stride_tiles(fb, color_plane, dims)), v, &v)); })))"
                        .as_ptr() as *mut u8,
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
                    sym __slate_asm_string_calc_plane_remap_info_14,
                    sym __slate_asm_string_calc_plane_remap_info_15,
                    const 1507i32,
                    const 2321i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            __v13 = bug;
            unsafe {
                __v12
                    .unwrap()(
                    __v13,
                    dev_driver_string(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    dev_name(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(plane_view_src_stride_tiles(fb, color_plane, dims)) * 0l)) : (int *)8))), ( (!(((typeof(plane_view_src_stride_tiles(fb, color_plane, dims)))(-1)) < ( typeof(plane_view_src_stride_tiles(fb, color_plane, dims)))1)) ? (plane_view_src_stride_tiles(fb, color_plane, dims)) > ((typeof(remap_info->src_stride))((((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1))) - 1) + ((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1))))) : (!(((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1)) ? (plane_view_src_stride_tiles(fb, color_plane, dims)) < 0 || (plane_view_src_stride_tiles(fb, color_plane, dims)) > ((typeof(remap_info->src_stride))((((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1))) - 1) + ((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1))))) : (plane_view_src_stride_tiles(fb, color_plane, dims)) < ((typeof(remap_info->src_stride))((typeof(remap_info->src_stride))-((typeof(typeof(remap_info->src_stride)))((((typeof(typeof(remap_info->src_stride)))1 << (8*sizeof(typeof(typeof(remap_info->src_stride))) - 1 - (((typeof(typeof(remap_info->src_stride)))(-1)) < ( typeof(typeof(remap_info->src_stride)))1))) - 1) + ((typeof(typeof(remap_info->src_stride)))1 << (8*sizeof(typeof(typeof(remap_info->src_stride))) - 1 - (((typeof(typeof(remap_info->src_stride)))(-1)) < ( typeof(typeof(remap_info->src_stride)))1)))))-(typeof(remap_info->src_stride))1)) || (plane_view_src_stride_tiles(fb, color_plane, dims)) > ((typeof(remap_info->src_stride))((((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1))) - 1) + ((typeof(remap_info->src_stride))1 << (8*sizeof(typeof(remap_info->src_stride)) - 1 - (((typeof(remap_info->src_stride))(-1)) < ( typeof(remap_info->src_stride))1)))))), ({ typeof(remap_info->src_stride) v = 0; __must_check_overflow(__builtin_add_overflow((plane_view_src_stride_tiles(fb, color_plane, dims)), v, &v)); })))"
                        .as_ptr() as *mut u8,
                )
            };
            unsafe {
                core::arch::asm!("", options(att_syntax));
            }
        }
        (__ret_warn_on != 0) as i64;
        let __v16: u16 = plane_view_src_stride_tiles(fb, color_plane, dims) as u16;
        unsafe {
            (*remap_info).__slate_anon_2.__slate_anon_0.src_stride = __v16;
        }
        let __ret_warn_on: i32 = overflows_type!(
            plane_view_width_tiles(fb, color_plane, dims, x)
        ) as i32;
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
                    c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(plane_view_width_tiles(fb, color_plane, dims, x)) * 0l)) : (int *)8))), ( (!(((typeof(plane_view_width_tiles(fb, color_plane, dims, x)))(-1)) < ( typeof(plane_view_width_tiles(fb, color_plane, dims, x)))1)) ? (plane_view_width_tiles(fb, color_plane, dims, x)) > ((typeof(remap_info->width))((((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1))) - 1) + ((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1))))) : (!(((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1)) ? (plane_view_width_tiles(fb, color_plane, dims, x)) < 0 || (plane_view_width_tiles(fb, color_plane, dims, x)) > ((typeof(remap_info->width))((((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1))) - 1) + ((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1))))) : (plane_view_width_tiles(fb, color_plane, dims, x)) < ((typeof(remap_info->width))((typeof(remap_info->width))-((typeof(typeof(remap_info->width)))((((typeof(typeof(remap_info->width)))1 << (8*sizeof(typeof(typeof(remap_info->width))) - 1 - (((typeof(typeof(remap_info->width)))(-1)) < ( typeof(typeof(remap_info->width)))1))) - 1) + ((typeof(typeof(remap_info->width)))1 << (8*sizeof(typeof(typeof(remap_info->width))) - 1 - (((typeof(typeof(remap_info->width)))(-1)) < ( typeof(typeof(remap_info->width)))1)))))-(typeof(remap_info->width))1)) || (plane_view_width_tiles(fb, color_plane, dims, x)) > ((typeof(remap_info->width))((((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1))) - 1) + ((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1)))))), ({ typeof(remap_info->width) v = 0; __must_check_overflow(__builtin_add_overflow((plane_view_width_tiles(fb, color_plane, dims, x)), v, &v)); })))"
                        .as_ptr() as *mut u8,
                )
            };
            let mut __v18: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
            __v18 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                    __SCT__WARN_trap as *const (),
                )
            };
            let mut __v19: *mut bug_entry;
            let mut bug: *mut bug_entry = core::ptr::null_mut();
            unsafe {
                core::arch::asm!(
                    "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                    lateout(reg) bug,
                    sym __slate_asm_string_calc_plane_remap_info_20,
                    sym __slate_asm_string_calc_plane_remap_info_21,
                    const 1509i32,
                    const 2321i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            __v19 = bug;
            unsafe {
                __v18
                    .unwrap()(
                    __v19,
                    dev_driver_string(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    dev_name(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(plane_view_width_tiles(fb, color_plane, dims, x)) * 0l)) : (int *)8))), ( (!(((typeof(plane_view_width_tiles(fb, color_plane, dims, x)))(-1)) < ( typeof(plane_view_width_tiles(fb, color_plane, dims, x)))1)) ? (plane_view_width_tiles(fb, color_plane, dims, x)) > ((typeof(remap_info->width))((((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1))) - 1) + ((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1))))) : (!(((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1)) ? (plane_view_width_tiles(fb, color_plane, dims, x)) < 0 || (plane_view_width_tiles(fb, color_plane, dims, x)) > ((typeof(remap_info->width))((((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1))) - 1) + ((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1))))) : (plane_view_width_tiles(fb, color_plane, dims, x)) < ((typeof(remap_info->width))((typeof(remap_info->width))-((typeof(typeof(remap_info->width)))((((typeof(typeof(remap_info->width)))1 << (8*sizeof(typeof(typeof(remap_info->width))) - 1 - (((typeof(typeof(remap_info->width)))(-1)) < ( typeof(typeof(remap_info->width)))1))) - 1) + ((typeof(typeof(remap_info->width)))1 << (8*sizeof(typeof(typeof(remap_info->width))) - 1 - (((typeof(typeof(remap_info->width)))(-1)) < ( typeof(typeof(remap_info->width)))1)))))-(typeof(remap_info->width))1)) || (plane_view_width_tiles(fb, color_plane, dims, x)) > ((typeof(remap_info->width))((((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1))) - 1) + ((typeof(remap_info->width))1 << (8*sizeof(typeof(remap_info->width)) - 1 - (((typeof(remap_info->width))(-1)) < ( typeof(remap_info->width))1)))))), ({ typeof(remap_info->width) v = 0; __must_check_overflow(__builtin_add_overflow((plane_view_width_tiles(fb, color_plane, dims, x)), v, &v)); })))"
                        .as_ptr() as *mut u8,
                )
            };
            unsafe {
                core::arch::asm!("", options(att_syntax));
            }
        }
        (__ret_warn_on != 0) as i64;
        let __v22: u16 = plane_view_width_tiles(fb, color_plane, dims, x) as u16;
        unsafe {
            (*remap_info).__slate_anon_2.__slate_anon_0.width = __v22;
        }
        let __ret_warn_on: i32 = overflows_type!(
            plane_view_height_tiles(fb, color_plane, dims, y)
        ) as i32;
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
                    c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(plane_view_height_tiles(fb, color_plane, dims, y)) * 0l)) : (int *)8))), ( (!(((typeof(plane_view_height_tiles(fb, color_plane, dims, y)))(-1)) < ( typeof(plane_view_height_tiles(fb, color_plane, dims, y)))1)) ? (plane_view_height_tiles(fb, color_plane, dims, y)) > ((typeof(remap_info->height))((((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1))) - 1) + ((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1))))) : (!(((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1)) ? (plane_view_height_tiles(fb, color_plane, dims, y)) < 0 || (plane_view_height_tiles(fb, color_plane, dims, y)) > ((typeof(remap_info->height))((((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1))) - 1) + ((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1))))) : (plane_view_height_tiles(fb, color_plane, dims, y)) < ((typeof(remap_info->height))((typeof(remap_info->height))-((typeof(typeof(remap_info->height)))((((typeof(typeof(remap_info->height)))1 << (8*sizeof(typeof(typeof(remap_info->height))) - 1 - (((typeof(typeof(remap_info->height)))(-1)) < ( typeof(typeof(remap_info->height)))1))) - 1) + ((typeof(typeof(remap_info->height)))1 << (8*sizeof(typeof(typeof(remap_info->height))) - 1 - (((typeof(typeof(remap_info->height)))(-1)) < ( typeof(typeof(remap_info->height)))1)))))-(typeof(remap_info->height))1)) || (plane_view_height_tiles(fb, color_plane, dims, y)) > ((typeof(remap_info->height))((((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1))) - 1) + ((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1)))))), ({ typeof(remap_info->height) v = 0; __must_check_overflow(__builtin_add_overflow((plane_view_height_tiles(fb, color_plane, dims, y)), v, &v)); })))"
                        .as_ptr() as *mut u8,
                )
            };
            let mut __v24: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
            __v24 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                    __SCT__WARN_trap as *const (),
                )
            };
            let mut __v25: *mut bug_entry;
            let mut bug: *mut bug_entry = core::ptr::null_mut();
            unsafe {
                core::arch::asm!(
                    "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                    lateout(reg) bug,
                    sym __slate_asm_string_calc_plane_remap_info_26,
                    sym __slate_asm_string_calc_plane_remap_info_27,
                    const 1511i32,
                    const 2321i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            __v25 = bug;
            unsafe {
                __v24
                    .unwrap()(
                    __v25,
                    dev_driver_string(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    dev_name(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(plane_view_height_tiles(fb, color_plane, dims, y)) * 0l)) : (int *)8))), ( (!(((typeof(plane_view_height_tiles(fb, color_plane, dims, y)))(-1)) < ( typeof(plane_view_height_tiles(fb, color_plane, dims, y)))1)) ? (plane_view_height_tiles(fb, color_plane, dims, y)) > ((typeof(remap_info->height))((((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1))) - 1) + ((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1))))) : (!(((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1)) ? (plane_view_height_tiles(fb, color_plane, dims, y)) < 0 || (plane_view_height_tiles(fb, color_plane, dims, y)) > ((typeof(remap_info->height))((((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1))) - 1) + ((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1))))) : (plane_view_height_tiles(fb, color_plane, dims, y)) < ((typeof(remap_info->height))((typeof(remap_info->height))-((typeof(typeof(remap_info->height)))((((typeof(typeof(remap_info->height)))1 << (8*sizeof(typeof(typeof(remap_info->height))) - 1 - (((typeof(typeof(remap_info->height)))(-1)) < ( typeof(typeof(remap_info->height)))1))) - 1) + ((typeof(typeof(remap_info->height)))1 << (8*sizeof(typeof(typeof(remap_info->height))) - 1 - (((typeof(typeof(remap_info->height)))(-1)) < ( typeof(typeof(remap_info->height)))1)))))-(typeof(remap_info->height))1)) || (plane_view_height_tiles(fb, color_plane, dims, y)) > ((typeof(remap_info->height))((((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1))) - 1) + ((typeof(remap_info->height))1 << (8*sizeof(typeof(remap_info->height)) - 1 - (((typeof(remap_info->height))(-1)) < ( typeof(remap_info->height))1)))))), ({ typeof(remap_info->height) v = 0; __must_check_overflow(__builtin_add_overflow((plane_view_height_tiles(fb, color_plane, dims, y)), v, &v)); })))"
                        .as_ptr() as *mut u8,
                )
            };
            unsafe {
                core::arch::asm!("", options(att_syntax));
            }
        }
        (__ret_warn_on != 0) as i64;
        let __v28: u16 = plane_view_height_tiles(fb, color_plane, dims, y) as u16;
        unsafe {
            (*remap_info).__slate_anon_2.__slate_anon_0.height = __v28;
        }
    }
    if i915_gtt_view_is_rotated(
        unsafe { core::ptr::addr_of_mut!((*view).gtt) as *const i915_gtt_view },
    ) {
        let __ret_warn_on: i32 = ((unsafe {
            (*remap_info).__slate_bits_0.__get_linear() as i32
        }) != 0) as i32;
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
                    c"drm_WARN_ON(remap_info->linear)".as_ptr() as *mut u8,
                )
            };
            let mut __v29: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
            __v29 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                    __SCT__WARN_trap as *const (),
                )
            };
            let mut __v30: *mut bug_entry;
            let mut bug: *mut bug_entry = core::ptr::null_mut();
            unsafe {
                core::arch::asm!(
                    "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                    lateout(reg) bug,
                    sym __slate_asm_string_calc_plane_remap_info_31,
                    sym __slate_asm_string_calc_plane_remap_info_32,
                    const 1515i32,
                    const 2321i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            __v30 = bug;
            unsafe {
                __v29
                    .unwrap()(
                    __v30,
                    dev_driver_string(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    dev_name(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    c"drm_WARN_ON(remap_info->linear)".as_ptr() as *mut u8,
                )
            };
            unsafe {
                core::arch::asm!("", options(att_syntax));
            }
        }
        (__ret_warn_on != 0) as i64;
        let __ret_warn_on: i32 = ((color_plane as u64) >= ARRAY_SIZE__65!()) as i32;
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
                    c"drm_WARN_ON((color_plane) >= (sizeof(view->gtt.rotated.plane) / sizeof((view->gtt.rotated.plane)[0]) + ((int)sizeof(struct {_Static_assert(!(!(!__builtin_types_compatible_p(typeof((view->gtt.rotated.plane)), typeof(&(view->gtt.rotated.plane)[0])))), \"must be array\");}))))"
                        .as_ptr() as *mut u8,
                )
            };
            let mut __v33: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
            __v33 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                    __SCT__WARN_trap as *const (),
                )
            };
            let mut __v34: *mut bug_entry;
            let mut bug: *mut bug_entry = core::ptr::null_mut();
            unsafe {
                core::arch::asm!(
                    "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                    lateout(reg) bug,
                    sym __slate_asm_string_calc_plane_remap_info_35,
                    sym __slate_asm_string_calc_plane_remap_info_36,
                    const 1516i32,
                    const 2321i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            __v34 = bug;
            unsafe {
                __v33
                    .unwrap()(
                    __v34,
                    dev_driver_string(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    dev_name(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    c"drm_WARN_ON((color_plane) >= (sizeof(view->gtt.rotated.plane) / sizeof((view->gtt.rotated.plane)[0]) + ((int)sizeof(struct {_Static_assert(!(!(!__builtin_types_compatible_p(typeof((view->gtt.rotated.plane)), typeof(&(view->gtt.rotated.plane)[0])))), \"must be array\");}))))"
                        .as_ptr() as *mut u8,
                )
            };
            unsafe {
                core::arch::asm!("", options(att_syntax));
            }
        }
        (__ret_warn_on != 0) as i64;
        let __ret_warn_on: i32 = overflows_type!(
            plane_view_dst_stride_tiles(
                fb,
                color_plane,
                unsafe { (*remap_info).__slate_anon_2.__slate_anon_0.height as u32 },
            )
        ) as i32;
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
                    c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) * 0l)) : (int *)8))), ( (!(((typeof(plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)))(-1)) < ( typeof(plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)))1)) ? (plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))))) : (!(((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1)) ? (plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) < 0 || (plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))))) : (plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) < ((typeof(remap_info->dst_stride))((typeof(remap_info->dst_stride))-((typeof(typeof(remap_info->dst_stride)))((((typeof(typeof(remap_info->dst_stride)))1 << (8*sizeof(typeof(typeof(remap_info->dst_stride))) - 1 - (((typeof(typeof(remap_info->dst_stride)))(-1)) < ( typeof(typeof(remap_info->dst_stride)))1))) - 1) + ((typeof(typeof(remap_info->dst_stride)))1 << (8*sizeof(typeof(typeof(remap_info->dst_stride))) - 1 - (((typeof(typeof(remap_info->dst_stride)))(-1)) < ( typeof(typeof(remap_info->dst_stride)))1)))))-(typeof(remap_info->dst_stride))1)) || (plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1)))))), ({ typeof(remap_info->dst_stride) v = 0; __must_check_overflow(__builtin_add_overflow((plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)), v, &v)); })))"
                        .as_ptr() as *mut u8,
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
                    sym __slate_asm_string_calc_plane_remap_info_40,
                    sym __slate_asm_string_calc_plane_remap_info_41,
                    const 1519i32,
                    const 2321i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            __v39 = bug;
            unsafe {
                __v38
                    .unwrap()(
                    __v39,
                    dev_driver_string(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    dev_name(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) * 0l)) : (int *)8))), ( (!(((typeof(plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)))(-1)) < ( typeof(plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)))1)) ? (plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))))) : (!(((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1)) ? (plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) < 0 || (plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))))) : (plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) < ((typeof(remap_info->dst_stride))((typeof(remap_info->dst_stride))-((typeof(typeof(remap_info->dst_stride)))((((typeof(typeof(remap_info->dst_stride)))1 << (8*sizeof(typeof(typeof(remap_info->dst_stride))) - 1 - (((typeof(typeof(remap_info->dst_stride)))(-1)) < ( typeof(typeof(remap_info->dst_stride)))1))) - 1) + ((typeof(typeof(remap_info->dst_stride)))1 << (8*sizeof(typeof(typeof(remap_info->dst_stride))) - 1 - (((typeof(typeof(remap_info->dst_stride)))(-1)) < ( typeof(typeof(remap_info->dst_stride)))1)))))-(typeof(remap_info->dst_stride))1)) || (plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1)))))), ({ typeof(remap_info->dst_stride) v = 0; __must_check_overflow(__builtin_add_overflow((plane_view_dst_stride_tiles(fb, color_plane, remap_info->height)), v, &v)); })))"
                        .as_ptr() as *mut u8,
                )
            };
            unsafe {
                core::arch::asm!("", options(att_syntax));
            }
        }
        (__ret_warn_on != 0) as i64;
        let __v42: u16 = plane_view_dst_stride_tiles(
            fb,
            color_plane,
            unsafe { (*remap_info).__slate_anon_2.__slate_anon_0.height as u32 },
        ) as u16;
        unsafe {
            (*remap_info).__slate_anon_2.__slate_anon_0.dst_stride = __v42;
        }
        // rotate the x/y offsets to match the GTT view
        drm_rect_init(
            core::ptr::addr_of_mut!(r),
            x,
            y,
            (*dims).width as i32,
            (*dims).height as i32,
        );
        unsafe {
            drm_rect_rotate(
                core::ptr::addr_of_mut!(r),
                ((*remap_info).__slate_anon_2.__slate_anon_0.width as u32)
                    .wrapping_mul(tile_width) as i32,
                ((*remap_info).__slate_anon_2.__slate_anon_0.height as u32)
                    .wrapping_mul(tile_height) as i32,
                DRM_MODE_ROTATE_270 as u32,
            )
        };
        unsafe {
            (*color_plane_info).x = r.x1 as u32;
            (*color_plane_info).y = r.y1 as u32;
            (*color_plane_info).mapping_stride = ((*remap_info).__slate_anon_2.__slate_anon_0.dst_stride
                    as u32)
                .wrapping_mul(tile_height);
            (*color_plane_info).scanout_stride = (*color_plane_info).mapping_stride;
        }
        size = size
            .wrapping_add(
                unsafe {
                    ((*remap_info).__slate_anon_2.__slate_anon_0.dst_stride as i32)
                        .wrapping_mul(
                            (*remap_info).__slate_anon_2.__slate_anon_0.width as i32,
                        ) as u32
                },
            );
        // rotate the tile dimensions to match the GTT view
        swap!(tile_width, tile_height);
    } else {
        let __ret_warn_on: i32 = !i915_gtt_view_is_remapped(
            unsafe { core::ptr::addr_of_mut!((*view).gtt) as *const i915_gtt_view },
        ) as i32;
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
                    c"drm_WARN_ON(!i915_gtt_view_is_remapped(&view->gtt))".as_ptr()
                        as *mut u8,
                )
            };
            let mut __v43: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
            __v43 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                    __SCT__WARN_trap as *const (),
                )
            };
            let mut __v44: *mut bug_entry;
            let mut bug: *mut bug_entry = core::ptr::null_mut();
            unsafe {
                core::arch::asm!(
                    "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                    lateout(reg) bug,
                    sym __slate_asm_string_calc_plane_remap_info_45,
                    sym __slate_asm_string_calc_plane_remap_info_46,
                    const 1539i32,
                    const 2321i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            __v44 = bug;
            unsafe {
                __v43
                    .unwrap()(
                    __v44,
                    dev_driver_string(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    dev_name(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    c"drm_WARN_ON(!i915_gtt_view_is_remapped(&view->gtt))".as_ptr()
                        as *mut u8,
                )
            };
            unsafe {
                core::arch::asm!("", options(att_syntax));
            }
        }
        (__ret_warn_on != 0) as i64;
        let __ret_warn_on: i32 = ((color_plane as u64) >= ARRAY_SIZE__123!()) as i32;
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
                    c"drm_WARN_ON((color_plane) >= (sizeof(view->gtt.remapped.plane) / sizeof((view->gtt.remapped.plane)[0]) + ((int)sizeof(struct {_Static_assert(!(!(!__builtin_types_compatible_p(typeof((view->gtt.remapped.plane)), typeof(&(view->gtt.remapped.plane)[0])))), \"must be array\");}))))"
                        .as_ptr() as *mut u8,
                )
            };
            let mut __v47: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
            __v47 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                    __SCT__WARN_trap as *const (),
                )
            };
            let mut __v48: *mut bug_entry;
            let mut bug: *mut bug_entry = core::ptr::null_mut();
            unsafe {
                core::arch::asm!(
                    "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                    lateout(reg) bug,
                    sym __slate_asm_string_calc_plane_remap_info_49,
                    sym __slate_asm_string_calc_plane_remap_info_50,
                    const 1541i32,
                    const 2321i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            __v48 = bug;
            unsafe {
                __v47
                    .unwrap()(
                    __v48,
                    dev_driver_string(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    dev_name(
                        __drm_to_dev((*display).drm as *const drm_device)
                            as *const device,
                    ),
                    c"drm_WARN_ON((color_plane) >= (sizeof(view->gtt.remapped.plane) / sizeof((view->gtt.remapped.plane)[0]) + ((int)sizeof(struct {_Static_assert(!(!(!__builtin_types_compatible_p(typeof((view->gtt.remapped.plane)), typeof(&(view->gtt.remapped.plane)[0])))), \"must be array\");}))))"
                        .as_ptr() as *mut u8,
                )
            };
            unsafe {
                core::arch::asm!("", options(att_syntax));
            }
        }
        (__ret_warn_on != 0) as i64;
        if (unsafe { (*view).gtt.__slate_anon_1.remapped.plane_alignment }) != 0 {
            let aligned_offset: u32 = unsafe {
                ALIGN__2!(
                    gtt_offset,
                    (*view).gtt.__slate_anon_1.remapped.plane_alignment
                )
            };
            size = size.wrapping_add(aligned_offset.wrapping_sub(gtt_offset));
            gtt_offset = aligned_offset;
        }
        unsafe {
            (*color_plane_info).x = x as u32;
            (*color_plane_info).y = y as u32;
        }
        if (unsafe { (*remap_info).__slate_bits_0.__get_linear() as i32 }) != 0 {
            unsafe {
                (*color_plane_info).mapping_stride = *(*fb).base.pitches
                    .as_ptr()
                    .wrapping_offset(color_plane as isize);
                (*color_plane_info).scanout_stride = (*color_plane_info).mapping_stride;
            }
            size = size.wrapping_add(unsafe { (*remap_info).__slate_anon_2.size });
        } else {
            let mut dst_stride: u32 = 0;
            // The hardware automagically calculates the CCS AUX surface
            // stride from the main surface stride so can't really remap a
            // smaller subset (unless we'd remap in whole AUX page units).
            if intel_fb_needs_pot_stride_remap(fb)
                && intel_fb_is_ccs_modifier(unsafe { (*fb).base.modifier }) {
                dst_stride = unsafe {
                    (*remap_info).__slate_anon_2.__slate_anon_0.src_stride as u32
                };
            } else {
                dst_stride = unsafe {
                    (*remap_info).__slate_anon_2.__slate_anon_0.width as u32
                };
            }
            dst_stride = plane_view_dst_stride_tiles(fb, color_plane, dst_stride);
            let __ret_warn_on: i32 = overflows_type!(dst_stride) as i32;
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
                        c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(dst_stride) * 0l)) : (int *)8))), ( (!(((typeof(dst_stride))(-1)) < ( typeof(dst_stride))1)) ? (dst_stride) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))))) : (!(((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1)) ? (dst_stride) < 0 || (dst_stride) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))))) : (dst_stride) < ((typeof(remap_info->dst_stride))((typeof(remap_info->dst_stride))-((typeof(typeof(remap_info->dst_stride)))((((typeof(typeof(remap_info->dst_stride)))1 << (8*sizeof(typeof(typeof(remap_info->dst_stride))) - 1 - (((typeof(typeof(remap_info->dst_stride)))(-1)) < ( typeof(typeof(remap_info->dst_stride)))1))) - 1) + ((typeof(typeof(remap_info->dst_stride)))1 << (8*sizeof(typeof(typeof(remap_info->dst_stride))) - 1 - (((typeof(typeof(remap_info->dst_stride)))(-1)) < ( typeof(typeof(remap_info->dst_stride)))1)))))-(typeof(remap_info->dst_stride))1)) || (dst_stride) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1)))))), ({ typeof(remap_info->dst_stride) v = 0; __must_check_overflow(__builtin_add_overflow((dst_stride), v, &v)); })))"
                            .as_ptr() as *mut u8,
                    )
                };
                let mut __v52: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v52 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v53: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_calc_plane_remap_info_54,
                        sym __slate_asm_string_calc_plane_remap_info_55,
                        const 1575i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v53 = bug;
                unsafe {
                    __v52
                        .unwrap()(
                        __v53,
                        dev_driver_string(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        dev_name(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        c"drm_WARN_ON(__builtin_choose_expr((sizeof(int) == sizeof(*(8 ? ((void *)((long)(dst_stride) * 0l)) : (int *)8))), ( (!(((typeof(dst_stride))(-1)) < ( typeof(dst_stride))1)) ? (dst_stride) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))))) : (!(((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1)) ? (dst_stride) < 0 || (dst_stride) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))))) : (dst_stride) < ((typeof(remap_info->dst_stride))((typeof(remap_info->dst_stride))-((typeof(typeof(remap_info->dst_stride)))((((typeof(typeof(remap_info->dst_stride)))1 << (8*sizeof(typeof(typeof(remap_info->dst_stride))) - 1 - (((typeof(typeof(remap_info->dst_stride)))(-1)) < ( typeof(typeof(remap_info->dst_stride)))1))) - 1) + ((typeof(typeof(remap_info->dst_stride)))1 << (8*sizeof(typeof(typeof(remap_info->dst_stride))) - 1 - (((typeof(typeof(remap_info->dst_stride)))(-1)) < ( typeof(typeof(remap_info->dst_stride)))1)))))-(typeof(remap_info->dst_stride))1)) || (dst_stride) > ((typeof(remap_info->dst_stride))((((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1))) - 1) + ((typeof(remap_info->dst_stride))1 << (8*sizeof(typeof(remap_info->dst_stride)) - 1 - (((typeof(remap_info->dst_stride))(-1)) < ( typeof(remap_info->dst_stride))1)))))), ({ typeof(remap_info->dst_stride) v = 0; __must_check_overflow(__builtin_add_overflow((dst_stride), v, &v)); })))"
                            .as_ptr() as *mut u8,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            let __v56: u16 = dst_stride as u16;
            unsafe {
                (*remap_info).__slate_anon_2.__slate_anon_0.dst_stride = __v56;
                (*color_plane_info).mapping_stride = dst_stride
                    .wrapping_mul(tile_width)
                    .wrapping_mul(
                        *(*(*fb).base.format).__slate_anon_3.cpp
                            .as_ptr()
                            .wrapping_offset(color_plane as isize) as u32,
                    );
                (*color_plane_info).scanout_stride = plane_view_scanout_stride(
                    fb,
                    color_plane,
                    tile_width,
                    (*remap_info).__slate_anon_2.__slate_anon_0.src_stride as u32,
                    dst_stride,
                );
            }
            size = size
                .wrapping_add(
                    dst_stride
                        .wrapping_mul(
                            unsafe {
                                (*remap_info).__slate_anon_2.__slate_anon_0.height as u32
                            },
                        ),
                );
        }
    }
    // We only keep the x/y offsets, so push all of the gtt offset into
    // the x/y offsets.  x,y will hold the first pixel of the framebuffer
    // plane from the start of the remapped/rotated gtt mapping.
    if (unsafe { (*remap_info).__slate_bits_0.__get_linear() as i32 }) != 0 {
        unsafe {
            intel_adjust_linear_offset(
                core::ptr::addr_of_mut!((*color_plane_info).x) as *mut i32,
                core::ptr::addr_of_mut!((*color_plane_info).y) as *mut i32,
                *(*(*fb).base.format).__slate_anon_3.cpp
                    .as_ptr()
                    .wrapping_offset(color_plane as isize) as u32,
                (*color_plane_info).mapping_stride,
                gtt_offset.wrapping_mul(tile_size),
                0u32,
            )
        };
    } else {
        unsafe {
            intel_adjust_tile_offset(
                core::ptr::addr_of_mut!((*color_plane_info).x) as *mut i32,
                core::ptr::addr_of_mut!((*color_plane_info).y) as *mut i32,
                tile_width,
                tile_height,
                tile_size,
                (*remap_info).__slate_anon_2.__slate_anon_0.dst_stride as u32,
                gtt_offset.wrapping_mul(tile_size),
                0u32,
            )
        };
    }
    size
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_731: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_732: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_733: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_734: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_735: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_736: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_737: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_738: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_739: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_740: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_741: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

/// Return number of tiles @color_plane needs.
fn calc_plane_normal_size(
    fb: *const intel_framebuffer,
    color_plane: i32,
    dims: &fb_plane_view_dims,
    x: i32,
    y: i32,
) -> u32 {
    let mut tiles: u32 = 0;
    if is_surface_linear(unsafe { core::ptr::addr_of!((*fb).base) }, color_plane) {
        tiles = plane_view_linear_tiles(fb, color_plane, dims, x, y);
    } else {
        tiles = plane_view_src_stride_tiles(fb, color_plane, dims)
            .wrapping_mul(plane_view_height_tiles(fb, color_plane, dims, y));
        // If the plane isn't horizontally tile aligned,
        // we need one more tile.
        if x != 0 {
            tiles = tiles.wrapping_add(1);
        }
    }
    tiles
}

fn intel_fb_view_init(
    display: *mut intel_display,
    view: *mut intel_fb_view,
    view_type: u32,
    fb: *const intel_framebuffer,
) {
    unsafe {
        memset(view as *mut (), 0i32, core::mem::size_of::<intel_fb_view>() as u64)
    };
    unsafe {
        (*view).gtt.r#type = view_type;
    }
    if i915_gtt_view_is_remapped(
        unsafe { core::ptr::addr_of_mut!((*view).gtt) as *const i915_gtt_view },
    ) && intel_fb_needs_pot_stride_remap(fb) {
        unsafe {
            (*view).gtt.__slate_anon_1.remapped.plane_alignment = ((SZ_2M as u64)
                / PAGE_SIZE!()) as u32;
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn intel_fb_supports_90_270_rotation(fb: *const intel_framebuffer) -> bool {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).base.dev) };
    if (DISPLAY_VER!(display) as i32) >= 13 {
        return false;
    }
    (unsafe { (*fb).base.modifier }) == I915_FORMAT_MOD_Y_TILED!()
        || (unsafe { (*fb).base.modifier }) == I915_FORMAT_MOD_Yf_TILED!()
}

fn intel_fb_min_alignment(fb: *const drm_framebuffer) -> u32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).dev) };
    let mut plane: *mut intel_plane = core::ptr::null_mut();
    let mut min_alignment: u32 = 0;
    let mut __v1: *mut intel_plane;
    __v1 = unsafe {
        ((((*core::ptr::addr_of_mut!((*(*display).drm).mode_config.plane_list)).next
                as *mut ()) as *const u8)
            .wrapping_offset(-(offsetof__6!() as isize)) as *mut ()) as *mut intel_plane
    };
    plane = __v1;
    while (unsafe {
        list_is_head(
            core::ptr::addr_of_mut!((*plane).base.head) as *const list_head,
            core::ptr::addr_of_mut!((*(*display).drm).mode_config.plane_list)
                as *const list_head,
        )
    }) == 0 {
        let mut plane_min_alignment: u32 = 0;
        if unsafe {
            drm_plane_has_format(
                core::ptr::addr_of_mut!((*plane).base),
                (*(*fb).format).format,
                (*fb).modifier,
            )
        } {
            plane_min_alignment = unsafe {
                (*plane).min_alignment.unwrap()(plane, fb, 0i32)
            };
            let __ret_warn_on: i32 = (plane_min_alignment != 0
                && !is_power_of_2(plane_min_alignment as u64)) as i32;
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
                        c"drm_WARN_ON(plane_min_alignment && !is_power_of_2(plane_min_alignment))"
                            .as_ptr() as *mut u8,
                    )
                };
                let mut __v3: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
                __v3 = unsafe {
                    core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                        __SCT__WARN_trap as *const (),
                    )
                };
                let mut __v4: *mut bug_entry;
                let mut bug: *mut bug_entry = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                        lateout(reg) bug,
                        sym __slate_asm_string_intel_fb_min_alignment_5,
                        sym __slate_asm_string_intel_fb_min_alignment_6,
                        const 1672i32,
                        const 2321i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                __v4 = bug;
                unsafe {
                    __v3
                        .unwrap()(
                        __v4,
                        dev_driver_string(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        dev_name(
                            __drm_to_dev((*display).drm as *const drm_device)
                                as *const device,
                        ),
                        c"drm_WARN_ON(plane_min_alignment && !is_power_of_2(plane_min_alignment))"
                            .as_ptr() as *mut u8,
                    )
                };
                unsafe {
                    core::arch::asm!("", options(att_syntax));
                }
            }
            (__ret_warn_on != 0) as i64;
            if !unsafe { intel_plane_needs_physical(plane) } {
                let mut __v7: u32;
                let __UNIQUE_ID_x__743: u32 = min_alignment;
                let __UNIQUE_ID_y__744: u32 = plane_min_alignment;
                if __types_ok__2!(__UNIQUE_ID_x__743, __UNIQUE_ID_y__744) == 0 {
                    unsafe { __compiletime_assert_745() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v7 = if __UNIQUE_ID_x__743 > __UNIQUE_ID_y__744 {
                    __UNIQUE_ID_x__743
                } else {
                    __UNIQUE_ID_y__744
                };
                min_alignment = __v7;
            }
        }
        let mut __v8: *mut intel_plane;
        __v8 = unsafe {
            ((((*plane).base.head.next as *mut ()) as *const u8)
                .wrapping_offset(-(offsetof__6!() as isize)) as *mut ())
                as *mut intel_plane
        };
        plane = __v8;
    }
    min_alignment
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_742: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn intel_fb_vtd_guard(fb: *const drm_framebuffer) -> u32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).dev) };
    let mut plane: *mut intel_plane = core::ptr::null_mut();
    let mut vtd_guard: u32 = 0;
    let mut __v1: *mut intel_plane;
    __v1 = unsafe {
        ((((*core::ptr::addr_of_mut!((*(*display).drm).mode_config.plane_list)).next
                as *mut ()) as *const u8)
            .wrapping_offset(-(offsetof__6!() as isize)) as *mut ()) as *mut intel_plane
    };
    plane = __v1;
    while (unsafe {
        list_is_head(
            core::ptr::addr_of_mut!((*plane).base.head) as *const list_head,
            core::ptr::addr_of_mut!((*(*display).drm).mode_config.plane_list)
                as *const list_head,
        )
    }) == 0 {
        if unsafe {
            drm_plane_has_format(
                core::ptr::addr_of_mut!((*plane).base),
                (*(*fb).format).format,
                (*fb).modifier,
            )
        } {
            vtd_guard = unsafe { max_t__4!(u32, vtd_guard, (*plane).vtd_guard) };
        }
        let mut __v4: *mut intel_plane;
        __v4 = unsafe {
            ((((*plane).base.head.next as *mut ()) as *const u8)
                .wrapping_offset(-(offsetof__6!() as isize)) as *mut ())
                as *mut intel_plane
        };
        plane = __v4;
    }
    vtd_guard
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_748: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn intel_plane_remap_gtt(plane_state: *mut intel_plane_state) {
    let display: *mut intel_display = to_intel_display__9!(plane_state);
    let fb: *mut drm_framebuffer = unsafe { (*plane_state).hw.fb };
    let intel_fb: *mut intel_framebuffer = to_intel_framebuffer!(fb);
    let rotation: u32 = unsafe { (*plane_state).hw.rotation };
    let num_planes: i32 = unsafe { (*(*fb).format).num_planes as i32 };
    let mut src_x: u32 = 0;
    let mut src_y: u32 = 0;
    let mut src_w: u32 = 0;
    let mut src_h: u32 = 0;
    let mut gtt_offset: u32 = 0;
    intel_fb_view_init(
        display,
        unsafe { core::ptr::addr_of_mut!((*plane_state).view) },
        (if drm_rotation_90_or_270(rotation) {
            I915_GTT_VIEW_ROTATED as i32
        } else {
            I915_GTT_VIEW_REMAPPED as i32
        }) as u32,
        intel_fb as *const intel_framebuffer,
    );
    src_x = ((unsafe { (*plane_state).uapi.src.x1 }) >> 16i32) as u32;
    src_y = ((unsafe { (*plane_state).uapi.src.y1 }) >> 16i32) as u32;
    src_w = (drm_rect_width(
        unsafe { core::ptr::addr_of_mut!((*plane_state).uapi.src) as *const drm_rect },
    ) >> 16i32) as u32;
    src_h = (drm_rect_height(
        unsafe { core::ptr::addr_of_mut!((*plane_state).uapi.src) as *const drm_rect },
    ) >> 16i32) as u32;
    let __ret_warn_on: i32 = intel_fb_is_ccs_modifier(unsafe { (*fb).modifier }) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                dev_name(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                c"drm_WARN_ON(intel_fb_is_ccs_modifier(fb->modifier))".as_ptr()
                    as *mut u8,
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
                sym __slate_asm_string_intel_plane_remap_gtt_4,
                sym __slate_asm_string_intel_plane_remap_gtt_5,
                const 1856i32,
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
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                dev_name(
                    __drm_to_dev((*display).drm as *const drm_device) as *const device,
                ),
                c"drm_WARN_ON(intel_fb_is_ccs_modifier(fb->modifier))".as_ptr()
                    as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    (__ret_warn_on != 0) as i64;
    // Make src coordinates relative to the viewport
    drm_rect_translate(
        unsafe { core::ptr::addr_of_mut!((*plane_state).uapi.src) },
        (src_x << 16i32).wrapping_neg() as i32,
        (src_y << 16i32).wrapping_neg() as i32,
    );
    // Rotate src coordinates to match rotated GTT view
    if drm_rotation_90_or_270(rotation) {
        unsafe {
            drm_rect_rotate(
                core::ptr::addr_of_mut!((*plane_state).uapi.src),
                (src_w << 16i32) as i32,
                (src_h << 16i32) as i32,
                DRM_MODE_ROTATE_270 as u32,
            )
        };
    }
    for i in 0..num_planes {
        let hsub: u32 = (if i != 0 {
            unsafe { (*(*fb).format).hsub as i32 }
        } else {
            1i32
        }) as u32;
        let vsub: u32 = (if i != 0 {
            unsafe { (*(*fb).format).vsub as i32 }
        } else {
            1i32
        }) as u32;
        let mut view_dims: fb_plane_view_dims = fb_plane_view_dims::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(view_dims) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize)
            };
        }
        let mut width: u32 = 0;
        let mut height: u32 = 0;
        let mut x: u32 = 0;
        let mut y: u32 = 0;
        let mut offset: u32 = 0;
        x = src_x / hsub;
        y = src_y / vsub;
        width = src_w / hsub;
        height = src_h / vsub;
        init_plane_view_dims(
            intel_fb as *const intel_framebuffer,
            i,
            width,
            height,
            &mut view_dims,
        );
        // First pixel of the src viewport from the
        // start of the normal gtt mapping.
        x = x
            .wrapping_add(
                unsafe {
                    (*(*intel_fb).normal_view.color_plane
                        .as_mut_ptr()
                        .wrapping_offset(i as isize)).x
                },
            );
        y = y
            .wrapping_add(
                unsafe {
                    (*(*intel_fb).normal_view.color_plane
                        .as_mut_ptr()
                        .wrapping_offset(i as isize)).y
                },
            );
        offset = calc_plane_aligned_offset(
            intel_fb as *const intel_framebuffer,
            i,
            core::ptr::addr_of_mut!(x) as *mut i32,
            core::ptr::addr_of_mut!(y) as *mut i32,
        );
        gtt_offset = gtt_offset
            .wrapping_add(
                {
                    let __t0 = unsafe { core::ptr::addr_of_mut!((*plane_state).view) };
                    calc_plane_remap_info(
                        intel_fb as *const intel_framebuffer,
                        i,
                        &view_dims,
                        offset,
                        gtt_offset,
                        x as i32,
                        y as i32,
                        __t0,
                    )
                },
            );
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_758: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[unsafe(no_mangle)]
extern "C" fn intel_rotation_info_size(rot_info: *const intel_rotation_info) -> u32 {
    let mut size: u32 = 0;
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__191!() {
        size = size
            .wrapping_add(
                unsafe {
                    ((*(*rot_info).plane
                            .as_ptr()
                            .wrapping_offset(
                                i as isize,
                            )).__slate_anon_2.__slate_anon_0.dst_stride as i32)
                        .wrapping_mul(
                            (*(*rot_info).plane
                                .as_ptr()
                                .wrapping_offset(
                                    i as isize,
                                )).__slate_anon_2.__slate_anon_0.width as i32,
                        ) as u32
                },
            );
        i = i.wrapping_add(1);
    }
    size
}

#[unsafe(no_mangle)]
extern "C" fn intel_remapped_info_size(rem_info: *const intel_remapped_info) -> u32 {
    let mut size: u32 = 0;
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__12!() {
        let plane_size: u32 = if (unsafe {
            (*(core::ptr::addr_of!((*rem_info).plane)
                        as *const intel_remapped_plane_info)
                    .wrapping_offset(i as isize)).__slate_bits_0
                .__get_linear() as i32
        }) != 0 {
            unsafe {
                core::ptr::addr_of!((*(core::ptr::addr_of!((*rem_info).plane)
                            as *const intel_remapped_plane_info)
                        .wrapping_offset(i as isize)).__slate_anon_2.size)
                    .read_unaligned()
            }
        } else {
            unsafe {
                (core::ptr::addr_of!((*(core::ptr::addr_of!((*rem_info).plane)
                                as *const intel_remapped_plane_info)
                            .wrapping_offset(
                                i as isize,
                            )).__slate_anon_2.__slate_anon_0.dst_stride)
                        .read_unaligned() as i32)
                    .wrapping_mul(
                        core::ptr::addr_of!((*(core::ptr::addr_of!((*rem_info).plane)
                                    as *const intel_remapped_plane_info)
                                .wrapping_offset(
                                    i as isize,
                                )).__slate_anon_2.__slate_anon_0.height)
                            .read_unaligned() as i32,
                    ) as u32
            }
        };
        if plane_size != 0 {
            if (unsafe { (*rem_info).plane_alignment }) != 0 {
                size = unsafe { ALIGN__2!(size, (*rem_info).plane_alignment) };
            }
            size = size.wrapping_add(plane_size);
        }
        i = i.wrapping_add(1);
    }
    size
}

#[unsafe(no_mangle)]
extern "C" fn intel_fb_fill_view(
    fb: *const intel_framebuffer,
    rotation: u32,
    view: *mut intel_fb_view,
) {
    if drm_rotation_90_or_270(rotation) {
        unsafe {
            *view = (*fb).__slate_anon_3.rotated_view;
        }
    } else {
        if intel_fb_needs_pot_stride_remap(fb) {
            unsafe {
                *view = (*fb).__slate_anon_3.remapped_view;
            }
        } else {
            unsafe {
                *view = (*fb).normal_view;
            }
        }
    }
}

/// Convert the x/y offsets into a linear offset.
/// Only valid with 0/180 degree rotation, which is fine since linear
/// offset is only used with linear buffers on pre-hsw and tiled buffers
/// with gen2/3, and 90/270 degree rotations isn't supported on any of them.
#[unsafe(no_mangle)]
extern "C" fn intel_fb_xy_to_linear(
    x: i32,
    y: i32,
    plane_state: *const intel_plane_state,
    color_plane: i32,
) -> u32 {
    let fb: *const drm_framebuffer = unsafe {
        (*plane_state).hw.fb as *const drm_framebuffer
    };
    let cpp: u32 = unsafe {
        *(*(*fb).format).__slate_anon_3.cpp
            .as_ptr()
            .wrapping_offset(color_plane as isize) as u32
    };
    let pitch: u32 = unsafe {
        (*(*plane_state).view.color_plane
            .as_ptr()
            .wrapping_offset(color_plane as isize)).mapping_stride
    };
    (y as u32).wrapping_mul(pitch).wrapping_add((x as u32).wrapping_mul(cpp))
}

/// Add the x/y offsets derived from fb->offsets[] to the user
/// specified plane src x/y offsets. The resulting x/y offsets
/// specify the start of scanout from the beginning of the gtt mapping.
#[unsafe(no_mangle)]
extern "C" fn intel_add_fb_offsets(
    x: *mut i32,
    y: *mut i32,
    plane_state: *const intel_plane_state,
    color_plane: i32,
) {
    unsafe {
        *x = (*x as u32)
            .wrapping_add(
                (*(*plane_state).view.color_plane
                    .as_ptr()
                    .wrapping_offset(color_plane as isize)).x,
            ) as i32;
        *y = (*y as u32)
            .wrapping_add(
                (*(*plane_state).view.color_plane
                    .as_ptr()
                    .wrapping_offset(color_plane as isize)).y,
            ) as i32;
    }
}

fn intel_fb_max_stride(
    display: *mut intel_display,
    info: *const drm_format_info,
    modifier: u64,
) -> u32 {
    // Arbitrary limit for gen4+ chosen to match the
    // render engine max stride.
    //
    // The new CCS hash mode makes remapping impossible
    let __v0: bool = (DISPLAY_VER!(display) as i32) < 4
        || intel_fb_is_ccs_modifier(modifier);
    if __v0 || intel_fb_modifier_uses_dpt(display, modifier) {
        return unsafe { intel_plane_fb_max_stride(display, info, modifier) };
    } else {
        if (DISPLAY_VER!(display) as i32) >= 7 {
            return 256i32.wrapping_mul(1024i32) as u32;
        } else {
            return 128i32.wrapping_mul(1024i32) as u32;
        }
    }
}

fn intel_fb_stride_alignment(fb: *const drm_framebuffer, color_plane: i32) -> u32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).dev) };
    let mut tile_width: u32 = 0;
    if is_surface_linear(fb, color_plane) {
        let max_stride: u32 = unsafe {
            intel_plane_fb_max_stride(display, (*fb).format, (*fb).modifier)
        };
        // To make remapping with linear generally feasible
        // we need the stride to be page aligned.
        if (unsafe { *(*fb).pitches.as_ptr().wrapping_offset(color_plane as isize) })
            > max_stride && !intel_fb_is_ccs_modifier(unsafe { (*fb).modifier }) {
            return intel_tile_size(display);
        } else {
            return 64;
        }
    }
    tile_width = intel_tile_width_bytes(fb, color_plane);
    if intel_fb_is_ccs_modifier(unsafe { (*fb).modifier }) {
        // On TGL the surface stride must be 4 tile aligned, mapped by
        // one 64 byte cacheline on the CCS AUX surface.
        if (DISPLAY_VER!(display) as i32) >= 12 {
            tile_width = tile_width.wrapping_mul(4);
        } else {
            if ((DISPLAY_VER!(display) as i32) == 9
                || (unsafe {
                    (*display).platform.__slate_anon_0.__slate_anon_0.__slate_bits_0
                        .__get_geminilake() as i32
                }) != 0) && color_plane == 0 && (unsafe { (*fb).width }) > 3840 {
                tile_width = tile_width.wrapping_mul(4);
            }
        }
        // Display WA #0531: skl,bxt,kbl,glk
        //
        // Render decompression and plane width > 3840
        // combined with horizontal panning requires the
        // plane stride to be a multiple of 4. We'll just
        // require the entire fb to accommodate that to avoid
        // potential runtime errors at plane configuration time.
    }
    tile_width
}

fn intel_plane_check_stride(plane_state: *const intel_plane_state) -> i32 {
    let display: *mut intel_display = to_intel_display__7!(plane_state);
    let plane: *mut intel_plane = unsafe { to_intel_plane!((*plane_state).uapi.plane) };
    let fb: *const drm_framebuffer = unsafe {
        (*plane_state).hw.fb as *const drm_framebuffer
    };
    let rotation: u32 = unsafe { (*plane_state).hw.rotation };
    let mut stride: u32 = 0;
    let mut max_stride: u32 = 0;
    // We ignore stride for all invisible planes that
    // can be remapped. Otherwise we could end up
    // with a false positive when the remapping didn't
    // kick in due the plane being invisible.
    if intel_plane_can_remap(plane_state) && !unsafe { (*plane_state).uapi.visible } {
        return 0;
    }
    // FIXME other color planes?
    stride = unsafe {
        (*(*plane_state).view.color_plane
            .as_ptr()
            .wrapping_offset(0 as isize)).mapping_stride
    };
    max_stride = unsafe {
        (*plane).max_stride.unwrap()(plane, (*fb).format, (*fb).modifier, rotation)
    };
    if stride > max_stride {
        unsafe {
            drm_dbg_kms__6!(
                (*display).drm,
                c"[FB:%d] stride (%d) exceeds [PLANE:%d:%s] max stride (%d)\n".as_ptr()
                    as *mut u8,
                (*fb).base.id,
                stride,
                (*plane).base.base.id,
                (*plane).base.name,
                max_stride
            );
        }
        return EINVAL.wrapping_neg();
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn intel_plane_compute_gtt(plane_state: *mut intel_plane_state) -> i32 {
    let fb: *const intel_framebuffer = unsafe {
        to_intel_framebuffer!((*plane_state).hw.fb) as *const intel_framebuffer
    };
    let rotation: u32 = unsafe { (*plane_state).hw.rotation };
    if ::slate_support::opaque_is_null(fb) {
        return 0;
    }
    if intel_plane_needs_remap(plane_state as *const intel_plane_state) {
        intel_plane_remap_gtt(plane_state);
        // Sometimes even remapping can't overcome
        // the stride limitations :( Can happen with
        // big plane sizes and suitably misaligned
        // offsets.
        return intel_plane_check_stride(plane_state as *const intel_plane_state);
    }
    intel_fb_fill_view(
        fb,
        rotation,
        unsafe { core::ptr::addr_of_mut!((*plane_state).view) },
    );
    // Rotate src coordinates to match rotated GTT view
    if drm_rotation_90_or_270(rotation) {
        unsafe {
            drm_rect_rotate(
                core::ptr::addr_of_mut!((*plane_state).uapi.src),
                ((*fb).base.width << 16i32) as i32,
                ((*fb).base.height << 16i32) as i32,
                DRM_MODE_ROTATE_270 as u32,
            )
        };
    }
    intel_plane_check_stride(plane_state as *const intel_plane_state)
}

#[unsafe(link_section = ".text.slate_distinct.intel_fb.intel_user_framebuffer_destroy")]
extern "C" fn intel_user_framebuffer_destroy(fb: *mut drm_framebuffer) {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*fb).dev) };
    let intel_fb: *mut intel_framebuffer = to_intel_framebuffer!(fb);
    unsafe { drm_framebuffer_cleanup(fb) };
    if intel_fb_uses_dpt(fb as *const drm_framebuffer) {
        unsafe { intel_parent_dpt_destroy(display, (*intel_fb).dpt) };
    }
    unsafe { intel_bo_framebuffer_fini(intel_fb_bo(fb as *const drm_framebuffer)) };
    unsafe { intel_parent_frontbuffer_put(display, (*intel_fb).frontbuffer) };
    unsafe { kfree((*intel_fb).panic as *const ()) };
    unsafe { kfree(intel_fb as *const ()) };
}

#[unsafe(link_section = ".text.slate_distinct.intel_fb.intel_user_framebuffer_create_handle")]
extern "C" fn intel_user_framebuffer_create_handle(
    fb: *mut drm_framebuffer,
    file: *mut drm_file,
    handle: *mut u32,
) -> i32 {
    let obj: *mut drm_gem_object = intel_fb_bo(fb as *const drm_framebuffer);
    let display: *mut intel_display = unsafe { to_intel_display__4!((*obj).dev) };
    if unsafe { intel_bo_is_userptr(obj) } {
        unsafe {
            drm_dbg!(
                (*display).drm,
                c"attempting to use a userptr for a framebuffer, denied\n".as_ptr()
                    as *mut u8
            );
        }
        return EINVAL.wrapping_neg();
    }
    unsafe { drm_gem_handle_create(file, obj, handle) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct frontbuffer_fence_cb {
    base: dma_fence_cb,
    front: *mut intel_frontbuffer,
}

#[unsafe(link_section = ".text.slate_distinct.intel_fb.intel_user_framebuffer_fence_wake")]
extern "C" fn intel_user_framebuffer_fence_wake(
    dma: *mut dma_fence,
    data: *mut dma_fence_cb,
) {
    let cb: *mut frontbuffer_fence_cb = container_of__13!(data);
    unsafe { intel_frontbuffer_queue_flush((*cb).front) };
    unsafe { kfree(cb as *const ()) };
    dma_fence_put(dma);
}

#[unsafe(link_section = ".text.slate_distinct.intel_fb.intel_user_framebuffer_dirty")]
extern "C" fn intel_user_framebuffer_dirty(
    fb: *mut drm_framebuffer,
    file: *mut drm_file,
    flags: u32,
    color: u32,
    clips: *mut drm_clip_rect,
    num_clips: u32,
) -> i32 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let obj: *mut drm_gem_object = intel_fb_bo(fb as *const drm_framebuffer);
    let front: *mut intel_frontbuffer = to_intel_frontbuffer(fb);
    let mut fence: *mut dma_fence = core::ptr::null_mut();
    let mut cb: *mut frontbuffer_fence_cb = core::ptr::null_mut();
    let mut ret: i32 = 0;
    if atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*front).bits) as *const __SlateRecord_types_h_188
        },
    ) == 0 {
        return 0;
    }
    if !unsafe { dma_resv_test_signaled((*obj).resv, dma_resv_usage_rw(false)) } {
        ret = unsafe {
            dma_resv_get_singleton(
                (*obj).resv,
                dma_resv_usage_rw(false),
                core::ptr::addr_of_mut!(fence),
            )
        };
        if !(ret != 0 || ::slate_support::opaque_is_null(fence)) {
            let mut __v0: *mut frontbuffer_fence_cb;
            let __obj_size: u64 = size_mul(
                core::mem::size_of::<frontbuffer_fence_cb>() as u64,
                1u64,
            );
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
            __v0 = __v1 as *mut frontbuffer_fence_cb;
            cb = __v0;
            if ::slate_support::opaque_is_null(cb) {
                dma_fence_put(fence);
                ret = ENOMEM.wrapping_neg();
            } else {
                unsafe {
                    (*cb).front = front;
                }
                intel_frontbuffer_invalidate(front, ORIGIN_DIRTYFB);
                ret = unsafe {
                    dma_fence_add_callback(
                        fence,
                        core::ptr::addr_of_mut!((*cb).base),
                        Some(intel_user_framebuffer_fence_wake),
                    )
                };
                if ret != 0 {
                    intel_user_framebuffer_fence_wake(
                        fence,
                        unsafe { core::ptr::addr_of_mut!((*cb).base) },
                    );
                    if ret == ENOENT.wrapping_neg() {
                        ret = 0;
                    }
                }
                return ret;
            }
        }
    }
    intel_frontbuffer_flush(front, ORIGIN_DIRTYFB);
    ret
}

static intel_fb_funcs: __SlateConst<drm_framebuffer_funcs> = __SlateConst(
    drm_framebuffer_funcs {
        destroy: Some(intel_user_framebuffer_destroy),
        create_handle: Some(intel_user_framebuffer_create_handle),
        dirty: Some(intel_user_framebuffer_dirty),
    },
);

#[unsafe(no_mangle)]
extern "C" fn intel_framebuffer_init(
    intel_fb: *mut intel_framebuffer,
    obj: *mut drm_gem_object,
    info: *const drm_format_info,
    mode_cmd: *mut drm_mode_fb_cmd2,
) -> i32 {
    let display: *mut intel_display = unsafe { to_intel_display__4!((*obj).dev) };
    let fb: *mut drm_framebuffer = unsafe { core::ptr::addr_of_mut!((*intel_fb).base) };
    let mut max_stride: u32 = 0;
    let mut ret: i32 = 0;
    let mut i: i32 = 0;
    unsafe {
        (*intel_fb).panic = intel_parent_panic_alloc(display);
    }
    if ::slate_support::opaque_is_null(unsafe { (*intel_fb).panic }) {
        return ENOMEM.wrapping_neg();
    }
    // intel_parent_frontbuffer_get() must be done before
    // intel_bo_framebuffer_init() to avoid set_tiling vs. addfb race.
    unsafe {
        (*intel_fb).frontbuffer = intel_parent_frontbuffer_get(display, obj);
    }
    if ::slate_support::opaque_is_null(unsafe { (*intel_fb).frontbuffer }) {
        ret = ENOMEM.wrapping_neg();
    } else {
        ret = unsafe { intel_bo_framebuffer_init(obj, mode_cmd) };
        '__slate_break_1: {
            if ret == 0 {
                '__slate_break_2: {
                    if !unsafe {
                        drm_any_plane_has_format(
                            (*display).drm,
                            (*mode_cmd).pixel_format,
                            *(*mode_cmd).modifier
                                .as_mut_ptr()
                                .wrapping_offset(0 as isize),
                        )
                    } {
                        unsafe {
                            drm_dbg_kms__3!(
                                (*display).drm,
                                c"unsupported pixel format %p4cc / modifier 0x%llx\n"
                                    .as_ptr() as *mut u8,
                                core::ptr::addr_of_mut!((*mode_cmd).pixel_format),
                                *(*mode_cmd).modifier
                                    .as_mut_ptr()
                                    .wrapping_offset(0 as isize)
                            );
                        }
                        ret = EINVAL.wrapping_neg();
                    } else {
                        max_stride = intel_fb_max_stride(
                            display,
                            info,
                            unsafe {
                                *(*mode_cmd).modifier
                                    .as_mut_ptr()
                                    .wrapping_offset(0 as isize)
                            },
                        );
                        if (unsafe {
                            *(*mode_cmd).pitches.as_mut_ptr().wrapping_offset(0 as isize)
                        }) > max_stride {
                            unsafe {
                                drm_dbg_kms__4!(
                                    (*display).drm,
                                    c"%s pitch (%u) must be at most %d\n".as_ptr() as *mut u8,
                                    if *(*mode_cmd).modifier
                                        .as_mut_ptr()
                                        .wrapping_offset(0 as isize) != DRM_FORMAT_MOD_LINEAR!() {
                                        c"tiled".as_ptr() as *mut u8
                                    } else {
                                        c"linear".as_ptr() as *mut u8
                                    },
                                    *(*mode_cmd).pitches
                                        .as_mut_ptr()
                                        .wrapping_offset(0 as isize),
                                    max_stride
                                );
                            }
                            ret = EINVAL.wrapping_neg();
                        } else {
                            // FIXME need to adjust LINOFF/TILEOFF accordingly.
                            if (unsafe {
                                *(*mode_cmd).offsets
                                    .as_mut_ptr()
                                    .wrapping_offset(0 as isize)
                            }) != 0 {
                                unsafe {
                                    drm_dbg_kms__2!(
                                        (*display).drm,
                                        c"plane 0 offset (0x%08x) must be 0\n".as_ptr() as *mut u8,
                                        *(*mode_cmd).offsets
                                            .as_mut_ptr()
                                            .wrapping_offset(0 as isize)
                                    );
                                }
                                ret = EINVAL.wrapping_neg();
                            } else {
                                unsafe {
                                    drm_helper_mode_fill_fb_struct(
                                        (*display).drm,
                                        fb,
                                        info,
                                        mode_cmd as *const drm_mode_fb_cmd2,
                                    )
                                };
                                i = 0;
                                while i < unsafe { (*(*fb).format).num_planes as i32 } {
                                    let mut stride_alignment: u32 = 0;
                                    if unsafe {
                                        *(*mode_cmd).handles
                                            .as_mut_ptr()
                                            .wrapping_offset(i as isize)
                                            != *(*mode_cmd).handles
                                                .as_mut_ptr()
                                                .wrapping_offset(0 as isize)
                                    } {
                                        unsafe {
                                            drm_dbg_kms__2!(
                                                (*display).drm,
                                                c"bad plane %d handle\n".as_ptr() as *mut u8,
                                                i
                                            );
                                        }
                                        ret = EINVAL.wrapping_neg();
                                        break '__slate_break_2;
                                    }
                                    stride_alignment = intel_fb_stride_alignment(
                                        fb as *const drm_framebuffer,
                                        i,
                                    );
                                    if (unsafe {
                                        *(*fb).pitches.as_mut_ptr().wrapping_offset(i as isize)
                                    }) & stride_alignment.wrapping_sub(1) != 0 {
                                        unsafe {
                                            drm_dbg_kms__4!(
                                                (*display).drm,
                                                c"plane %d pitch (%d) must be at least %u byte aligned\n"
                                                    .as_ptr() as *mut u8,
                                                i,
                                                *(*fb).pitches.as_mut_ptr().wrapping_offset(i as isize),
                                                stride_alignment
                                            );
                                        }
                                        ret = EINVAL.wrapping_neg();
                                        break '__slate_break_2;
                                    }
                                    if intel_fb_is_gen12_ccs_aux_plane(
                                        fb as *const drm_framebuffer,
                                        i,
                                    ) {
                                        let ccs_aux_stride: u32 = gen12_ccs_aux_stride(intel_fb, i);
                                        if (unsafe {
                                            *(*fb).pitches.as_mut_ptr().wrapping_offset(i as isize)
                                        }) != ccs_aux_stride {
                                            unsafe {
                                                drm_dbg_kms__4!(
                                                    (*display).drm,
                                                    c"ccs aux plane %d pitch (%d) must be %d\n".as_ptr()
                                                        as *mut u8,
                                                    i,
                                                    *(*fb).pitches.as_mut_ptr().wrapping_offset(i as isize),
                                                    ccs_aux_stride
                                                );
                                            }
                                            ret = EINVAL.wrapping_neg();
                                            break '__slate_break_2;
                                        }
                                    }
                                    unsafe {
                                        *(*fb).obj.as_mut_ptr().wrapping_offset(i as isize) = obj;
                                    }
                                    i = i.wrapping_add(1);
                                }
                                ret = intel_fill_fb_info(display, intel_fb);
                                if ret == 0 {
                                    if intel_fb_uses_dpt(fb as *const drm_framebuffer) {
                                        let obj: *mut drm_gem_object = intel_fb_bo(
                                            unsafe {
                                                core::ptr::addr_of_mut!((*intel_fb).base)
                                                    as *const drm_framebuffer
                                            },
                                        );
                                        let mut dpt: *mut intel_dpt = core::ptr::null_mut();
                                        let mut size: u64 = 0;
                                        if intel_fb_needs_pot_stride_remap(
                                            intel_fb as *const intel_framebuffer,
                                        ) {
                                            size = intel_remapped_info_size(
                                                unsafe {
                                                    core::ptr::addr_of_mut!((*intel_fb).__slate_anon_3.remapped_view.gtt.__slate_anon_1.remapped)
                                                        as *const intel_remapped_info
                                                },
                                            ) as u64;
                                        }
                                        dpt = unsafe {
                                            intel_parent_dpt_create(display, obj, size)
                                        };
                                        if IS_ERR(dpt as *const ()) {
                                            unsafe {
                                                drm_dbg_kms!(
                                                    (*display).drm,
                                                    c"failed to create DPT\n".as_ptr() as *mut u8
                                                );
                                            }
                                            ret = PTR_ERR(dpt as *const ()) as i32;
                                            break '__slate_break_1;
                                        }
                                        unsafe {
                                            (*intel_fb).dpt = dpt;
                                        }
                                    }
                                    ret = unsafe {
                                        drm_framebuffer_init(
                                            (*display).drm,
                                            fb,
                                            core::ptr::addr_of!(intel_fb_funcs.0),
                                        )
                                    };
                                    if ret != 0 {
                                        dev_printk_index_wrap!(
                                            __drm_to_dev(
                                                unsafe { (*display).drm as *const drm_device },
                                            ),
                                            c"[drm] *ERROR* framebuffer init failed %d\n".as_ptr()
                                                as *mut u8,
                                            ret
                                        );
                                    } else {
                                        return 0;
                                    }
                                    if intel_fb_uses_dpt(fb as *const drm_framebuffer) {
                                        unsafe {
                                            intel_parent_dpt_destroy(display, (*intel_fb).dpt)
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
                unsafe { intel_bo_framebuffer_fini(obj) };
            }
        }
        unsafe { intel_parent_frontbuffer_put(display, (*intel_fb).frontbuffer) };
    }
    unsafe { kfree((*intel_fb).panic as *const ()) };
    ret
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.intel_fb.intel_user_framebuffer_create")]
extern "C" fn intel_user_framebuffer_create(
    dev: *mut drm_device,
    filp: *mut drm_file,
    info: *const drm_format_info,
    user_mode_cmd: *const drm_mode_fb_cmd2,
) -> *mut drm_framebuffer {
    let display: *mut intel_display = to_intel_display__4!(dev);
    let mut fb: *mut drm_framebuffer = core::ptr::null_mut();
    let mut obj: *mut drm_gem_object = core::ptr::null_mut();
    let mut mode_cmd: drm_mode_fb_cmd2 = unsafe { *user_mode_cmd };
    obj = unsafe {
        intel_bo_framebuffer_lookup(
            display,
            filp,
            core::ptr::addr_of_mut!(mode_cmd) as *const drm_mode_fb_cmd2,
        )
    };
    if IS_ERR(obj as *const ()) {
        return ERR_CAST(obj as *const ()) as *mut drm_framebuffer;
    }
    fb = intel_framebuffer_create(obj, info, core::ptr::addr_of_mut!(mode_cmd));
    drm_gem_object_put(obj);
    fb
}

#[unsafe(no_mangle)]
extern "C" fn intel_framebuffer_alloc() -> *mut intel_framebuffer {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut intel_fb: *mut intel_framebuffer = core::ptr::null_mut();
    let mut __v0: *mut intel_framebuffer;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<intel_framebuffer>() as u64,
        1u64,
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
    __v0 = __v1 as *mut intel_framebuffer;
    intel_fb = __v0;
    if ::slate_support::opaque_is_null(intel_fb) {
        return core::ptr::null_mut::<intel_framebuffer>();
    }
    intel_fb
}

#[unsafe(no_mangle)]
extern "C" fn intel_framebuffer_create(
    obj: *mut drm_gem_object,
    info: *const drm_format_info,
    mode_cmd: *mut drm_mode_fb_cmd2,
) -> *mut drm_framebuffer {
    let mut intel_fb: *mut intel_framebuffer = core::ptr::null_mut();
    let mut ret: i32 = 0;
    intel_fb = intel_framebuffer_alloc();
    if ::slate_support::opaque_is_null(intel_fb) {
        return ERR_PTR(ENOMEM.wrapping_neg() as i64) as *mut drm_framebuffer;
    }
    ret = intel_framebuffer_init(intel_fb, obj, info, mode_cmd);
    if ret == 0 {
        return unsafe { core::ptr::addr_of_mut!((*intel_fb).base) };
    }
    unsafe { kfree(intel_fb as *const ()) };
    ERR_PTR(ret as i64) as *mut drm_framebuffer
}

#[unsafe(no_mangle)]
extern "C" fn intel_fb_bo(fb: *const drm_framebuffer) -> *mut drm_gem_object {
    if !::slate_support::opaque_is_null(fb) {
        unsafe { *(*fb).obj.as_ptr().wrapping_offset(0 as isize) }
    } else {
        core::ptr::null_mut::<drm_gem_object>()
    }
}

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_calc_plane_remap_info_14: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_calc_plane_remap_info_15: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_calc_plane_remap_info_20: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_calc_plane_remap_info_21: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_calc_plane_remap_info_26: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_calc_plane_remap_info_27: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_calc_plane_remap_info_3: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_calc_plane_remap_info_31: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_calc_plane_remap_info_32: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_calc_plane_remap_info_35: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_calc_plane_remap_info_36: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_calc_plane_remap_info_4: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_calc_plane_remap_info_40: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_calc_plane_remap_info_41: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_calc_plane_remap_info_45: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_calc_plane_remap_info_46: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_calc_plane_remap_info_49: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_calc_plane_remap_info_50: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_calc_plane_remap_info_54: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_calc_plane_remap_info_55: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_calc_plane_remap_info_8: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_calc_plane_remap_info_9: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_intel_adjust_aligned_offset_3: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_intel_adjust_aligned_offset_4: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_adjust_tile_offset_0: [u8; 1] = *b"\0";

static __slate_asm_string_intel_adjust_tile_offset_1: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_adjust_tile_offset_2: [u8; 1] = *b"\0";

static __slate_asm_string_intel_adjust_tile_offset_3: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_adjust_tile_offset_4: [u8; 1] = *b"\0";

static __slate_asm_string_intel_adjust_tile_offset_5: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_fb_min_alignment_5: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_intel_fb_min_alignment_6: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_fb_modifier_to_tiling_2: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_intel_fb_modifier_to_tiling_3: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_fb_plane_get_modifiers_8: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_intel_fb_plane_get_modifiers_9: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_fb_rc_ccs_cc_plane_3: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_intel_fb_rc_ccs_cc_plane_4: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_fill_fb_info_2: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_intel_fill_fb_info_3: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_plane_remap_gtt_4: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_intel_plane_remap_gtt_5: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_tile_width_bytes_10: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_tile_width_bytes_3: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_intel_tile_width_bytes_4: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_intel_tile_width_bytes_9: [u8; 26] = *b"Missing case (%s == %ld)\n\0";

static __slate_asm_string_lookup_modifier_1: [u8; 1] = *b"\0";

static __slate_asm_string_lookup_modifier_2: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_main_to_ccs_plane_2: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_main_to_ccs_plane_3: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";

static __slate_asm_string_skl_ccs_to_main_plane_2: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_skl_ccs_to_main_plane_3: [u8; 69] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/i915/display/intel_fb.c\0";
