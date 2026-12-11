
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
//! Copyright 1993 by Theodore Ts'o.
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
//! inhibit tail-call optimization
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
//! const_*() definitions provide good compile-time optimizations when
//! the passed arguments can be resolved at compile time.
//! We do the locked ops that don't return the old value as
//! a mask operation on a byte.
//! Compile time versions of __arch_hweightN()
//! ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
//! @n: parameter
//!
//! constant-capable log of base 2 calculation
//! - this can be used to initialise global variables from constant data, hence
//! the massive ternary operator construction
//!
//! selects the appropriately-sized optimised version depending on sizeof(n)
//! writeable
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
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
//! signal pending
//! New user namespace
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
//! Used in tsk->__state:
//! Instruction opcode for WRMSRNS supported in binutils >= 2.40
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
//! The first word is the work queue pointer and the flags rolled into
//! one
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
//! Keep unconverted code working
//! used to be O_SYNC, see below
//! Valid hint values for F_{GET,SET}_RW_HINT. 0 is "not set", or can be
//! used to clear any hints previously set.
//! Gives us 8 prio classes with 13-bits of data for each class
//! per-IO O_SYNC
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
//! number of env pointers
//! Generic info of form tag = "info"
//! Must be a compile-time constant, so implement it as a macro
//! Resource type
//! Bits set in the VMA until the stack is in its final location
//! kunmap_local - Unmap a page mapped via kmap_local_page().
//! @__addr: An address within the page mapped
//!
//! @__addr can be any address within the mapped page.  Commonly it is the
//! address return from kmap_local_page(), but it can also include offsets.
//!
//! Unmapping should be done in the reverse order of the mapping.  See
//! kmap_local_page() for details.
//! Sizes of name fields. Unused at present.
//! should be >= TASK_COMM_LEN
//! in linux/sched.h
//! hlist_nulls_first_rcu - returns the first element of the hash list.
//! @head: the head of the list.
//! define the enumeration of all cgroup subsystems
//! To avoid confusing the compiler (and generating warnings) with code
//! that attempts to access what would be a 0-element array (i.e. sized
//! to a potentially empty array when CGROUP_SUBSYS_COUNT == 0), this
//! constant expression can be added.
//! Generate SD flag indexes
//! 31 pointers + header align the folio_batch structure to a power of two
//! max pages in prealloc pool
//! We need compat_statfs64 to be packed, because the i386 ABI won't
//! add padding at the end to bring it to a multiple of 8 bytes, but
//! the x86_64 ABI will.
//! Maximum number of blkcg policies allowed to be registered concurrently.
//! Defined here to simplify include dependency.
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
// Note the missing underscores.
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-noinline-function-attribute
// clang: mentioned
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
// informational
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
// The following macros are non-atomic versions of their non-underscored
// counterparts.
// Check that the bitops prototypes are sane
// assign_bit - Assign value to a bit in memory
// @nr: the bit to set
// @addr: the address to start counting from
// @value: the value to assign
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
// No such file or directory
// Argument list too long
// Try again
// Text file busy
// Memory page has hardware error
// restart by calling sys_restart_syscall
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
// idle is polling for TIF_NEED_RESCHED
// re-arm the timer
// SCHED_ISO: reserved but not implemented yet
// disable sas during sighandling
// For trivial one-depth nesting of a lock-class, the following
// global define can be used. (Subsystems with multiple levels
// of nesting should define their own lock-nesting subclasses.)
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
// srcu_read_lock().
// srcu_read_lock_nmisafe().
// 					0x4		// SRCU-lite is no longer with us.
// srcu_read_lock_fast(), also NMI-safe.
// srcu_read_lock_fast_updown().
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
// GFP_ZONE_BAD is a bitmap for all combinations of __GFP_DMA, __GFP_DMA32
// __GFP_HIGHMEM and __GFP_MOVABLE that are not permitted. One flag per
// entry starting with bit 0. Bit is set if the combination is not
// allowed.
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
// Generate SD flag bits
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
const AT_STATX_SYNC_AS_STAT: i32 = 0x0000i32;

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

const BLK_FEAT_ROTATIONAL: u32 = (1u32 << 2i32) as u32;

const BLK_FEAT_WRITE_CACHE: u32 = (1u32 << 0i32) as u32;

const BLK_OPEN_EXCL: u32 = (1i32 << 2i32) as u32;

const BLK_OPEN_WRITE: u32 = (1i32 << 1i32) as u32;

const BLK_STS_IOERR: u8 = 10i32 as u8;

const BLK_STS_OK: i32 = 0i32;

macro_rules! BUGFLAG_TAINT {
    ($taint:expr) => {
        ($taint) << 8i32
    };
}

const CAP_SYS_ADMIN: i32 = 21i32;

const DISK_MAX_PARTS: i32 = 256i32;

const EBADF: i32 = 9i32;

const EBUSY: i32 = 16i32;

const EEXIST: i32 = 17i32;

const EFAULT: i32 = 14i32;

const EINVAL: i32 = 22i32;

const EIOCBQUEUED: i32 = 529i32;

const EIO: i32 = 5i32;

const ENODEV: i32 = 19i32;

const ENOIOCTLCMD: i32 = 515i32;

const ENOMEM: i32 = 12i32;

const ENOSPC: i32 = 28i32;

const ENOSYS: i32 = 38i32;

const ENXIO: i32 = 6i32;

const EOPNOTSUPP: i32 = 95i32;

const EOVERFLOW: i32 = 75i32;

const EPERM: i32 = 1i32;

const FALLOC_FL_KEEP_SIZE: i32 = 0x01i32;

const FALLOC_FL_PUNCH_HOLE: i32 = 0x02i32;

const FALLOC_FL_ZERO_RANGE: i32 = 0x10i32;

const FMODE_CAN_ODIRECT: u32 = (1i32 << 22i32) as u32;

const FMODE_WRITE: u32 = (1i32 << 1i32) as u32;

const GD_SUPPRESS_PART_SCAN: i32 = 5i32;

macro_rules! GFP_KERNEL {
    () => {
        ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32)
            | BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
            | (BIT!(___GFP_IO_BIT as i32) as u32) | (BIT!(___GFP_FS_BIT as i32) as u32)
    };
}

const INT_MAX: i32 = (!0u32 >> 1i32) as i32;

const IOCB_DIRECT: i32 = 1i32 << 17i32;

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

const ITER_DEST: i32 = 0i32;

const ITER_SOURCE: i32 = 1i32;

/// Maximum size for which we actually use a slab cache
macro_rules! KMALLOC_MAX_CACHE_SIZE {
    () => {
        1u64 << 12i32.wrapping_add(1i32)
    };
}

const KMALLOC_MIN_SIZE: i32 = 1i32 << 3i32;

const KMALLOC_SHIFT_LOW: i32 = 3i32;

const LLONG_MAX: i64 = (!0u64 >> 1i32) as i64;

/// LO_FLAGS that can be set using LOOP_CONFIGURE
macro_rules! LOOP_CONFIGURE_SETTABLE_FLAGS {
    () => {
        (LO_FLAGS_READ_ONLY as i32) | (LO_FLAGS_AUTOCLEAR as i32)
            | (LO_FLAGS_PARTSCAN as i32) | (LO_FLAGS_DIRECT_IO as i32)
    };
}

macro_rules! LOOP_IDLE_WORKER_TIMEOUT {
    () => {
        60i32.wrapping_mul(1000i32)
    };
}

const LOOP_MAJOR: i32 = 7i32;

/// LO_FLAGS that can be cleared using LOOP_SET_STATUS(64)
macro_rules! LOOP_SET_STATUS_CLEARABLE_FLAGS {
    () => {
        LO_FLAGS_AUTOCLEAR as i32
    };
}

/// LO_FLAGS that can be set using LOOP_SET_STATUS(64)
macro_rules! LOOP_SET_STATUS_SETTABLE_FLAGS {
    () => {
        (LO_FLAGS_AUTOCLEAR as i32) | (LO_FLAGS_PARTSCAN as i32)
    };
}

const LO_KEY_SIZE: i32 = 32i32;

const LO_NAME_SIZE: i32 = 64i32;

macro_rules! MAJOR {
    ($dev:expr) => {
        (($dev) >> 20i32) as u32
    };
}

const MINORBITS: i32 = 20i32;

macro_rules! MINOR {
    ($dev:expr) => {
        (($dev) & (1u32 << 20i32).wrapping_sub(1)) as u32
    };
}

macro_rules! NUMA_NO_NODE {
    () => {
        1i32.wrapping_neg()
    };
}

const O_DIRECT: i32 = 1i32 << 14i32;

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

const PF_LOCAL_THROTTLE: i32 = 0x00100000i32;

const PF_MEMALLOC_NOIO: i32 = 0x00080000i32;

/// We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
macro_rules! PREEMPT_NEED_RESCHED {
    () => {
        !((1i64.wrapping_neg() as u64) >> 1i32)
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

macro_rules! REQ_NOUNMAP {
    () => {
        (1u64 << (__REQ_NOUNMAP as i32)) as u32
    };
}

macro_rules! REQ_NOWAIT {
    () => {
        (1u64 << (__REQ_NOWAIT as i32)) as u32
    };
}

macro_rules! REQ_OP_MASK {
    () => {
        (1i32 << 8i32).wrapping_sub(1) as u32
    };
}

const SECTOR_SIZE: i32 = 1i32 << 9i32;

const SIZE_MAX: u64 = !(0i32 as u64);

const STATX_DIOALIGN: u32 = 0x00002000u32;

const STATX_INO: u32 = 0x00000100u32;

const STATX_SIZE: u32 = 0x00000200u32;

macro_rules! S_ISBLK {
    ($m:expr) => {
        (($m) as i32) & 0o0170000 == 0o060000
    };
}

macro_rules! S_ISREG {
    ($m:expr) => {
        (($m) as i32) & 0o0170000 == 0o100000
    };
}

const TIMER_DEFERRABLE: i32 = 0x00080000i32;

const UINT_MAX: u32 = !0u32;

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

macro_rules! __GFP_FS {
    () => {
        BIT!(___GFP_FS_BIT as i32) as u32
    };
}

/// DOC: Reclaim modifiers
///
/// Reclaim modifiers
/// Please note that all the following flags are only applicable to sleepable
/// allocations (e.g. %GFP_NOWAIT and %GFP_ATOMIC will ignore them).
///
/// %__GFP_IO can start physical IO.
///
/// %__GFP_FS can call down to the low-level FS. Clearing the flag avoids the
/// allocator recursing into the filesystem which might already be holding
/// locks.
///
/// %__GFP_DIRECT_RECLAIM indicates that the caller may enter direct reclaim.
/// This flag can be cleared to avoid unnecessary delays when a fallback
/// option is available.
///
/// %__GFP_KSWAPD_RECLAIM indicates that the caller wants to wake kswapd when
/// the low watermark is reached and have it reclaim pages until the high
/// watermark is reached. A caller may wish to clear this flag when fallback
/// options are available and the reclaim is likely to disrupt the system. The
/// canonical example is THP allocation where a fallback is cheap but
/// reclaim/compaction may cause indirect stalls.
///
/// %__GFP_RECLAIM is shorthand to allow/forbid both direct and kswapd reclaim.
///
/// The default allocator behavior depends on the request size. We have a concept
/// of so-called costly allocations (with order > %PAGE_ALLOC_COSTLY_ORDER).
/// !costly allocations are too essential to fail so they are implicitly
/// non-failing by default (with some exceptions like OOM victims might fail so
/// the caller still has to check for failures) while costly requests try to be
/// not disruptive and back off even without invoking the OOM killer.
/// The following three modifiers might be used to override some of these
/// implicit rules. Please note that all of them must be used along with
/// %__GFP_DIRECT_RECLAIM flag.
///
/// %__GFP_NORETRY: The VM implementation will try only very lightweight
/// memory direct reclaim to get some memory under memory pressure (thus
/// it can sleep). It will avoid disruptive actions like OOM killer. The
/// caller must handle the failure which is quite likely to happen under
/// heavy memory pressure. The flag is suitable when failure can easily be
/// handled at small cost, such as reduced throughput.
///
/// %__GFP_RETRY_MAYFAIL: The VM implementation will retry memory reclaim
/// procedures that have previously failed if there is some indication
/// that progress has been made elsewhere.  It can wait for other
/// tasks to attempt high-level approaches to freeing memory such as
/// compaction (which removes fragmentation) and page-out.
/// There is still a definite limit to the number of retries, but it is
/// a larger limit than with %__GFP_NORETRY.
/// Allocations with this flag may fail, but only when there is
/// genuinely little unused memory. While these allocations do not
/// directly trigger the OOM killer, their failure indicates that
/// the system is likely to need to use the OOM killer soon.  The
/// caller must handle failure, but can reasonably do so by failing
/// a higher-level request, or completing it only in a much less
/// efficient manner.
/// If the allocation does fail, and the caller is in a position to
/// free some non-essential memory, doing so could benefit the system
/// as a whole.
///
/// %__GFP_NOFAIL: The VM implementation _must_ retry infinitely: the caller
/// cannot handle allocation failures. The allocation could block
/// indefinitely but will never return with failure. Testing for
/// failure is pointless.
/// It _must_ be blockable and used together with __GFP_DIRECT_RECLAIM.
/// It should _never_ be used in non-sleepable contexts.
/// New users should be evaluated carefully (and the flag should be
/// used only when there is no reasonable failure policy) but it is
/// definitely preferable to use the flag rather than opencode endless
/// loop around allocator.
/// Allocating pages from the buddy with __GFP_NOFAIL and order > 1 is
/// not supported. Please consider using kvmalloc() instead.
macro_rules! __GFP_IO {
    () => {
        BIT!(___GFP_IO_BIT as i32) as u32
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
macro_rules! __native_word {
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
macro_rules! __native_word__21 {
    () => {
        ((const { core::mem::size_of::<i64>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<i64>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<i64>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<i64>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__4 {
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
macro_rules! __native_word__11 {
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

macro_rules! __timer_init {
    ($_timer:expr, $_fn:expr, $_flags:expr) => {
        unsafe {
            timer_init_key(
                $_timer,
                $_fn,
                ($_flags) as u32,
                core::ptr::null::<u8>(),
                core::ptr::null_mut::<lock_class_key>(),
            )
        };
    };
}

macro_rules! __types_ok__2 {
    ($ux:expr, $uy:expr) => {
        __sign_use!($ux) & __sign_use!($uy)
    };
}

macro_rules! __types_ok__9 {
    ($ux:expr, $uy:expr) => {
        __sign_use!($ux) & __sign_use__3!($uy)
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
macro_rules! __verify_pcpu_ptr__17 {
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
macro_rules! __verify_pcpu_ptr {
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
macro_rules! __verify_pcpu_ptr__15 {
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

macro_rules! blk_queue_rot {
    ($q:expr) => {
        (unsafe { (*$q).limits.features }) & ((1u32 << 2i32) as u32)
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

macro_rules! cond_resched__5 {
    () => {
        let mut __v: i32;
        __might_resched(
            c"/home/takashi/c-corpus/linux/drivers/block/loop.c".as_ptr() as *const u8,
            1985i32,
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
macro_rules! container_of__37 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__134!($type) as isize)) as *mut ())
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
macro_rules! container_of__69 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__130!($type) as isize)) as *mut ())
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
macro_rules! container_of__24 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__53!($type) as isize)) as *mut ())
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
macro_rules! container_of__92 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__79!($type) as isize)) as *mut ())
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
macro_rules! container_of__100 {
    ($ptr:expr) => {
        {
            let mut __v: *mut loop_worker;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__94!() as isize)) as *mut ())
                    as *mut loop_worker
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
macro_rules! container_of__101 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__138!($type) as isize)) as *mut ())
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
macro_rules! container_of__15 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__18!($type) as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

macro_rules! dev_to_bdev {
    ($device:expr) => {
        {
            let mut __v: *mut block_device;
            __v = unsafe {
                (((($device) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__33!(block_device) as isize)) as *mut ())
                    as *mut block_device
            };
            __v
        }
    };
}

macro_rules! disk_to_dev {
    ($disk:expr) => {
        unsafe { core::ptr::addr_of_mut!((*(*$disk).part0).bd_device) }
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

macro_rules! kcsan_rmb {
    () => {};
}

macro_rules! kcsan_wmb {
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
macro_rules! list_entry__21 {
    ($ptr:expr) => {
        container_of__100!($ptr)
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
macro_rules! list_first_entry__27 {
    ($ptr:expr) => {
        unsafe { list_entry__21!((*$ptr).next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__22 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__21!((*$pos).$member.next) }
    };
}

macro_rules! lock_acquire {
    () => {};
}

macro_rules! lock_acquire_shared {
    () => {
        lock_acquire!();
    };
}

macro_rules! lock_release {
    () => {};
}

macro_rules! lockdep_assert_held {
    ($l:expr) => {
        __assume_ctx_lock!($l);
    };
}

/// max_t - return maximum of two values, using the specified type
/// @type: data type to use
/// @x: first value
/// @y: second value
macro_rules! max_t__2 {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once__8!($type, $x, $y)
    };
}

macro_rules! might_sleep {
    () => {
        might_resched();
    };
}

macro_rules! offsetof__79 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, iocb) as u64
    };
}

macro_rules! offsetof__33 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, bd_device) as u64
    };
}

macro_rules! offsetof__94 {
    () => {
        core::mem::offset_of!(loop_worker, idle_list) as u64
    };
}

macro_rules! offsetof__53 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, timer) as u64
    };
}

macro_rules! offsetof__18 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, work) as u64
    };
}

macro_rules! offsetof__130 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, list_entry) as u64
    };
}

macro_rules! offsetof__134 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, rootcg_work) as u64
    };
}

macro_rules! offsetof__138 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, rb_node) as u64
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
macro_rules! printk__2 {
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

macro_rules! raw_local_save_flags {
    ($flags:expr) => {
        typecheck!(u64);
        $flags = arch_local_save_flags();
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

macro_rules! rcu_lock_acquire {
    () => {};
}

macro_rules! rcu_lock_release {
    () => {};
}

macro_rules! rwsem_acquire_read {
    () => {
        lock_acquire_shared!();
    };
}

macro_rules! rwsem_release {
    () => {
        lock_release!();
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

macro_rules! test_bit {
    ($nr:expr, $addr:expr) => {
        bitop__3!($nr, $addr)
    };
}

/// time_after - returns true if the time a is after time b.
/// @a: first comparable as unsigned long
/// @b: second comparable as unsigned long
///
/// Do this with "<0" and ">=0" to only test the sign of the result. A
/// good compiler would generate better code (and a really good compiler
/// wouldn't care). Gcc is currently neither.
///
/// Return: %true is time a is after time b, otherwise %false.
macro_rules! time_after {
    ($a:expr, $b:expr) => {
        {
            let mut __v: i32;
            let mut __dummy: u64 = 0u64;
            let mut __dummy2: u64 = 0u64;
            core::ptr::addr_of_mut!(__dummy) == core::ptr::addr_of_mut!(__dummy2);
            __v = 1i32;
            let __v2: bool = if __v != 0 {
                typecheck__2!(u64) != 0
            } else {
                false
            };
            __v2 && ($b.wrapping_sub($a) as i64) < 0
        }
    };
}

/// time_before - returns true if the time a is before time b.
/// @a: first comparable as unsigned long
/// @b: second comparable as unsigned long
///
/// Return: %true is time a is before time b, otherwise %false.
macro_rules! time_before {
    ($a:expr, $b:expr) => {
        time_after!($b, $a)
    };
}

/// time_is_after_jiffies - return true if a is after jiffies
/// @a: time (unsigned long) to compare to jiffies
///
/// Return: %true is time a is after jiffies, otherwise %false.
macro_rules! time_is_after_jiffies {
    ($a:expr) => {
        unsafe {
            time_before!(core::ptr::read_volatile(core::ptr::addr_of!(jiffies)), $a)
        }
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
macro_rules! timer_setup {
    ($timer:expr, $callback:expr, $flags:expr) => {
        __timer_init!($timer, $callback, $flags);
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

/// Check at compile time that something is of a particular type.
/// Always evaluates to 1 so you may use it easily in comparisons.
macro_rules! typecheck__2 {
    ($type:ty) => {
        {
            let mut __v: i32;
            let mut __dummy: $type = 0u64;
            let mut __dummy2: $type = 0u64;
            core::ptr::addr_of_mut!(__dummy) == core::ptr::addr_of_mut!(__dummy2);
            __v = 1i32;
            __v
        }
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

/// work_pending - Find out whether a work item is currently pending
/// @work: The work item in question
macro_rules! work_pending {
    ($work:expr) => {
        unsafe {
            test_bit!(
                WORK_STRUCT_PENDING_BIT as i32,
                core::ptr::addr_of_mut!((*$work).data) as *mut u64
            )
        }
    };
}

unsafe extern "C" {
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut __SCK__might_resched: static_call_key;
    static cpuinfo_op: seq_operations;
    static mut __preempt_count: u64;
    static mut __SCK__preempt_schedule: static_call_key;
    static mut __SCK__cond_resched: static_call_key;
    static mut jiffies: u64;
    static mut sighand_cachep: *mut kmem_cache;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static param_ops_int: kernel_param_ops;
    static mut kstat: kernel_stat;
    static blkcg_root_css: *mut cgroup_subsys_state;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __compiletime_assert_0();
    fn __compiletime_assert_1();
    fn __compiletime_assert_2();
    fn __compiletime_assert_5();
    fn __compiletime_assert_6();
    fn __bad_size_call_parameter();
    fn __compiletime_assert_29();
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memmove(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn strlen(arg0: *const u8) -> u64;
    fn kstrtoint(arg0: *const u8, arg1: u32, arg2: *mut i32) -> i32;
    fn simple_strtol(arg0: *const u8, arg1: *mut *mut u8, arg2: u32) -> i64;
    fn sprintf(arg0: *mut u8, arg1: *const u8, ...) -> i32;
    fn __cond_resched() -> i32;
    fn __SCT__might_resched() -> i32;
    fn _raw_spin_lock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irq(arg0: *mut raw_spinlock);
    fn __SCT__cond_resched() -> i32;
    fn mutex_init_generic(arg0: *mut mutex);
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_lock_killable(arg0: *mut mutex) -> i32;
    fn mutex_unlock(arg0: *mut mutex);
    fn __rcu_read_lock();
    fn __rcu_read_unlock();
    fn rcu_is_watching() -> bool;
    fn rb_insert_color(arg0: *mut rb_node, arg1: *mut rb_root);
    fn rb_erase(arg0: *mut rb_node, arg1: *mut rb_root);
    fn timer_init_key(
        arg0: *mut timer_list,
        arg1: Option<unsafe extern "C" fn(*mut timer_list)>,
        arg2: u32,
        arg3: *const u8,
        arg4: *mut lock_class_key,
    );
    fn timer_reduce(arg0: *mut timer_list, arg1: u64) -> i32;
    fn timer_shutdown_sync(arg0: *mut timer_list) -> i32;
    fn alloc_workqueue_noprof(
        arg0: *const u8,
        arg1: u32,
        arg2: i32,
        ...
    ) -> *mut workqueue_struct;
    fn destroy_workqueue(arg0: *mut workqueue_struct);
    fn queue_work_on(
        arg0: i32,
        arg1: *mut workqueue_struct,
        arg2: *mut work_struct,
    ) -> bool;
    fn __bad_copy_from();
    fn __bad_copy_to();
    fn __copy_overflow(arg0: i32, arg1: u64);
    fn iov_iter_bvec(
        arg0: *mut iov_iter,
        arg1: u32,
        arg2: *const bio_vec,
        arg3: u64,
        arg4: u64,
    );
    fn _copy_from_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn _copy_to_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn capable(arg0: i32) -> bool;
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_361();
    fn __compiletime_assert_368();
    fn __percpu_down_read(
        arg0: *mut percpu_rw_semaphore,
        arg1: bool,
        arg2: bool,
    ) -> bool;
    fn __percpu_up_read(arg0: *mut percpu_rw_semaphore);
    fn path_get(arg0: *const path);
    fn path_put(arg0: *const path);
    fn __compiletime_assert_386();
    fn __compiletime_assert_387();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_392();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __compiletime_assert_401();
    fn __compiletime_assert_402();
    fn vfs_statfs(arg0: *const path, arg1: *mut kstatfs) -> i32;
    fn vfs_fsync(arg0: *mut file, arg1: i32) -> i32;
    fn file_path(arg0: *mut file, arg1: *mut u8, arg2: i32) -> *mut u8;
    fn noop_llseek(arg0: *mut file, arg1: i64, arg2: i32) -> i64;
    fn nonseekable_open(arg0: *mut inode, arg1: *mut file) -> i32;
    fn vfs_getattr_nosec(
        arg0: *const path,
        arg1: *mut kstat,
        arg2: u32,
        arg3: u32,
    ) -> i32;
    fn vfs_getattr(arg0: *const path, arg1: *mut kstat, arg2: u32, arg3: u32) -> i32;
    fn idr_alloc(arg0: *mut idr, arg1: *mut (), arg2: i32, arg3: i32, arg4: u32) -> i32;
    fn idr_remove(arg0: *mut idr, arg1: u64) -> *mut ();
    fn idr_find(arg0: *const idr, arg1: u64) -> *mut ();
    fn idr_get_next(arg0: *mut idr, arg1: *mut i32) -> *mut ();
    fn idr_destroy(arg0: *mut idr);
    fn sysfs_create_group(arg0: *mut kobject, arg1: *const attribute_group) -> i32;
    fn sysfs_remove_group(arg0: *mut kobject, arg1: *const attribute_group);
    fn sysfs_emit(arg0: *mut u8, arg1: *const u8, ...) -> i32;
    fn kobject_uevent(arg0: *mut kobject, arg1: u32) -> i32;
    fn param_set_int(arg0: *const u8, arg1: *const kernel_param) -> i32;
    fn param_get_int(arg0: *mut u8, arg1: *const kernel_param) -> i32;
    fn __module_get(arg0: *mut module);
    fn module_put(arg0: *mut module);
    fn fput(arg0: *mut file);
    fn fget(arg0: u32) -> *mut file;
    fn kthread_associate_blkcg(arg0: *mut cgroup_subsys_state);
    fn __compiletime_assert_603();
    fn misc_register(arg0: *mut miscdevice) -> i32;
    fn misc_deregister(arg0: *mut miscdevice);
    fn bio_blkcg_css(arg0: *mut bio) -> *mut cgroup_subsys_state;
    fn zero_fill_bio(arg0: *mut bio);
    fn device_add_disk(
        arg0: *mut device,
        arg1: *mut gendisk,
        arg2: *mut *const attribute_group,
    ) -> i32;
    fn del_gendisk(arg0: *mut gendisk);
    fn invalidate_disk(arg0: *mut gendisk);
    fn set_disk_ro(arg0: *mut gendisk, arg1: bool);
    fn set_capacity_and_notify(arg0: *mut gendisk, arg1: u64) -> bool;
    fn disk_force_media_change(arg0: *mut gendisk);
    fn bdev_disk_changed(arg0: *mut gendisk, arg1: bool) -> i32;
    fn put_disk(arg0: *mut gendisk);
    fn __register_blkdev(
        arg0: u32,
        arg1: *const u8,
        arg2: Option<unsafe extern "C" fn(u32)>,
    ) -> i32;
    fn unregister_blkdev(arg0: u32, arg1: *const u8);
    fn errno_to_blk_status(arg0: i32) -> u8;
    fn queue_limits_commit_update(
        arg0: *mut request_queue,
        arg1: *mut queue_limits,
    ) -> i32;
    fn bd_prepare_to_claim(
        arg0: *mut block_device,
        arg1: *mut (),
        arg2: *const blk_holder_ops,
    ) -> i32;
    fn bd_abort_claiming(arg0: *mut block_device, arg1: *mut ());
    fn I_BDEV(arg0: *mut inode) -> *mut block_device;
    fn invalidate_bdev(arg0: *mut block_device);
    fn sync_blockdev(arg0: *mut block_device) -> i32;
    fn __blk_mq_alloc_disk(
        arg0: *mut blk_mq_tag_set,
        arg1: *mut queue_limits,
        arg2: *mut (),
        arg3: *mut lock_class_key,
    ) -> *mut gendisk;
    fn blk_mq_alloc_tag_set(arg0: *mut blk_mq_tag_set) -> i32;
    fn blk_mq_free_tag_set(arg0: *mut blk_mq_tag_set);
    fn blk_mq_start_request(arg0: *mut request);
    fn blk_mq_end_request(arg0: *mut request, arg1: u8);
    fn blk_mq_requeue_request(arg0: *mut request, arg1: bool);
    fn blk_mq_complete_request(arg0: *mut request);
    fn blk_mq_freeze_queue_nomemsave(arg0: *mut request_queue);
    fn blk_mq_unfreeze_queue_nomemrestore(arg0: *mut request_queue);
    fn __blk_should_fake_timeout(arg0: *mut request_queue) -> bool;
    fn blk_update_request(arg0: *mut request, arg1: u8, arg2: u32) -> bool;
    fn __compiletime_assert_662();
    fn __compiletime_assert_665();
    fn __compiletime_assert_666();
    fn __compiletime_assert_667();
    fn __compiletime_assert_668();
    fn __compiletime_assert_677();
    fn __compiletime_assert_678();
    fn __compiletime_assert_679();
    fn __compiletime_assert_680();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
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
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_e1c548fa55baa574(arg0: i64) -> bool;
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_f217c4720f04f6db(arg0: u64) -> bool;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_posix_types_h_79 {
    val: [i32; 2],
}

impl __SlateRecord_posix_types_h_79 {
    const ZERO: Self = Self {
        val: [0i32; 2],
    };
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

fn __kcsan_enable_current() {}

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

fn __kcsan_disable_current() {}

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

// Format: <modname>__<counter>_<line>_<fn>
// Format: __<prefix>__<iid><id>
#[repr(C)]
#[derive(Clone, Copy)]
struct obs_kernel_param {
    str: *const u8,
    setup_func: Option<unsafe extern "C" fn(*mut u8) -> i32>,
    early: i32,
}

// Only for really core code.  See moduleparam.h for the normal way.
//
// Force the alignment so the compiler doesn't space elements of the
// obs_kernel_param "array" too far apart in .init.setup.
// NOTE: __setup functions return values:
// @fn returns 1 (or non-zero) if the option argument is "handled"
// and returns 0 if the option argument is "not handled".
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

#[repr(C)]
#[derive(Clone, Copy)]
struct bug_entry {
    bug_addr_disp: i32,
    format_disp: i32,
    file_disp: i32,
    line: u16,
    flags: u16,
}

fn INIT_LIST_HEAD(list: *mut list_head) {
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_0() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).next, list);
    }
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_1() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).prev, list);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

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
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_2() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*prev).next, new);
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

fn list_add_tail(new: *mut list_head, head: *mut list_head) {
    __list_add(new, unsafe { (*head).prev }, head);
}

fn __list_del(prev: *mut list_head, next: *mut list_head) {
    unsafe {
        (*next).prev = prev;
    }
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_5() };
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

fn list_del(entry: *mut list_head) {
    __list_del_entry(entry);
    unsafe {
        (*entry).next = (((0x100i32 as *mut ()) as *const u8)
            .wrapping_offset(_AC__2!() as isize) as *mut ()) as *mut list_head;
        (*entry).prev = (((0x122i32 as *mut ()) as *const u8)
            .wrapping_offset(_AC__2!() as isize) as *mut ()) as *mut list_head;
    }
}

fn list_del_init(entry: *mut list_head) {
    __list_del_entry(entry);
    INIT_LIST_HEAD(entry);
}

fn list_is_head(list: *const list_head, head: *const list_head) -> i32 {
    (list == head) as i32
}

fn list_empty(head: *const list_head) -> i32 {
    let mut __v0: *mut list_head;
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_6() };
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
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct cacheline_padding {
    x: [u8; 0],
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

impl timespec64 {
    const ZERO: Self = Self {
        tv_sec: 0i64,
        tv_nsec: 0i64,
    };
}

#[inline(always)]
fn get_current() -> *mut task_struct {
    if IS_ENABLED!() != 0 {
        let mut __v0: *mut task_struct;
        if true {
            unsafe { __compiletime_assert_29() };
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
struct perf_event {}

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
                    "32: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 32b - ., 3; .popsection\n# {0}",
                    const 32i32,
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
                    "33: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 33b - ., 4; .popsection\n# {0}",
                    const 33i32,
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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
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

// 4th level page in 5-level paging case
// 3rd level page
// PMD_SHIFT determines the size of the area a middle-level
// page table can map
// entries per page directory level
// We borrow bit 3 to remember PG_anon_exclusive.
#[repr(C)]
#[derive(Clone, Copy)]
struct mutex_waiter {}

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
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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
struct futex_private_hash {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits130U0,
}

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
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

#[inline(always)]
fn IS_ERR_OR_NULL(ptr: *const ()) -> bool {
    unlikely!(ptr.is_null()) != 0 || IS_ERR_VALUE!(ptr as u64) != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct jump_entry {
    code: i32,
    target: i32,
    key: i64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct orc_entry {
    sp_offset: i16,
    bp_offset: i16,
    __slate_bits_0: __slate_bits::__SlateBits135U0,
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
fn arch_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    // Note for KASAN: we deliberately don't use READ_ONCE_NOCHECK() here,
    // it's non-inlined function that increases binary size and stack usage.
    unsafe { __READ_ONCE!((*v).counter) }
}

#[inline(always)]
fn arch_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    unsafe {
        __WRITE_ONCE__3!((*v).counter, i);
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
fn arch_atomic64_add(i: i64, v: *mut __SlateRecord_types_h_195) {
    unsafe {
        core::arch::asm!(
            "lock addq {1:r}, ({0:r})\n# {2}",
            in(reg) core::ptr::addr_of_mut!((*v).counter),
            in(reg) i,
            in(reg) core::ptr::addr_of!((*v).counter),
            options(nostack, att_syntax),
        );
    }
}

#[inline(always)]
fn arch_atomic64_sub_and_test(i: i64, v: *mut __SlateRecord_types_h_195) -> bool {
    let mut __v0: bool;
    let mut c: bool = false;
    {
        let __t0: u8;
        unsafe {
            core::arch::asm!(
                "lock subq {2:r}, ({0:r})\nsete {1}",
                in(reg) core::ptr::addr_of_mut!((*v).counter),
                lateout(reg_byte) __t0,
                in(reg) i,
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
struct hrtimer_clock_base {}

#[inline(always)]
fn raw_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    arch_atomic_read(v)
}

#[inline(always)]
fn raw_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    arch_atomic_set(v, i);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

#[inline(always)]
fn raw_atomic_dec_and_test(v: *mut __SlateRecord_types_h_188) -> bool {
    arch_atomic_dec_and_test(v)
}

#[inline(always)]
fn raw_atomic64_add(i: i64, v: *mut __SlateRecord_types_h_195) {
    arch_atomic64_add(i, v);
}

#[inline(always)]
fn raw_atomic64_sub_and_test(i: i64, v: *mut __SlateRecord_types_h_195) -> bool {
    arch_atomic64_sub_and_test(i, v)
}

#[inline(always)]
fn raw_atomic_long_add(i: i64, v: *mut __SlateRecord_types_h_195) {
    raw_atomic64_add(i, v);
}

#[inline(always)]
fn raw_atomic_long_sub_and_test(i: i64, v: *mut __SlateRecord_types_h_195) -> bool {
    raw_atomic64_sub_and_test(i, v)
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
fn atomic_dec_and_test(v: *mut __SlateRecord_types_h_188) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_dec_and_test(v)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_signal_types_h_13 {
    si_signo: i32,
    si_errno: i32,
    si_code: i32,
    _sifields: __sifields,
}

#[inline(always)]
fn atomic_long_add(i: i64, v: *mut __SlateRecord_types_h_195) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_add(i, v);
}

#[inline(always)]
fn atomic_long_sub_and_test(i: i64, v: *mut __SlateRecord_types_h_195) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_sub_and_test(i, v)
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
fn might_resched() {
    let mut __v0: Option<unsafe extern "C" fn() -> i32>;
    __v0 = unsafe {
        core::mem::transmute::<*const (), Option<unsafe extern "C" fn() -> i32>>(
            __SCT__might_resched as *const (),
        )
    };
    unsafe { __v0.unwrap()() };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__might_resched_42: *mut () = core::ptr::addr_of_mut!(__SCK__might_resched)
    as *mut ();

fn __might_resched(file: *const u8, line: i32, offsets: u32) {}

#[inline(always)]
fn arch_local_save_flags() -> u64 {
    native_save_fl()
}

#[inline(always)]
fn arch_irqs_disabled_flags(flags: u64) -> i32 {
    (flags & X86_EFLAGS_IF!() == 0) as i32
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
    __slate_bits_0: __slate_bits::__SlateBits136U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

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
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct llist_head {
    first: *mut llist_node,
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
struct llist_node {
    next: *mut llist_node,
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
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
struct audit_context {}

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
struct futex_mm_data {
    phash: futex_mm_phash,
    unlock: futex_unlock_cs_ranges,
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
struct sysv_sem {
    undo_list: *mut sem_undo_list,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event_context {}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_ctx_data {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sysv_shm {
    shm_clist: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcu_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct plist_node {
    prio: i32,
    prio_list: list_head,
    node_list: list_head,
}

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
struct task_cputime {
    stime: u64,
    utime: u64,
    sum_exec_runtime: u64,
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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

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
struct files_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_restriction {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex_waiter {}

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
struct syscall_user_dispatch {
    selector: *mut u8,
    offset: u64,
    len: u64,
    on_dispatch: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_struct {}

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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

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
struct uprobe {}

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

impl __SlateRecord_uidgid_types_h_7 {
    const ZERO: Self = Self {
        val: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uidgid_types_h_11 {
    val: u32,
}

impl __SlateRecord_uidgid_types_h_11 {
    const ZERO: Self = Self {
        val: 0u32,
    };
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
struct uprobe_xol_ops {}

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

// Convenience macros for the sake of set_current_state:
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
struct xol_area {}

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
struct ldt_struct {}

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
    __slate_bits_0: __slate_bits::__SlateBits292U0,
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
struct mem_cgroup {}

// Number of contexts where an event can trigger:
//      task, softirq, hardirq, nmi.
#[repr(C)]
#[derive(Clone, Copy)]
struct wake_q_node {
    next: *mut wake_q_node,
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
struct kmap_ctrl {}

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
struct task_ipi_mask {
    __slate_anon_0: __SlateRecord_sched_h_826,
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
    __slate_bits_0: __slate_bits::__SlateBits76U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits76U1,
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
    __slate_bits_2: __slate_bits::__SlateBits76U2,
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
// I am a kernel thread
// Userland is not allowed to meddle with cpus_mask
// Allocations constrained to zones which allow long term pinning.
// See memalloc_pin_save()
// plug has ts that needs updating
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

impl kstat {
    const ZERO: Self = Self {
        result_mask: 0u32,
        mode: 0u16,
        nlink: 0u32,
        blksize: 0u32,
        attributes: 0u64,
        attributes_mask: 0u64,
        ino: 0u64,
        dev: 0u32,
        rdev: 0u32,
        uid: __SlateRecord_uidgid_types_h_7::ZERO,
        gid: __SlateRecord_uidgid_types_h_11::ZERO,
        size: 0i64,
        atime: timespec64::ZERO,
        mtime: timespec64::ZERO,
        ctime: timespec64::ZERO,
        btime: timespec64::ZERO,
        blocks: 0u64,
        mnt_id: 0u64,
        change_cookie: 0u64,
        subvol: 0u64,
        dio_mem_align: 0u32,
        dio_offset_align: 0u32,
        dio_read_offset_align: 0u32,
        atomic_write_unit_min: 0u32,
        atomic_write_unit_max: 0u32,
        atomic_write_unit_max_opt: 0u32,
        atomic_write_segments_max: 0u32,
    };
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
struct hlist_nulls_node {
    next: *mut hlist_nulls_node,
    pprev: *mut *mut hlist_nulls_node,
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
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

fn mutex_destroy(lock: *mut mutex) {}

// mutex_init - initialize the mutex
// @mutex: the mutex to be initialized
//
// Initialize the mutex to unlocked state.
//
// It is not allowed to initialize an already locked mutex.
fn __mutex_init(lock: *mut mutex, name: *const u8, key: *mut lock_class_key) {
    unsafe { mutex_init_generic(lock) };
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

// Defined as a macro as it is a very low level header included from
// areas that don't even know about current.  This gives the rcu_read_lock()
// nesting depth, but makes sense only if CONFIG_PREEMPT_RCU -- in other
// types of kernel builds, the rcu_read_lock() nesting depth is unknowable.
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

fn rcu_read_unlock() {
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
    rcu_lock_release!(); // Keep acq info for rls diags.
    __release_shared!();
    unsafe { __rcu_read_unlock() };
}

fn rb_link_node(node: *mut rb_node, parent: *mut rb_node, rb_link: *mut *mut rb_node) {
    unsafe {
        (*node).__rb_parent_color = parent as u64;
        (*node).rb_right = core::ptr::null_mut::<rb_node>();
        (*node).rb_left = core::ptr::null_mut::<rb_node>();
        *rb_link = node;
    }
}

// Same as rb_first(), but O(1)
#[repr(C)]
#[derive(Clone, Copy)]
struct folio_queue {}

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
union __SlateRecord_uio_h_58 {
    __ubuf_iovec: iovec,
    __slate_anon_1: __SlateRecord_uio_h_65,
}

impl __SlateRecord_uio_h_58 {
    const ZERO: Self = Self {
        __ubuf_iovec: iovec::ZERO,
    };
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
union __SlateRecord_uio_h_78 {
    nr_segs: u64,
    folioq_slot: u8,
    xarray_start: i64,
}

impl __SlateRecord_uio_h_78 {
    const ZERO: Self = Self {
        nr_segs: 0u64,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sock {}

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
struct rcu_work {
    work: work_struct,
    rcu: callback_head,
    wq: *mut workqueue_struct,
}

fn __init_work(work: *mut work_struct, onstack: i32) {}

fn queue_work(wq: *mut workqueue_struct, work: *mut work_struct) -> bool {
    unsafe { queue_work_on(WORK_CPU_UNBOUND as i32, wq, work) }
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
struct kmem_cache {}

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
struct mnt_idmap {}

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
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct net {}

#[repr(C)]
#[derive(Clone, Copy)]
struct arch_uprobe_task {
    saved_scratch_register: u64,
    saved_trap_nr: u32,
    saved_tf: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
struct uprobes_state {
    xol_area: *mut xol_area,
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
struct percpu_counter {
    lock: raw_spinlock,
    count: i64,
    list: list_head,
    counters: *mut i32,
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
struct tty_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_userfaultfd_ctx {}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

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
    __slate_bits_0: __slate_bits::__SlateBits427U0,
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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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
struct ctl_dir {
    header: ctl_table_header,
    root: rb_root,
}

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
    if unlikely!(sz >= 0 && (sz as u64) < bytes) != 0 {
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
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "203: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 203b - ., 3; .popsection\n# {0}",
                const 203i32,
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
                "204: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 204b - ., 4; .popsection\n# {0}",
                const 204i32,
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

impl iovec {
    const ZERO: Self = Self {
        iov_base: core::ptr::null_mut(),
        iov_len: 0u64,
    };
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

impl iov_iter {
    const ZERO: Self = Self {
        iter_type: 0u8,
        nofault: false,
        data_source: false,
        iov_offset: 0u64,
        __slate_anon_4: __SlateRecord_uio_h_58::ZERO,
        __slate_anon_5: __SlateRecord_uio_h_78::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct export_operations {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fsnotify_sb_info {}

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
struct mount {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mtd_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct super_dev {}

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
struct xattr_handler {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fserror_event {}

fn memalloc_flags_save(flags: u32) -> u32 {
    let oldflags: u32 = !unsafe { (*get_current()).flags } & flags;
    let __v0: *mut task_struct = get_current();
    unsafe {
        (*__v0).flags |= flags;
    }
    oldflags
}

fn memalloc_flags_restore(flags: u32) {
    let __v0: *mut task_struct = get_current();
    unsafe {
        (*__v0).flags &= !flags;
    }
}

fn memalloc_noio_save() -> u32 {
    memalloc_flags_save(PF_MEMALLOC_NOIO as u32)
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

fn memalloc_noio_restore(flags: u32) {
    memalloc_flags_restore(flags);
}

fn set_active_memcg(memcg: *mut mem_cgroup) -> *mut mem_cgroup {
    core::ptr::null_mut::<mem_cgroup>()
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
union __SlateRecord_iocontext_h_83 {
    q_node: list_head,
    __rcu_icq_cache: *mut kmem_cache,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_iocontext_h_87 {
    ioc_node: hlist_node,
    __rcu_head: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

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

#[inline(always)]
fn copy_from_user(to: *mut (), from: *const (), n: u64) -> u64 {
    if !check_copy_size(to as *const (), n, false) {
        return n;
    }
    unsafe { _copy_from_user(to, from, n) }
}

#[inline(always)]
fn copy_to_user(to: *mut (), from: *const (), n: u64) -> u64 {
    if !check_copy_size(from, n, true) {
        return n;
    }
    unsafe { _copy_to_user(to, from, n) }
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
struct fiemap_extent_info {}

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
struct poll_table_struct {}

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
struct fsnotify_mark_connector {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_parameter_spec {}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_kattr {}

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
struct posix_acl {}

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
struct io_uring_cmd {}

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
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct core_state {
    nr_threads: __SlateRecord_types_h_188,
    dumper: core_thread,
    startup: completion,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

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
    __slate_bits_0: __slate_bits::__SlateBits295U0,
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
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
}

fn rcu_sync_is_idle(rsp: *mut rcu_sync) -> bool {
    RCU_LOCKDEP_WARN!(!(rcu_read_lock_any_held() != 0));
    let mut __v2: i32;
    if !(__native_word__11!()
        || ((const { core::mem::size_of::<i32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_368() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v2 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of_mut!((*rsp).gp_state) as *const i32)
    };
    return __v2 == 0; // GP_IDLE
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

fn percpu_down_read_internal(sem: *mut percpu_rw_semaphore, freezable: bool) {
    might_sleep!();
    rwsem_acquire_read!();
    preempt_count_inc!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    // We are in an RCU-sched read-side critical section, so the writer
    // cannot both change sem->state from readers_fast and start checking
    // counters while we are here. So if we see !sem->state, we know that
    // the writer won't be checking until we're past the preempt_enable()
    // and that once the synchronize_rcu() is done, the writer will see
    // anything we did within this RCU-sched read-size critical section.
    if likely!(rcu_sync_is_idle(unsafe { core::ptr::addr_of_mut!((*sem).rss) })) != 0 {
        __verify_pcpu_ptr__15!();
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
                            in(reg) ((*sem).read_count as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:({0:r})",
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                            in(reg) ((*sem).read_count as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:({0:r})",
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                            in(reg) ((*sem).read_count as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:({0:r})",
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                            in(reg) ((*sem).read_count as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:({0:r})",
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
        unsafe { __percpu_down_read(sem, false, freezable) };
    } // Unconditional memory barrier
    // The preempt_enable() prevents the compiler from
    // bleeding the critical section out.
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if unlikely!(preempt_count_dec_and_test!()) != 0 {
        unsafe {
            core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_369: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

fn percpu_down_read_freezable(sem: *mut percpu_rw_semaphore, freeze: bool) {
    percpu_down_read_internal(sem, freeze);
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

fn percpu_up_read(sem: *mut percpu_rw_semaphore) {
    rwsem_release!();
    preempt_count_inc!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    // Same as in percpu_down_read().
    if likely!(rcu_sync_is_idle(unsafe { core::ptr::addr_of_mut!((*sem).rss) })) != 0 {
        __verify_pcpu_ptr__15!();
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
                            in(reg) ((*sem).read_count as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:({0:r})",
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                            in(reg) ((*sem).read_count as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:({0:r})",
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                            in(reg) ((*sem).read_count as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:({0:r})",
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                            in(reg) ((*sem).read_count as u64) as *mut u32,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:({0:r})",
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
                                in(reg) ((*sem).read_count as u64) as *mut u32,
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
        unsafe { __percpu_up_read(sem) };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if unlikely!(preempt_count_dec_and_test!()) != 0 {
        unsafe {
            core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_371: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

fn percpu_rwsem_release(sem: *mut percpu_rw_semaphore, ip: u64) {
    lock_release!();
}

fn percpu_rwsem_acquire(sem: *mut percpu_rw_semaphore, read: bool, ip: u64) {
    lock_acquire!();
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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
struct module_param_attrs {}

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
struct quota_info {
    flags: u32,
    dqio_sem: rw_semaphore,
    files: [*mut inode; 3],
    info: [mem_dqinfo; 3],
    ops: [*const quota_format_ops; 3],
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
struct sb_writers {
    frozen: u16,
    freeze_kcount: i32,
    freeze_ucount: i32,
    freeze_owner: *const (),
    rw_sem: [percpu_rw_semaphore; 3],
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

#[repr(C)]
#[derive(Clone, Copy)]
struct ipc_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mnt_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct proc_ns_operations {}

#[repr(C)]
#[derive(Clone, Copy)]
struct time_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct uts_namespace {}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct __SlateRecord_ns_common_types_h_112 {
    __ns_ref: refcount_struct,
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

fn __sb_end_write(sb: *mut super_block, level: i32) {
    percpu_up_read(
        unsafe {
            (*sb).s_writers.rw_sem
                .as_mut_ptr()
                .wrapping_offset(level as isize)
                .wrapping_offset(-(1 as isize))
        },
    );
}

fn __sb_start_write(sb: *mut super_block, level: i32) {
    percpu_down_read_freezable(
        unsafe {
            (*sb).s_writers.rw_sem
                .as_mut_ptr()
                .wrapping_offset(level as isize)
                .wrapping_offset(-(1 as isize))
        },
        true,
    );
}

fn sb_end_write(sb: *mut super_block) {
    __sb_end_write(sb, SB_FREEZE_WRITE as i32);
}

fn sb_start_write(sb: *mut super_block) {
    __sb_start_write(sb, SB_FREEZE_WRITE as i32);
}

#[inline(always)]
fn new_encode_dev(dev: u32) -> u32 {
    let major: u32 = MAJOR!(dev);
    let minor: u32 = MINOR!(dev);
    minor & 0xff | major << 8i32 | (minor & (!0xffi32 as u32)) << 12i32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_taskset {}

#[inline(always)]
fn huge_encode_dev(dev: u32) -> u64 {
    new_encode_dev(dev) as u64
}

#[repr(C)]
#[derive(Clone, Copy)]
struct path {
    mnt: *mut vfsmount,
    dentry: *mut dentry,
}

impl path {
    const ZERO: Self = Self {
        mnt: core::ptr::null_mut(),
        dentry: core::ptr::null_mut(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct delayed_call {
    r#fn: Option<unsafe extern "C" fn(*mut ())>,
    arg: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_cq {
    q: *mut request_queue,
    ioc: *mut io_context,
    __slate_anon_2: __SlateRecord_iocontext_h_83,
    __slate_anon_3: __SlateRecord_iocontext_h_87,
    flags: u32,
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
struct vfsmount {
    mnt_root: *mut dentry,
    mnt_sb: *mut super_block,
    mnt_flags: i32,
    mnt_idmap: *mut mnt_idmap,
}

fn mnt_idmap(mnt: &vfsmount) -> *mut mnt_idmap {
    // Pairs with smp_store_release() in do_idmap_mount().
    let mut __v0: *mut mnt_idmap;
    if !(__native_word__4!()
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
    __slate_bits_0: __slate_bits::__SlateBits604U0,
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
struct wake_irq {}

fn __ref_is_percpu(r#ref: *mut percpu_ref, percpu_countp: *mut *mut u64) -> bool {
    let mut percpu_ptr: u64 = 0;
    // The value of @ref->percpu_count_ptr is tested for
    // !__PERCPU_REF_ATOMIC, which may be set asynchronously, and then
    // used as a pointer.  If the compiler generates a separate fetch
    // when using it as a pointer, __PERCPU_REF_ATOMIC may be set in
    // between contaminating the pointer value, meaning that
    // READ_ONCE() is required when fetching it.
    //
    // The dependency ordering from the READ_ONCE() pairs
    // with smp_store_release() in __percpu_ref_switch_to_percpu().
    let mut __v0: u64;
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_387() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*r#ref).percpu_count_ptr) as *const u64,
        )
    };
    percpu_ptr = __v0;
    // Theoretically, the following could test just ATOMIC; however,
    // then we'd have to mask off DEAD separately as DEAD may be
    // visible without ATOMIC if we race with percpu_ref_kill().  DEAD
    // implies ATOMIC anyway.  Test them together.
    if unlikely__2!(percpu_ptr & ((__PERCPU_REF_ATOMIC_DEAD as i32) as u64)) != 0 {
        return false;
    }
    unsafe {
        *percpu_countp = percpu_ptr as *mut u64;
    }
    true
}

fn percpu_ref_get_many(r#ref: *mut percpu_ref, nr: u64) {
    let mut percpu_count: *mut u64 = core::ptr::null_mut();
    rcu_read_lock();
    if __ref_is_percpu(r#ref, core::ptr::addr_of_mut!(percpu_count)) {
        __verify_pcpu_ptr__17!();
        match (const { core::mem::size_of::<u64>() }) as u64 {
            1 => {
                let pao_ID__: i32 = if (unsafe {
                    __slate_intrinsic_f217c4720f04f6db(nr)
                }) && (nr == 1 || nr == (-1i32 as u64)) {
                    nr as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = nr;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:({0:r})",
                            in(reg) (percpu_count as u64) as *mut u64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = (nr & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = nr;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                in(reg) (pto_val__ as u8) as u32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            2 => {
                let pao_ID__: i32 = if (unsafe {
                    __slate_intrinsic_f217c4720f04f6db(nr)
                }) && (nr == 1 || nr == (-1i32 as u64)) {
                    nr as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = nr;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:({0:r})",
                            in(reg) (percpu_count as u64) as *mut u64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = (nr & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = nr;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            4 => {
                let pao_ID__: i32 = if (unsafe {
                    __slate_intrinsic_f217c4720f04f6db(nr)
                }) && (nr == 1 || nr == (-1i32 as u64)) {
                    nr as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = nr;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:({0:r})",
                            in(reg) (percpu_count as u64) as *mut u64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = (nr & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = nr;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            8 => {
                let pao_ID__: i32 = if (unsafe {
                    __slate_intrinsic_f217c4720f04f6db(nr)
                }) && (nr == 1 || nr == (-1i32 as u64)) {
                    nr as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = nr;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:({0:r})",
                            in(reg) (percpu_count as u64) as *mut u64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = nr as u64;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = nr;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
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
        atomic_long_add(
            nr as i64,
            unsafe { core::ptr::addr_of_mut!((*(*r#ref).data).count) },
        );
    }
    rcu_read_unlock();
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_qos {}

fn percpu_ref_get(r#ref: *mut percpu_ref) {
    percpu_ref_get_many(r#ref, 1u64);
}

fn percpu_ref_put_many(r#ref: *mut percpu_ref, nr: u64) {
    let mut percpu_count: *mut u64 = core::ptr::null_mut();
    rcu_read_lock();
    if __ref_is_percpu(r#ref, core::ptr::addr_of_mut!(percpu_count)) {
        __verify_pcpu_ptr__17!();
        match (const { core::mem::size_of::<u64>() }) as u64 {
            1 => {
                let pao_ID__: i32 = if (unsafe {
                    __slate_intrinsic_f217c4720f04f6db((nr as u64).wrapping_neg())
                })
                    && ((nr as u64).wrapping_neg() == 1
                        || (nr as u64).wrapping_neg() == (-1i32 as u64)) {
                    (nr as u64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = (nr as u64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:({0:r})",
                            in(reg) (percpu_count as u64) as *mut u64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = (((nr as u64).wrapping_neg() as u64) & 0xff)
                            as u8;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = (nr as u64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                in(reg) (pto_val__ as u8) as u32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            2 => {
                let pao_ID__: i32 = if (unsafe {
                    __slate_intrinsic_f217c4720f04f6db((nr as u64).wrapping_neg())
                })
                    && ((nr as u64).wrapping_neg() == 1
                        || (nr as u64).wrapping_neg() == (-1i32 as u64)) {
                    (nr as u64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = (nr as u64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:({0:r})",
                            in(reg) (percpu_count as u64) as *mut u64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = (((nr as u64).wrapping_neg() as u64)
                            & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = (nr as u64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            4 => {
                let pao_ID__: i32 = if (unsafe {
                    __slate_intrinsic_f217c4720f04f6db((nr as u64).wrapping_neg())
                })
                    && ((nr as u64).wrapping_neg() == 1
                        || (nr as u64).wrapping_neg() == (-1i32 as u64)) {
                    (nr as u64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = (nr as u64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:({0:r})",
                            in(reg) (percpu_count as u64) as *mut u64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = (((nr as u64).wrapping_neg() as u64)
                            & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = (nr as u64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            8 => {
                let pao_ID__: i32 = if (unsafe {
                    __slate_intrinsic_f217c4720f04f6db((nr as u64).wrapping_neg())
                })
                    && ((nr as u64).wrapping_neg() == 1
                        || (nr as u64).wrapping_neg() == (-1i32 as u64)) {
                    (nr as u64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = (nr as u64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:({0:r})",
                            in(reg) (percpu_count as u64) as *mut u64,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = (nr as u64).wrapping_neg() as u64;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = (nr as u64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:({0:r})",
                                in(reg) (percpu_count as u64) as *mut u64,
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
        if unlikely!(
            atomic_long_sub_and_test(
                nr as i64,
                unsafe { core::ptr::addr_of_mut!((*(*r#ref).data).count) },
            )
        ) != 0 {
            unsafe { (*(*r#ref).data).release.unwrap()(r#ref) };
        }
    }
    rcu_read_unlock();
}

fn percpu_ref_put(r#ref: *mut percpu_ref) {
    percpu_ref_put_many(r#ref, 1u64);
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
// kmalloc_objs - Allocate an array of the given type
// @VAR_OR_TYPE: Variable or type to allocate an array of.
// @COUNT: How many elements in the array.
// @...: optional GFP flags for the allocation (GFP_KERNEL when not specified).
//
// Returns: newly allocated pointer to array of @VAR_OR_TYPE on success,
// or NULL on failure.
// All kzalloc aliases for kmalloc_(obj|objs|flex).
fn _kzalloc_noprof(size: u64, flags: u32, token: __SlateRecord_slab_h_532) -> *mut () {
    _kmalloc_noprof(size, flags | __GFP_ZERO!(), token)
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
struct __SlateRecord_file_ref_h_46 {
    refcnt: __SlateRecord_types_h_195,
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

// File supports atomic writes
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

#[repr(C)]
#[derive(Clone, Copy)]
struct disk_stats {}

// Get bit address from inode->i_state to use with wait_var_event()
// infrastructre.
fn i_size_read(inode: *const inode) -> i64 {
    // Pairs with smp_store_release() in i_size_write()
    let mut __v0: i64;
    let mut __v1: i64;
    if !(__native_word__21!()
        || ((const { core::mem::size_of::<i64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_401() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of!((*inode).i_size) as *const i64)
    };
    let ___p1: i64 = __v1;
    if !__native_word__21!() {
        unsafe { __compiletime_assert_402() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    __v0
}

fn imajor(inode: *const inode) -> u32 {
    unsafe { MAJOR!((*inode).i_rdev) }
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_blk_types_h_239 {
    bi_cookie: u32,
    __bi_nr_segments: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkcg_gq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_cluster_info {}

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
struct swap_ops {}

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

fn file_inode(f: *const file) -> *mut inode {
    unsafe { (*f).f_inode }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pipe_fs_i_h_58 {
    head: u32,
    tail: u32,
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

fn kiocb_start_write(iocb: *mut kiocb) {
    let inode: *mut inode = file_inode(unsafe { (*iocb).ki_filp as *const file });
    sb_start_write(unsafe { (*inode).i_sb });
    // Fool lockdep by telling it the lock got released so that it
    // doesn't complain about the held lock when we return to userspace.
    let __v0: *mut percpu_rw_semaphore = unsafe {
        (*(*inode).i_sb).s_writers.rw_sem
            .as_mut_ptr()
            .wrapping_offset((SB_FREEZE_WRITE as i32).wrapping_sub(1) as isize)
    };
    let mut __v1: u64;
    let mut __here: u64 = 0;
    unsafe {
        core::arch::asm!(
            "lea 0(%rip), {0:r}",
            lateout(reg) __here,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v1 = __here;
    percpu_rwsem_release(__v0, __v1);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct bio_alloc_cache {}

fn kiocb_end_write(iocb: *mut kiocb) {
    let inode: *mut inode = file_inode(unsafe { (*iocb).ki_filp as *const file });
    // Tell lockdep we inherited freeze protection from submission thread.
    let __v0: *mut percpu_rw_semaphore = unsafe {
        (*(*inode).i_sb).s_writers.rw_sem
            .as_mut_ptr()
            .wrapping_offset((SB_FREEZE_WRITE as i32).wrapping_sub(1) as isize)
    };
    let mut __v1: u64;
    let mut __here: u64 = 0;
    unsafe {
        core::arch::asm!(
            "lea 0(%rip), {0:r}",
            lateout(reg) __here,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v1 = __here;
    percpu_rwsem_acquire(__v0, true, __v1);
    sb_end_write(unsafe { (*inode).i_sb });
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
struct elevator_queue {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_trace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_flush_queue {}

#[repr(C)]
#[derive(Clone, Copy)]
struct pr_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq_qos {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hd_geometry {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_report_zones_args {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_queue_stats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct disk_events {}

#[repr(C)]
#[derive(Clone, Copy)]
struct badblocks {}

fn compat_ptr(uptr: u32) -> *mut () {
    (uptr as u64) as *mut ()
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
struct timer_rand_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_device_info {}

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
struct idr {
    idr_rt: xarray,
    idr_base: u32,
    idr_next: u32,
}

// The IDR API does not expose the tagging functionality of the radix tree
// to users.  Use tag 0 to track whether a node has free space below it.
// Set the IDR flag and the IDR_FREE tag
// IDR_INIT() - Initialise an IDR.
// @name: Name of IDR.
//
// A freshly-initialised IDR contains no IDs.
// DEFINE_IDR() - Define a statically-allocated IDR.
// @name: Name of IDR.
//
// An IDR defined using this macro is ready for use with no additional
// initialisation required.  It contains no IDs.
// idr_for_each_entry() - Iterate over an IDR's elements of a given type.
// @idr: IDR handle.
// @entry: The type * to use as cursor
// @id: Entry ID.
//
// @entry and @id do not need to be initialized before the loop, and
// after normal termination @entry is left with the value NULL.  This
// is convenient for a "not found" value.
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
struct blk_mq_ctx {}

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
    __slate_bits_0: __slate_bits::__SlateBits680U0,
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
union __SlateRecord_blk_mq_h_125 {
    queuelist: list_head,
    rq_next: *mut request,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_blk_mq_h_182 {
    hash: hlist_node,
    ipi_list: llist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_blk_mq_h_193 {
    rb_node: rb_node,
    special_vec: bio_vec,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_blk_mq_h_202 {
    icq: *mut io_cq,
    r#priv: [*mut (); 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_blk_mq_h_207 {
    seq: u32,
    saved_end_io: Option<unsafe extern "C" fn(*mut request, u8, *const io_comp_batch) -> u32>,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct __SlateRecord_blk_mq_h_323 {
    lock: spinlock,
    dispatch: list_head,
    state: u64,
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
    __slate_bits_0: __slate_bits::__SlateBits618U0,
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
struct __SlateRecord_loop_c_717 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_717_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_717_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_717_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_717_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_717_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_718 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_718_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_718_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_718_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_718_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_718_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_719 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_719_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_719_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_719_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_719_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_719_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_720 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_720_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_720_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_720_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_720_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_720_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_721 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_721_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_721_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_721_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_721_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_721_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_722 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_722_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_722_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_722_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_722_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_722_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kset {
    list: list_head,
    list_lock: spinlock,
    kobj: kobject,
    uevent_ops: *const kset_uevent_ops,
}

// One for each parameter, describing how to use it.  Some files do
// multiple of these per line, so can't just use MODULE_INFO.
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
struct __SlateRecord_loop_c_1838 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1838_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1838_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1838_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1838_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1838_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1845 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1845_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1845_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1845_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1845_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1845_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1868 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1868_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1868_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1868_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1868_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_loop_c_1868_6 {}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOWARN_BIT: u32 = 13;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const ___GFP_LAST_BIT: u32 = 24;

const WORK_STRUCT_PENDING_BIT: u32 = 0;

const WORK_OFFQ_POOL_SHIFT: u32 = 21;

const WORK_OFFQ_POOL_BITS: u32 = 31;

const WORK_CPU_UNBOUND: u32 = 64;

const WQ_UNBOUND: u32 = 2;

const WQ_FREEZABLE: u32 = 4;

const HRTIMER_MODE_ABS: u32 = 0;

const SB_FREEZE_WRITE: u32 = 1;

const __PERCPU_REF_ATOMIC_DEAD: u32 = 3;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const KOBJ_CHANGE: u32 = 2;

const CSS_NO_REF: u32 = 1;

const REQ_OP_READ: u32 = 0;

const REQ_OP_WRITE: u32 = 1;

const REQ_OP_FLUSH: u32 = 2;

const REQ_OP_DISCARD: u32 = 3;

const REQ_OP_SECURE_ERASE: u32 = 5;

const REQ_OP_WRITE_ZEROES: u32 = 9;

const __REQ_NOWAIT: u32 = 21;

const __REQ_NOUNMAP: u32 = 28;

const DISK_EVENT_MEDIA_CHANGE: u32 = 1;

const DISK_EVENT_FLAG_UEVENT: u32 = 2;

const QUEUE_FLAG_FAIL_IO: u32 = 3;

const BLK_MQ_F_STACKING: u32 = 4;

const BLK_MQ_F_NO_SCHED_BY_DEFAULT: u32 = 64;

const LO_FLAGS_READ_ONLY: u32 = 1;

const LO_FLAGS_AUTOCLEAR: u32 = 4;

const LO_FLAGS_PARTSCAN: u32 = 8;

const LO_FLAGS_DIRECT_IO: u32 = 16;

const Lo_unbound: u32 = 0;

const Lo_bound: u32 = 1;

const Lo_rundown: u32 = 2;

const Lo_deleting: u32 = 3;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits571U0 {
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
    pub struct __SlateBits604U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits292U0 {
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
    pub struct __SlateBits76U0 {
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
    pub struct __SlateBits76U1 {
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
    pub struct __SlateBits680U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits747U0 {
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
    pub struct __SlateBits295U0 {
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
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits778U0 {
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
    pub struct __SlateBits775U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits778U1 {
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
    pub struct __SlateBits778U2 {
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
    pub struct __SlateBits778U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u64, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits76U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits130U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits136U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits618U0 {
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
    pub struct __SlateBits135U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits427U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits130U0 {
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

impl __slate_bits::__SlateBits135U0 {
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

// module_param - typesafe helper for a module/cmdline parameter
// @name: the variable to alter, and exposed parameter name.
// @type: the type of the parameter
// @perm: visibility in sysfs.
//
// @name becomes the module parameter, or (prefixed by KBUILD_MODNAME and a
// ".") the kernel commandline parameter.  Note that - is changed to _, so
// the user can use "foo-bar=1" even for variable "foo_bar".
//
// @perm is 0 if the variable is not to appear in sysfs, or 0444
// for world-readable, 0644 for root-writable, etc.  Note that if it
// is writable, you may need to use kernel_param_lock() around
// accesses (esp. charp, which can be kfreed when it changes).
//
// The @type is simply pasted to refer to a param_ops_##type and a
// param_check_##type: for convenience many standard types are provided but
// you can create your own by defining those variables.
//
// Standard types are:
// 	byte, hexint, short, ushort, int, uint, long, ulong
// 	charp: a character pointer
// 	bool: a bool, values 0/1, y/n, Y/N.
// 	invbool: the above, only sense-reversed (N = true).
// module_param_named - typesafe helper for a renamed module/cmdline parameter
// @name: a valid C identifier which is the parameter name.
// @value: the actual lvalue to alter.
// @type: the type of the parameter
// @perm: visibility in sysfs.
//
// Usually it's a good idea to have variable names and user-exposed names the
// same, but that's harder if the variable must be non-static or is inside a
// structure.  This allows exposure under a different name.
// module_param_cb - general callback for a module/cmdline parameter
// @name: a valid C identifier which is the parameter name.
// @ops: the set & get operations for this parameter.
// @arg: args for @ops
// @perm: visibility in sysfs.
//
// The ops can have NULL set or get functions.
// device_param_cb - general callback for a module/cmdline parameter
//                   to be evaluated before device initcall level
// @name: a valid C identifier which is the parameter name.
// @ops: the set & get operations for this parameter.
// @arg: args for @ops
// @perm: visibility in sysfs.
//
// The ops can have NULL set or get functions.
// This is the fundamental function for registering boot/module parameters.
// All the helper functions
//
// The macros to do compile-time type checking stolen from Jakub
// Jelinek, who IIRC came up with this idea for the 2.4 module init code.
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

// module_init() - driver initialization entry point
// @x: function to be run at kernel boot time or module insertion
//
// module_init() will either be called during do_initcalls() (if
// builtin) or at module insertion time (if a module).  There can only
// be one per module.
// module_exit() - driver exit entry point
// @x: function to be run when driver is removed
//
// module_exit() will wrap the driver clean-up code
// with cleanup_module() when used with rmmod when
// the driver is a module.  If the driver is statically
// compiled into the kernel, module_exit() has no effect.
// There can only be one per module.
// For userspace: you can also call me...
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
fn mapping_gfp_mask(mapping: *const address_space) -> u32 {
    unsafe { (*mapping).gfp_mask }
}

fn mapping_set_gfp_mask(m: *mut address_space, mask: u32) {
    unsafe {
        (*m).gfp_mask = mask;
    }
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
    __slate_bits_0: __slate_bits::__SlateBits747U0,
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
struct cgroup_namespace {
    ns: ns_common,
    user_ns: *mut user_namespace,
    ucounts: *mut ucounts,
    root_cset: *mut css_set,
}

fn css_get(css: *mut cgroup_subsys_state) {
    if (unsafe { (*css).flags }) & CSS_NO_REF == 0 {
        percpu_ref_get(unsafe { core::ptr::addr_of_mut!((*css).refcnt) });
    }
}

fn css_put(css: *mut cgroup_subsys_state) {
    if (unsafe { (*css).flags }) & CSS_NO_REF == 0 {
        percpu_ref_put(unsafe { core::ptr::addr_of_mut!((*css).refcnt) });
    }
}

core::arch::global_asm!(
    ".section\t\".initcall6.init\", \"a\"\t\t\n__initcall__kmod_loop__683_2343_loop_init6:\t\t\t\n.long\t{0} - .\t\n.previous\t\t\t\t\t\n",
    sym loop_init,
    options(att_syntax),
);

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

impl bio_vec {
    const ZERO: Self = Self {
        bv_page: core::ptr::null_mut(),
        bv_len: 0u32,
        bv_offset: 0u32,
    };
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
    let __UNIQUE_ID_x__601: u32 = unsafe {
        (*__bvec_iter_bvec(bvecs, iter)).bv_len.wrapping_sub(iter.bi_offset)
    };
    let __UNIQUE_ID_y__602: u32 = iter.bi_size;
    if __types_ok__2!(__UNIQUE_ID_x__601, __UNIQUE_ID_y__602) == 0 {
        unsafe { __compiletime_assert_603() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_x__601 < __UNIQUE_ID_y__602 {
        __UNIQUE_ID_x__601
    } else {
        __UNIQUE_ID_y__602
    };
    __v0
}

#[inline(always)]
fn mp_bvec_iter_offset(bvecs: *const bio_vec, iter: bvec_iter) -> u32 {
    unsafe { (*__bvec_iter_bvec(bvecs, iter)).bv_offset.wrapping_add(iter.bi_offset) }
}

#[inline(always)]
fn mp_bvec_iter_bvec(bvecs: *const bio_vec, iter: bvec_iter) -> bio_vec {
    let mut __slate_compound_0: bio_vec = unsafe { core::mem::zeroed() };
    return unsafe {
        *{
            __slate_compound_0 = bio_vec {
                bv_page: mp_bvec_iter_page(bvecs, iter),
                bv_len: mp_bvec_iter_len(bvecs, iter),
                bv_offset: mp_bvec_iter_offset(bvecs, iter),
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
    __slate_bits_0: __slate_bits::__SlateBits778U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits778U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits778U2,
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
    __slate_bits_3: __slate_bits::__SlateBits778U3,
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
    __slate_bits_0: __slate_bits::__SlateBits775U0,
}

fn dev_set_uevent_suppress(dev: *mut device, val: i32) {
    unsafe { (*dev).kobj.__slate_bits_0.__set_uevent_suppress(val as u32) };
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

// BLK_STS_AGAIN should only be returned if RQF_NOWAIT is set
// and the bio would block (cf bio_wouldblock_error())
#[repr(C)]
#[derive(Clone, Copy)]
struct bio {
    bi_next: *mut bio,
    bi_bdev: *mut block_device,
    bi_opf: u32,
    bi_flags: u16,
    bi_ioprio: u16,
    bi_write_hint: u8,
    bi_write_stream: u8,
    bi_status: u8,
    bi_bvec_gap_bit: u8,
    __bi_remaining: __SlateRecord_types_h_188,
    bi_io_vec: *mut bio_vec,
    bi_iter: bvec_iter,
    __slate_anon_12: __SlateRecord_blk_types_h_239,
    bi_end_io: Option<unsafe extern "C" fn(*mut bio)>,
    bi_private: *mut (),
    bi_blkg: *mut blkcg_gq,
    issue_time_ns: u64,
    bi_iocost_cost: u64,
    bi_vcnt: u16,
    bi_max_vecs: u16,
    __bi_cnt: __SlateRecord_types_h_188,
    bi_pool: *mut bio_set,
}

fn bio_op(bio: *const bio) -> u32 {
    (unsafe { (*bio).bi_opf }) & REQ_OP_MASK!()
}

fn op_is_write(op: u32) -> bool {
    op & (1i32 as u32) != 0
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
    __slate_bits_0: __slate_bits::__SlateBits571U0,
    fbatch: folio_batch,
    index: u64,
    saved_err: i32,
}

fn mem_cgroup_from_css(css: *mut cgroup_subsys_state) -> *mut mem_cgroup {
    core::ptr::null_mut::<mem_cgroup>()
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

#[repr(C)]
#[derive(Clone, Copy)]
struct miscdevice {
    minor: i32,
    name: *const u8,
    fops: *const file_operations,
    list: list_head,
    parent: *mut device,
    this_device: *mut device,
    groups: *mut *const attribute_group,
    nodename: *const u8,
    mode: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kstatfs {
    f_type: i64,
    f_bsize: i64,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: __SlateRecord_posix_types_h_79,
    f_namelen: i64,
    f_frsize: i64,
    f_flags: i64,
    f_spare: [i64; 4],
}

impl kstatfs {
    const ZERO: Self = Self {
        f_type: 0i64,
        f_bsize: 0i64,
        f_blocks: 0u64,
        f_bfree: 0u64,
        f_bavail: 0u64,
        f_files: 0u64,
        f_ffree: 0u64,
        f_fsid: __SlateRecord_posix_types_h_79::ZERO,
        f_namelen: 0i64,
        f_frsize: 0i64,
        f_flags: 0i64,
        f_spare: [0i64; 4],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq_list {
    head: *mut request,
    tail: *mut request,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_plug {
    mq_list: rq_list,
    cached_rqs: rq_list,
    cur_ktime: u64,
    nr_ios: u16,
    rq_count: u16,
    multiple_queues: bool,
    has_elevator: bool,
    cb_list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mempool {
    lock: spinlock,
    min_nr: i32,
    curr_nr: i32,
    elements: *mut *mut (),
    pool_data: *mut (),
    alloc: Option<unsafe extern "C" fn(u32, *mut ()) -> *mut ()>,
    free: Option<unsafe extern "C" fn(*mut (), *mut ())>,
    wait: wait_queue_head,
}

fn bio_no_advance_iter(bio: *const bio) -> bool {
    bio_op(bio) == REQ_OP_DISCARD || bio_op(bio) == REQ_OP_SECURE_ERASE
        || bio_op(bio) == REQ_OP_WRITE_ZEROES
}

fn bio_advance_iter_single(bio: *const bio, iter: &mut bvec_iter, bytes: u32) {
    unsafe {
        (*(iter as *mut bvec_iter)).bi_sector = (*(iter as *mut bvec_iter)).bi_sector
            .wrapping_add((bytes >> 9i32) as u64);
    }
    if bio_no_advance_iter(bio) {
        unsafe {
            (*(iter as *mut bvec_iter)).bi_size = (*(iter as *mut bvec_iter)).bi_size
                .wrapping_sub(bytes);
        }
    } else {
        bvec_iter_advance_single(
            unsafe { (*bio).bi_io_vec as *const bio_vec },
            iter,
            bytes,
        );
    }
}

// iterate over multi-page bvec
#[repr(C)]
#[derive(Clone, Copy)]
struct bio_list {
    head: *mut bio,
    tail: *mut bio,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct bio_set {
    bio_slab: *mut kmem_cache,
    front_pad: u32,
    cache: *mut bio_alloc_cache,
    bio_pool: mempool,
    bvec_pool: mempool,
    back_pad: u32,
    rescue_lock: spinlock,
    rescue_list: bio_list,
    rescue_work: work_struct,
    rescue_workqueue: *mut workqueue_struct,
    cpuhp_dead: hlist_node,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct sbitmap_word {
    word: u64,
    __slate_pad_1: [u8; 56],
    cleared: u64,
    swap_lock: raw_spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sbitmap {
    depth: u32,
    shift: u32,
    map_nr: u32,
    round_robin: bool,
    map: *mut sbitmap_word,
    alloc_hint: *mut u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct sbq_wait_state {
    wait: wait_queue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sbitmap_queue {
    sb: sbitmap,
    wake_batch: u32,
    wake_index: __SlateRecord_types_h_188,
    ws: *mut sbq_wait_state,
    ws_active: __SlateRecord_types_h_188,
    min_shallow_depth: u32,
    completion_cnt: __SlateRecord_types_h_188,
    wakeup_cnt: __SlateRecord_types_h_188,
}

// Enough for the string representation of any kind of UUID plus NULL.
// EFI UUID is 36 characters. MSDOS UUID is 11 characters.
#[repr(C)]
#[derive(Clone, Copy)]
struct partition_meta_info {
    uuid: [u8; 37],
    volname: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_integrity {
    flags: u8,
    csum_type: u8,
    metadata_size: u8,
    pi_offset: u8,
    interval_exp: u8,
    tag_size: u8,
    pi_tuple_size: u8,
}

impl blk_integrity {
    const ZERO: Self = Self {
        flags: 0u8,
        csum_type: 0u8,
        metadata_size: 0u8,
        pi_offset: 0u8,
        interval_exp: 0u8,
        tag_size: 0u8,
        pi_tuple_size: 0u8,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {
    major: i32,
    first_minor: i32,
    minors: i32,
    disk_name: [u8; 32],
    events: u16,
    event_flags: u16,
    part_tbl: xarray,
    part0: *mut block_device,
    fops: *const block_device_operations,
    queue: *mut request_queue,
    private_data: *mut (),
    bio_split: bio_set,
    flags: i32,
    state: u64,
    open_mutex: mutex,
    open_partitions: u32,
    bdi: *mut backing_dev_info,
    queue_kobj: kobject,
    slave_dir: *mut kobject,
    slave_bdevs: list_head,
    random: *mut timer_rand_state,
    ev: *mut disk_events,
    cdi: *mut cdrom_device_info,
    node_id: i32,
    bb: *mut badblocks,
    lockdep_map: lockdep_map,
    diskseq: u64,
    open_mode: u32,
    ia_ranges: *mut blk_independent_access_ranges,
    rqos_state_mutex: mutex,
}

fn disk_openers(disk: *mut gendisk) -> u32 {
    atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*(*disk).part0).bd_openers)
                as *const __SlateRecord_types_h_188
        },
    ) as u32
}

// The gendisk is refcounted by the part0 block_device, and the bd_device
// therein is also used for device model presentation in sysfs.
// supports passing on the FUA bit
// don't modify data until writeback is done
// always completes in submit context
// supports REQ_NOWAIT
// is a zoned device
// do not send FLUSH/FUA commands despite advertising a write cache
#[repr(C)]
#[derive(Clone, Copy)]
struct queue_limits {
    features: u32,
    flags: u32,
    seg_boundary_mask: u64,
    virt_boundary_mask: u64,
    max_hw_sectors: u32,
    max_dev_sectors: u32,
    chunk_sectors: u32,
    max_sectors: u32,
    max_user_sectors: u32,
    max_segment_size: u32,
    max_fast_segment_size: u32,
    physical_block_size: u32,
    logical_block_size: u32,
    alignment_offset: u32,
    io_min: u32,
    io_opt: u32,
    max_discard_sectors: u32,
    max_hw_discard_sectors: u32,
    max_user_discard_sectors: u32,
    max_secure_erase_sectors: u32,
    max_write_zeroes_sectors: u32,
    max_wzeroes_unmap_sectors: u32,
    max_hw_wzeroes_unmap_sectors: u32,
    max_user_wzeroes_unmap_sectors: u32,
    max_hw_zone_append_sectors: u32,
    max_zone_append_sectors: u32,
    discard_granularity: u32,
    discard_alignment: u32,
    zone_write_granularity: u32,
    atomic_write_hw_max: u32,
    atomic_write_max_sectors: u32,
    atomic_write_hw_boundary: u32,
    atomic_write_boundary_sectors: u32,
    atomic_write_hw_unit_min: u32,
    atomic_write_unit_min: u32,
    atomic_write_hw_unit_max: u32,
    atomic_write_unit_max: u32,
    max_segments: u16,
    max_integrity_segments: u16,
    max_discard_segments: u16,
    max_write_streams: u16,
    write_stream_granularity: u32,
    max_open_zones: u32,
    max_active_zones: u32,
    dma_alignment: u32,
    dma_pad_mask: u32,
    integrity: blk_integrity,
}

impl queue_limits {
    const ZERO: Self = Self {
        features: 0u32,
        flags: 0u32,
        seg_boundary_mask: 0u64,
        virt_boundary_mask: 0u64,
        max_hw_sectors: 0u32,
        max_dev_sectors: 0u32,
        chunk_sectors: 0u32,
        max_sectors: 0u32,
        max_user_sectors: 0u32,
        max_segment_size: 0u32,
        max_fast_segment_size: 0u32,
        physical_block_size: 0u32,
        logical_block_size: 0u32,
        alignment_offset: 0u32,
        io_min: 0u32,
        io_opt: 0u32,
        max_discard_sectors: 0u32,
        max_hw_discard_sectors: 0u32,
        max_user_discard_sectors: 0u32,
        max_secure_erase_sectors: 0u32,
        max_write_zeroes_sectors: 0u32,
        max_wzeroes_unmap_sectors: 0u32,
        max_hw_wzeroes_unmap_sectors: 0u32,
        max_user_wzeroes_unmap_sectors: 0u32,
        max_hw_zone_append_sectors: 0u32,
        max_zone_append_sectors: 0u32,
        discard_granularity: 0u32,
        discard_alignment: 0u32,
        zone_write_granularity: 0u32,
        atomic_write_hw_max: 0u32,
        atomic_write_max_sectors: 0u32,
        atomic_write_hw_boundary: 0u32,
        atomic_write_boundary_sectors: 0u32,
        atomic_write_hw_unit_min: 0u32,
        atomic_write_unit_min: 0u32,
        atomic_write_hw_unit_max: 0u32,
        atomic_write_unit_max: 0u32,
        max_segments: 0u16,
        max_integrity_segments: 0u16,
        max_discard_segments: 0u16,
        max_write_streams: 0u16,
        write_stream_granularity: 0u32,
        max_open_zones: 0u32,
        max_active_zones: 0u32,
        dma_alignment: 0u32,
        dma_pad_mask: 0u32,
        integrity: blk_integrity::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_independent_access_range {
    kobj: kobject,
    sector: u64,
    nr_sectors: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_independent_access_ranges {
    kobj: kobject,
    sysfs_registered: bool,
    nr_ia_ranges: u32,
    ia_range: [blk_independent_access_range; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct request_queue {
    queuedata: *mut (),
    elevator: *mut elevator_queue,
    mq_ops: *const blk_mq_ops,
    queue_ctx: *mut blk_mq_ctx,
    queue_flags: u64,
    rq_timeout: u32,
    queue_depth: u32,
    refs: refcount_struct,
    nr_hw_queues: u32,
    queue_hw_ctx: *mut *mut blk_mq_hw_ctx,
    q_usage_counter: percpu_ref,
    io_lock_cls_key: lock_class_key,
    io_lockdep_map: lockdep_map,
    q_lock_cls_key: lock_class_key,
    q_lockdep_map: lockdep_map,
    last_merge: *mut request,
    queue_lock: spinlock,
    quiesce_depth: i32,
    disk: *mut gendisk,
    mq_kobj: *mut kobject,
    limits: queue_limits,
    dev: *mut device,
    rpm_status: i32,
    pm_only: __SlateRecord_types_h_188,
    stats: *mut blk_queue_stats,
    rq_qos: *mut rq_qos,
    rq_qos_mutex: mutex,
    id: i32,
    nr_requests: u32,
    async_depth: u32,
    timeout: timer_list,
    timeout_work: work_struct,
    nr_active_requests_shared_tags: __SlateRecord_types_h_188,
    sched_shared_tags: *mut blk_mq_tags,
    icq_list: list_head,
    blkcg_pols: [u64; 1],
    root_blkg: *mut blkcg_gq,
    blkg_list: list_head,
    blkcg_mutex: mutex,
    node: i32,
    requeue_lock: spinlock,
    requeue_list: list_head,
    requeue_work: delayed_work,
    blk_trace: *mut blk_trace,
    fq: *mut blk_flush_queue,
    flush_list: list_head,
    elevator_lock: mutex,
    sysfs_lock: mutex,
    limits_lock: mutex,
    unused_hctx_list: list_head,
    unused_hctx_lock: spinlock,
    mq_freeze_depth: i32,
    callback_head: callback_head,
    mq_freeze_wq: wait_queue_head,
    mq_freeze_lock: mutex,
    tag_set: *mut blk_mq_tag_set,
    tag_set_list: list_head,
    debugfs_dir: *mut dentry,
    sched_debugfs_dir: *mut dentry,
    rqos_debugfs_dir: *mut dentry,
    debugfs_mutex: mutex,
}

fn add_disk(disk: *mut gendisk) -> i32 {
    unsafe {
        device_add_disk(
            core::ptr::null_mut::<device>(),
            disk,
            core::ptr::null_mut::<*const attribute_group>(),
        )
    }
}

fn bdev_get_queue(bdev: *mut block_device) -> *mut request_queue {
    return unsafe { (*bdev).bd_queue }; // this is never NULL
}

fn queue_limits_start_update(q: *mut request_queue) -> queue_limits {
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*q).limits_lock)) };
    return unsafe { (*q).limits };
}

fn bdev_limits(bdev: *mut block_device) -> *mut queue_limits {
    unsafe { core::ptr::addr_of_mut!((*bdev_get_queue(bdev)).limits) }
}

fn queue_logical_block_size(q: *const request_queue) -> u32 {
    unsafe { (*q).limits.logical_block_size }
}

fn bdev_logical_block_size(bdev: *mut block_device) -> u32 {
    queue_logical_block_size(bdev_get_queue(bdev) as *const request_queue)
}

fn bdev_max_discard_sectors(bdev: *mut block_device) -> u32 {
    unsafe { (*bdev_limits(bdev)).max_discard_sectors }
}

fn bdev_discard_granularity(bdev: *mut block_device) -> u32 {
    unsafe { (*bdev_limits(bdev)).discard_granularity }
}

fn bdev_write_zeroes_sectors(bdev: *mut block_device) -> u32 {
    unsafe { (*bdev_limits(bdev)).max_write_zeroes_sectors }
}

fn bdev_rot(bdev: *mut block_device) -> bool {
    blk_queue_rot!(bdev_get_queue(bdev)) != 0
}

fn queue_dma_alignment(q: *const request_queue) -> u32 {
    unsafe { (*q).limits.dma_alignment }
}

fn bdev_dma_alignment(bdev: *mut block_device) -> u32 {
    queue_dma_alignment(bdev_get_queue(bdev) as *const request_queue)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device_operations {
    submit_bio: Option<unsafe extern "C" fn(*mut bio)>,
    poll_bio: Option<unsafe extern "C" fn(*mut bio, *mut io_comp_batch, u32) -> i32>,
    open: Option<unsafe extern "C" fn(*mut gendisk, u32) -> i32>,
    release: Option<unsafe extern "C" fn(*mut gendisk)>,
    ioctl: Option<unsafe extern "C" fn(*mut block_device, u32, u32, u64) -> i32>,
    compat_ioctl: Option<unsafe extern "C" fn(*mut block_device, u32, u32, u64) -> i32>,
    check_events: Option<unsafe extern "C" fn(*mut gendisk, u32) -> u32>,
    unlock_native_capacity: Option<unsafe extern "C" fn(*mut gendisk)>,
    getgeo: Option<unsafe extern "C" fn(*mut gendisk, *mut hd_geometry) -> i32>,
    set_read_only: Option<unsafe extern "C" fn(*mut block_device, bool) -> i32>,
    free_disk: Option<unsafe extern "C" fn(*mut gendisk)>,
    swap_slot_free_notify: Option<unsafe extern "C" fn(*mut block_device, u64)>,
    report_zones: Option<unsafe extern "C" fn(*mut gendisk, u64, u32, *mut blk_report_zones_args) -> i32>,
    devnode: Option<unsafe extern "C" fn(*mut gendisk, *mut u16) -> *mut u8>,
    get_unique_id: Option<unsafe extern "C" fn(*mut gendisk, *mut u8, u32) -> i32>,
    owner: *mut module,
    pr_ops: *const pr_ops,
    alternative_gpt_sector: Option<unsafe extern "C" fn(*mut gendisk, *mut u64) -> i32>,
}

impl block_device_operations {
    const ZERO: Self = Self {
        submit_bio: None,
        poll_bio: None,
        open: None,
        release: None,
        ioctl: None,
        compat_ioctl: None,
        check_events: None,
        unlock_native_capacity: None,
        getgeo: None,
        set_read_only: None,
        free_disk: None,
        swap_slot_free_notify: None,
        report_zones: None,
        devnode: None,
        get_unique_id: None,
        owner: core::ptr::null_mut(),
        pr_ops: core::ptr::null(),
        alternative_gpt_sector: None,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_holder_ops {
    mark_dead: Option<unsafe extern "C" fn(*mut block_device, bool)>,
    sync: Option<unsafe extern "C" fn(*mut block_device)>,
    freeze: Option<unsafe extern "C" fn(*mut block_device) -> i32>,
    thaw: Option<unsafe extern "C" fn(*mut block_device) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_comp_batch {
    req_list: rq_list,
    need_ts: bool,
    complete: Option<unsafe extern "C" fn(*mut io_comp_batch)>,
    poll_ctx: *mut (),
}

// Maximum contiguous integrity buffer allocation.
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
struct request {
    q: *mut request_queue,
    mq_ctx: *mut blk_mq_ctx,
    mq_hctx: *mut blk_mq_hw_ctx,
    cmd_flags: u32,
    rq_flags: u32,
    tag: i32,
    internal_tag: i32,
    timeout: u32,
    __data_len: u32,
    __sector: u64,
    bio: *mut bio,
    biotail: *mut bio,
    __slate_anon_12: __SlateRecord_blk_mq_h_125,
    part: *mut block_device,
    alloc_time_ns: u64,
    start_time_ns: u64,
    io_start_time_ns: u64,
    stats_sectors: u16,
    nr_phys_segments: u16,
    nr_integrity_segments: u16,
    phys_gap_bit: u8,
    state: u32,
    r#ref: __SlateRecord_types_h_188,
    deadline: u64,
    __slate_anon_24: __SlateRecord_blk_mq_h_182,
    __slate_anon_25: __SlateRecord_blk_mq_h_193,
    elv: __SlateRecord_blk_mq_h_202,
    flush: __SlateRecord_blk_mq_h_207,
    fifo_time: u64,
    end_io: Option<unsafe extern "C" fn(*mut request, u8, *const io_comp_batch) -> u32>,
    end_io_data: *mut (),
}

fn req_op(req: *const request) -> u32 {
    (unsafe { (*req).cmd_flags }) & REQ_OP_MASK!()
}

fn req_get_ioprio(req: *mut request) -> u16 {
    if !::slate_support::opaque_is_null(unsafe { (*req).bio }) {
        return unsafe { (*(*req).bio).bi_ioprio };
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_hw_ctx {
    __slate_anon_0: __SlateRecord_blk_mq_h_323,
    run_work: delayed_work,
    cpumask: [cpumask; 1],
    next_cpu: i32,
    next_cpu_batch: i32,
    flags: u64,
    sched_data: *mut (),
    queue: *mut request_queue,
    fq: *mut blk_flush_queue,
    driver_data: *mut (),
    ctx_map: sbitmap,
    dispatch_from: *mut blk_mq_ctx,
    dispatch_busy: u32,
    r#type: u16,
    nr_ctx: u16,
    ctxs: *mut *mut blk_mq_ctx,
    dispatch_wait_lock: spinlock,
    dispatch_wait: wait_queue_entry,
    wait_index: __SlateRecord_types_h_188,
    tags: *mut blk_mq_tags,
    sched_tags: *mut blk_mq_tags,
    numa_node: i32,
    queue_num: u32,
    nr_active: __SlateRecord_types_h_188,
    cpuhp_online: hlist_node,
    cpuhp_dead: hlist_node,
    kobj: kobject,
    debugfs_dir: *mut dentry,
    sched_debugfs_dir: *mut dentry,
    hctx_list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_queue_map {
    mq_map: *mut u32,
    nr_queues: u32,
    queue_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_tag_set {
    ops: *const blk_mq_ops,
    map: [blk_mq_queue_map; 3],
    nr_maps: u32,
    nr_hw_queues: u32,
    queue_depth: u32,
    reserved_tags: u32,
    cmd_size: u32,
    numa_node: i32,
    timeout: u32,
    flags: u32,
    driver_data: *mut (),
    tags: *mut *mut blk_mq_tags,
    shared_tags: *mut blk_mq_tags,
    tag_list_lock: mutex,
    tag_list: list_head,
    srcu: *mut srcu_struct,
    tags_srcu: srcu_struct,
    update_nr_hwq_lock: rw_semaphore,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_queue_data {
    rq: *mut request,
    last: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_ops {
    queue_rq: Option<unsafe extern "C" fn(*mut blk_mq_hw_ctx, *const blk_mq_queue_data) -> u8>,
    commit_rqs: Option<unsafe extern "C" fn(*mut blk_mq_hw_ctx)>,
    queue_rqs: Option<unsafe extern "C" fn(*mut rq_list)>,
    get_budget: Option<unsafe extern "C" fn(*mut request_queue) -> i32>,
    put_budget: Option<unsafe extern "C" fn(*mut request_queue, i32)>,
    set_rq_budget_token: Option<unsafe extern "C" fn(*mut request, i32)>,
    get_rq_budget_token: Option<unsafe extern "C" fn(*mut request) -> i32>,
    timeout: Option<unsafe extern "C" fn(*mut request) -> u32>,
    poll: Option<unsafe extern "C" fn(*mut blk_mq_hw_ctx, *mut io_comp_batch) -> i32>,
    complete: Option<unsafe extern "C" fn(*mut request)>,
    init_hctx: Option<unsafe extern "C" fn(*mut blk_mq_hw_ctx, *mut (), u32) -> i32>,
    exit_hctx: Option<unsafe extern "C" fn(*mut blk_mq_hw_ctx, u32)>,
    init_request: Option<unsafe extern "C" fn(*mut blk_mq_tag_set, *mut request, u32, i32) -> i32>,
    exit_request: Option<unsafe extern "C" fn(*mut blk_mq_tag_set, *mut request, u32)>,
    cleanup_rq: Option<unsafe extern "C" fn(*mut request)>,
    busy: Option<unsafe extern "C" fn(*mut request_queue) -> bool>,
    map_queues: Option<unsafe extern "C" fn(*mut blk_mq_tag_set)>,
    show_rq: Option<unsafe extern "C" fn(*mut seq_file, *mut request)>,
}

impl blk_mq_ops {
    const ZERO: Self = Self {
        queue_rq: None,
        commit_rqs: None,
        queue_rqs: None,
        get_budget: None,
        put_budget: None,
        set_rq_budget_token: None,
        get_rq_budget_token: None,
        timeout: None,
        poll: None,
        complete: None,
        init_hctx: None,
        exit_hctx: None,
        init_request: None,
        exit_request: None,
        cleanup_rq: None,
        busy: None,
        map_queues: None,
        show_rq: None,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_tags {
    nr_tags: u32,
    nr_reserved_tags: u32,
    active_queues: u32,
    bitmap_tags: sbitmap_queue,
    breserved_tags: sbitmap_queue,
    rqs: *mut *mut request,
    static_rqs: *mut *mut request,
    page_list: list_head,
    lock: spinlock,
    callback_head: callback_head,
}

fn blk_mq_freeze_queue(q: *mut request_queue) -> u32 {
    let memflags: u32 = memalloc_noio_save();
    unsafe { blk_mq_freeze_queue_nomemsave(q) };
    memflags
}

fn blk_mq_unfreeze_queue(q: *mut request_queue, memflags: u32) {
    unsafe { blk_mq_unfreeze_queue_nomemrestore(q) };
    memalloc_noio_restore(memflags);
}

fn blk_should_fake_timeout(q: *mut request_queue) -> bool {
    if IS_ENABLED!() != 0
        && (unsafe {
            test_bit!(
                QUEUE_FLAG_FAIL_IO as i32,
                core::ptr::addr_of_mut!((*q).queue_flags)
            )
        }) != 0 {
        return unsafe { __blk_should_fake_timeout(q) };
    }
    false
}

fn blk_mq_rq_from_pdu(pdu: *mut ()) -> *mut request {
    unsafe {
        ((pdu as *const u8)
            .wrapping_offset(-((core::mem::size_of::<request>() as u64) as isize))
            as *mut ()) as *mut request
    }
}

fn blk_mq_rq_to_pdu(rq: *mut request) -> *mut () {
    rq.wrapping_offset(1 as isize) as *mut ()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct req_iterator {
    iter: bvec_iter,
    bio: *mut bio,
}

impl req_iterator {
    const ZERO: Self = Self {
        iter: bvec_iter::ZERO,
        bio: core::ptr::null_mut(),
    };
}

fn blk_rq_pos(rq: *const request) -> u64 {
    unsafe { (*rq).__sector }
}

fn blk_rq_bytes(rq: *const request) -> u32 {
    unsafe { (*rq).__data_len }
}

fn blk_rq_nr_bvec(rq: *mut request) -> u32 {
    let mut rq_iter: req_iterator = req_iterator::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(rq_iter) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut bv: bio_vec = bio_vec::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(bv) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut nr_bvec: u32 = 0;
    if !::slate_support::opaque_is_null(unsafe { (*rq).bio }) {
        rq_iter.bio = unsafe { (*rq).bio };
        while !::slate_support::opaque_is_null(rq_iter.bio) {
            rq_iter.iter = unsafe { (*rq_iter.bio).bi_iter };
            while rq_iter.iter.bi_size != 0
                && {
                    bv = mp_bvec_iter_bvec(
                        unsafe { (*rq_iter.bio).bi_io_vec as *const bio_vec },
                        rq_iter.iter,
                    );
                    true
                } {
                nr_bvec = nr_bvec.wrapping_add(1);
                {
                    let __t0 = rq_iter.bio as *const bio;
                    let __t1 = bv.bv_len;
                    bio_advance_iter_single(__t0, &mut rq_iter.iter, __t1)
                };
            }
            rq_iter.bio = unsafe { (*rq_iter.bio).bi_next };
        }
    }
    nr_bvec
}

#[repr(C)]
#[derive(Clone, Copy)]
struct loop_info {
    lo_number: i32,
    lo_device: u64,
    lo_inode: u64,
    lo_rdevice: u64,
    lo_offset: i32,
    lo_encrypt_type: i32,
    lo_encrypt_key_size: i32,
    lo_flags: i32,
    lo_name: [u8; 64],
    lo_encrypt_key: [u8; 32],
    lo_init: [u64; 2],
    reserved: [u8; 4],
}

impl loop_info {
    const ZERO: Self = Self {
        lo_number: 0i32,
        lo_device: 0u64,
        lo_inode: 0u64,
        lo_rdevice: 0u64,
        lo_offset: 0i32,
        lo_encrypt_type: 0i32,
        lo_encrypt_key_size: 0i32,
        lo_flags: 0i32,
        lo_name: [0u8; 64],
        lo_encrypt_key: [0u8; 32],
        lo_init: [0u64; 2],
        reserved: [0u8; 4],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct loop_info64 {
    lo_device: u64,
    lo_inode: u64,
    lo_rdevice: u64,
    lo_offset: u64,
    lo_sizelimit: u64,
    lo_number: u32,
    lo_encrypt_type: u32,
    lo_encrypt_key_size: u32,
    lo_flags: u32,
    lo_file_name: [u8; 64],
    lo_crypt_name: [u8; 64],
    lo_encrypt_key: [u8; 32],
    lo_init: [u64; 2],
}

impl loop_info64 {
    const ZERO: Self = Self {
        lo_device: 0u64,
        lo_inode: 0u64,
        lo_rdevice: 0u64,
        lo_offset: 0u64,
        lo_sizelimit: 0u64,
        lo_number: 0u32,
        lo_encrypt_type: 0u32,
        lo_encrypt_key_size: 0u32,
        lo_flags: 0u32,
        lo_file_name: [0u8; 64],
        lo_crypt_name: [0u8; 64],
        lo_encrypt_key: [0u8; 32],
        lo_init: [0u64; 2],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct loop_config {
    fd: u32,
    block_size: u32,
    info: loop_info64,
    __reserved: [u64; 8],
}

impl loop_config {
    const ZERO: Self = Self {
        fd: 0u32,
        block_size: 0u32,
        info: loop_info64::ZERO,
        __reserved: [0u64; 8],
    };
}

// /dev/loop-control interface
// Possible states of device
#[repr(C)]
#[derive(Clone, Copy)]
struct loop_device {
    lo_number: i32,
    lo_offset: i64,
    lo_sizelimit: i64,
    lo_flags: i32,
    lo_file_name: [u8; 64],
    lo_backing_file: *mut file,
    lo_min_dio_size: u32,
    lo_dio_mem_align: u32,
    lo_device: *mut block_device,
    old_gfp_mask: u32,
    lo_lock: spinlock,
    lo_state: i32,
    lo_work_lock: spinlock,
    workqueue: *mut workqueue_struct,
    rootcg_work: work_struct,
    rootcg_cmd_list: list_head,
    idle_worker_list: list_head,
    worker_tree: rb_root,
    timer: timer_list,
    sysfs_inited: bool,
    lo_queue: *mut request_queue,
    tag_set: blk_mq_tag_set,
    lo_disk: *mut gendisk,
    lo_mutex: mutex,
    idr_visible: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct loop_cmd {
    list_entry: list_head,
    /// use AIO interface to handle I/O
    use_aio: bool,
    /// only for aio
    r#ref: __SlateRecord_types_h_188,
    ret: i64,
    iocb: kiocb,
    bvec: *mut bio_vec,
    blkcg_css: *mut cgroup_subsys_state,
    memcg_css: *mut cgroup_subsys_state,
}

static mut loop_index_idr: idr = idr {
    idr_rt: xarray {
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
        xa_flags: (4i32 as u32)
            | ((1i32 << (___GFP_LAST_BIT as i32).wrapping_add(0i32)) as u32),
        xa_head: core::ptr::null_mut::<()>(),
    },
    idr_base: 0u32,
    idr_next: 0u32,
};

static mut loop_ctl_mutex: mutex = mutex {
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

static mut loop_validate_mutex: mutex = mutex {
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

/// loop_global_lock_killable() - take locks for safe loop_validate_file() test
///
/// @lo: struct loop_device
/// @global: true if @lo is about to bind another "struct loop_device", false otherwise
///
/// Returns 0 on success, -EINTR otherwise.
///
/// Since loop_validate_file() traverses on other "struct loop_device" if
/// is_loop_device() is true, we need a global lock for serializing concurrent
/// loop_configure()/loop_change_fd()/__loop_clr_fd() calls.
fn loop_global_lock_killable(lo: *mut loop_device, global: bool) -> i32 {
    let mut err: i32 = 0;
    if global {
        err = unsafe {
            mutex_lock_killable(core::ptr::addr_of_mut!(loop_validate_mutex))
        };
        if err != 0 {
            return err;
        }
    }
    err = unsafe { mutex_lock_killable(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if err != 0 && global {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!(loop_validate_mutex)) };
    }
    err
}

/// loop_global_unlock() - release locks taken by loop_global_lock_killable()
///
/// @lo: struct loop_device
/// @global: true if @lo was about to bind another "struct loop_device", false otherwise
fn loop_global_unlock(lo: *mut loop_device, global: bool) {
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if global {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!(loop_validate_mutex)) };
    }
}

static mut max_part: i32 = unsafe { core::mem::zeroed() };

static mut part_shift: i32 = unsafe { core::mem::zeroed() };

fn lo_calculate_size(lo: *mut loop_device, file: *mut file) -> i64 {
    let mut loopsize: i64 = 0;
    let mut ret: i32 = 0;
    if unsafe { S_ISBLK!((*file_inode(file as *const file)).i_mode) } {
        loopsize = i_size_read(unsafe { (*(*file).f_mapping).host as *const inode });
    } else {
        let mut stat: kstat = kstat::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(stat) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 192usize)
            };
        }
        // Get the accurate file size. This provides better results than
        // cached inode data, particularly for network filesystems where
        // metadata may be stale.
        ret = unsafe {
            vfs_getattr_nosec(
                core::ptr::addr_of!((*file).__slate_anon_10.f_path),
                core::ptr::addr_of_mut!(stat),
                STATX_SIZE,
                0u32,
            )
        };
        if ret != 0 {
            return 0;
        }
        loopsize = stat.size;
    }
    if (unsafe { (*lo).lo_offset }) > 0 {
        loopsize = loopsize.wrapping_sub(unsafe { (*lo).lo_offset });
    }
    // offset is beyond i_size, weird but possible
    if loopsize < 0 {
        return 0;
    }
    if (unsafe { (*lo).lo_sizelimit }) > 0
        && (unsafe { (*lo).lo_sizelimit }) < loopsize {
        loopsize = unsafe { (*lo).lo_sizelimit };
    }
    // Unfortunately, if we want to do I/O on the device,
    // the number of 512-byte sectors has to fit into a sector_t.
    loopsize >> 9i32
}

/// We support direct I/O only if lo_offset is aligned with the logical I/O size
/// of backing device, and the logical block size of loop is bigger than that of
/// the backing device.
fn lo_can_use_dio(lo: *mut loop_device) -> bool {
    if (unsafe { (*(*lo).lo_backing_file).f_mode }) & FMODE_CAN_ODIRECT == 0 {
        return false;
    }
    if queue_logical_block_size(unsafe { (*lo).lo_queue as *const request_queue })
        < unsafe { (*lo).lo_min_dio_size } {
        return false;
    }
    if (unsafe { (*lo).lo_offset & ((*lo).lo_min_dio_size.wrapping_sub(1) as i64) })
        != 0 {
        return false;
    }
    true
}

/// Direct I/O can be enabled either by using an O_DIRECT file descriptor, or by
/// passing in the LO_FLAGS_DIRECT_IO flag from userspace.  It will be silently
/// disabled when the device block size is too small or the offset is unaligned.
///
/// loop_get_status will always report the effective LO_FLAGS_DIRECT_IO flag and
/// not the originally passed in one.
fn loop_update_dio(lo: *mut loop_device) {
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*lo).lo_mutex));
    }
    let __ret_warn_on: i32 = ((unsafe { (*lo).lo_state }) == (Lo_bound as i32)
        && (unsafe { (*(*lo).lo_queue).mq_freeze_depth }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "656: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 656b - ., 3; .popsection\n# {0}",
                const 656i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_loop_update_dio_0,
                sym __slate_asm_string_loop_update_dio_1,
                const 205i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "657: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 657b - ., 4; .popsection\n# {0}",
                const 657i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if (unsafe { (*lo).lo_flags }) & (LO_FLAGS_DIRECT_IO as i32) != 0
        && !lo_can_use_dio(lo) {
        unsafe {
            (*lo).lo_flags &= !(LO_FLAGS_DIRECT_IO as i32);
        }
    }
}

/// loop_set_size() - sets device size and notifies userspace
/// @lo: struct loop_device to set the size for
/// @size: new size of the loop device
///
/// Callers must validate that the size passed into this function fits into
/// a sector_t, eg using loop_validate_size()
fn loop_set_size(lo: *mut loop_device, size: i64) {
    if !unsafe { set_capacity_and_notify((*lo).lo_disk, size as u64) } {
        unsafe {
            kobject_uevent(
                core::ptr::addr_of_mut!((*disk_to_dev!((*lo).lo_disk)).kobj),
                KOBJ_CHANGE,
            )
        };
    }
}

fn loop_clear_limits(lo: *mut loop_device, mode: i32) {
    let mut lim: queue_limits = queue_limits_start_update(unsafe { (*lo).lo_queue });
    if mode & FALLOC_FL_ZERO_RANGE != 0 {
        lim.max_write_zeroes_sectors = 0;
    }
    if mode & FALLOC_FL_PUNCH_HOLE != 0 {
        lim.max_hw_discard_sectors = 0;
        lim.discard_granularity = 0;
    }
    // XXX: this updates the queue limits without freezing the queue, which
    // is against the locking protocol and dangerous.  But we can't just
    // freeze the queue as we're inside the ->queue_rq method here.  So this
    // should move out into a workqueue unless we get the file operations to
    // advertise if they support specific fallocate operations.
    unsafe { queue_limits_commit_update((*lo).lo_queue, core::ptr::addr_of_mut!(lim)) };
}

fn lo_fallocate(lo: *mut loop_device, rq: *mut request, pos: i64, mut mode: i32) -> i32 {
    // We use fallocate to manipulate the space mappings used by the image
    // a.k.a. discard/zerorange.
    let file: *mut file = unsafe { (*lo).lo_backing_file };
    let mut ret: i32 = 0;
    mode |= FALLOC_FL_KEEP_SIZE;
    if bdev_max_discard_sectors(unsafe { (*lo).lo_device }) == 0 {
        return EOPNOTSUPP.wrapping_neg();
    }
    ret = unsafe {
        (*(*file).f_op).fallocate
            .unwrap()(file, mode, pos, blk_rq_bytes(rq as *const request) as i64) as i32
    };
    if unlikely!(
        ret != 0 && ret != EINVAL.wrapping_neg() && ret != EOPNOTSUPP.wrapping_neg()
    ) != 0 {
        return EIO.wrapping_neg();
    }
    // We initially configure the limits in a hope that fallocate is
    // supported and clear them here if that turns out not to be true.
    if unlikely!(ret == EOPNOTSUPP.wrapping_neg()) != 0 {
        loop_clear_limits(lo, mode);
    }
    ret
}

fn lo_req_flush(lo: *mut loop_device, rq: *mut request) -> i32 {
    let mut ret: i32 = unsafe { vfs_fsync((*lo).lo_backing_file, 0i32) };
    if unlikely!(ret != 0 && ret != EINVAL.wrapping_neg()) != 0 {
        ret = EIO.wrapping_neg();
    }
    ret
}

#[unsafe(link_section = ".text.slate_distinct.loop.lo_complete_rq")]
extern "C" fn lo_complete_rq(rq: *mut request) {
    let cmd: *mut loop_cmd = blk_mq_rq_to_pdu(rq) as *mut loop_cmd;
    let mut ret: u8 = BLK_STS_OK as u8;
    '__slate_break_0: {
        if (unsafe { (*cmd).ret }) < 0
            || (unsafe { (*cmd).ret }) == (blk_rq_bytes(rq as *const request) as i64)
            || req_op(rq as *const request) != REQ_OP_READ {
            if (unsafe { (*cmd).ret }) < 0 {
                ret = unsafe { errno_to_blk_status((*cmd).ret as i32) };
            }
        } else {
            // Short READ - if we got some data, advance our request and
            // retry it. If we got no data, end the rest with EIO.
            if (unsafe { (*cmd).ret }) != 0 {
                unsafe { blk_update_request(rq, BLK_STS_OK as u8, (*cmd).ret as u32) };
                unsafe {
                    (*cmd).ret = 0;
                }
                unsafe { blk_mq_requeue_request(rq, true) };
                break '__slate_break_0;
            } else {
                let mut bio: *mut bio = unsafe { (*rq).bio };
                while !::slate_support::opaque_is_null(bio) {
                    unsafe { zero_fill_bio(bio) };
                    bio = unsafe { (*bio).bi_next };
                }
                ret = BLK_STS_IOERR;
            }
        }
        unsafe { blk_mq_end_request(rq, ret) };
    }
}

fn lo_rw_aio_do_completion(cmd: *mut loop_cmd) {
    let rq: *mut request = blk_mq_rq_from_pdu(cmd as *mut ());
    if !atomic_dec_and_test(unsafe { core::ptr::addr_of_mut!((*cmd).r#ref) }) {
        return;
    }
    unsafe { kfree((*cmd).bvec as *const ()) };
    unsafe {
        (*cmd).bvec = core::ptr::null_mut::<bio_vec>();
    }
    if req_op(rq as *const request) == REQ_OP_WRITE {
        kiocb_end_write(unsafe { core::ptr::addr_of_mut!((*cmd).iocb) });
    }
    if likely!(!blk_should_fake_timeout(unsafe { (*rq).q })) != 0 {
        unsafe { blk_mq_complete_request(rq) };
    }
}

#[unsafe(link_section = ".text.slate_distinct.loop.lo_rw_aio_complete")]
extern "C" fn lo_rw_aio_complete(iocb: *mut kiocb, ret: i64) {
    let cmd: *mut loop_cmd = container_of__92!(iocb, loop_cmd);
    unsafe {
        (*cmd).ret = ret;
    }
    lo_rw_aio_do_completion(cmd);
}

fn lo_rw_aio(lo: *mut loop_device, cmd: *mut loop_cmd, pos: i64, rw: i32) -> i32 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut iter: iov_iter = iov_iter::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(iter) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let mut rq_iter: req_iterator = req_iterator::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(rq_iter) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let rq: *mut request = blk_mq_rq_from_pdu(cmd as *mut ());
    let file: *mut file = unsafe { (*lo).lo_backing_file };
    let mut nr_bvec: u32 = 0;
    let mut ret: i32 = 0;
    nr_bvec = blk_rq_nr_bvec(rq);
    if unsafe { (*rq).bio != (*rq).biotail } {
        let mut tmp: bio_vec = bio_vec::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize)
            };
        }
        let mut bvec: *mut bio_vec = core::ptr::null_mut();
        let mut __v0: *mut bio_vec;
        let __obj_size: u64 = size_mul(
            core::mem::size_of::<bio_vec>() as u64,
            nr_bvec as u64,
        );
        let mut __v1: *mut ();
        let mut __v2: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = _kmalloc_noprof(
                __obj_size,
                (1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32,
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
                (1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32,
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
        __v0 = __v1 as *mut bio_vec;
        unsafe {
            (*cmd).bvec = __v0;
        }
        if ::slate_support::opaque_is_null(unsafe { (*cmd).bvec }) {
            return EIO.wrapping_neg();
        }
        // The bios of the request may be started from the middle of
        // the 'bvec' because of bio splitting, so we can't directly
        // copy bio->bi_iov_vec to new bvec. The rq_for_each_bvec
        // API will take care of all details for us.
        bvec = unsafe { (*cmd).bvec };
        if !::slate_support::opaque_is_null(unsafe { (*rq).bio }) {
            rq_iter.bio = unsafe { (*rq).bio };
            while !::slate_support::opaque_is_null(rq_iter.bio) {
                rq_iter.iter = unsafe { (*rq_iter.bio).bi_iter };
                while rq_iter.iter.bi_size != 0
                    && {
                        tmp = mp_bvec_iter_bvec(
                            unsafe { (*rq_iter.bio).bi_io_vec as *const bio_vec },
                            rq_iter.iter,
                        );
                        true
                    } {
                    unsafe {
                        *bvec = tmp;
                    }
                    bvec = bvec.wrapping_offset(1 as isize);
                    {
                        let __t0 = rq_iter.bio as *const bio;
                        let __t1 = tmp.bv_len;
                        bio_advance_iter_single(__t0, &mut rq_iter.iter, __t1)
                    };
                }
                rq_iter.bio = unsafe { (*rq_iter.bio).bi_next };
            }
        }
        unsafe {
            iov_iter_bvec(
                core::ptr::addr_of_mut!(iter),
                rw as u32,
                (*cmd).bvec as *const bio_vec,
                nr_bvec as u64,
                blk_rq_bytes(rq as *const request) as u64,
            )
        };
        iter.iov_offset = 0;
    } else {
        // Same here, this bio may be started from the middle of the
        // 'bvec' because of bio splitting, so offset from the bvec
        // must be passed to iov iterator
        unsafe {
            iov_iter_bvec(
                core::ptr::addr_of_mut!(iter),
                rw as u32,
                __bvec_iter_bvec(
                    (*(*rq).bio).bi_io_vec as *const bio_vec,
                    (*(*rq).bio).bi_iter,
                ),
                nr_bvec as u64,
                blk_rq_bytes(rq as *const request) as u64,
            )
        };
        iter.iov_offset = unsafe { (*(*rq).bio).bi_iter.bi_offset as u64 };
    }
    atomic_set(unsafe { core::ptr::addr_of_mut!((*cmd).r#ref) }, 2i32);
    unsafe {
        (*cmd).iocb.ki_pos = pos;
        (*cmd).iocb.ki_filp = file;
        (*cmd).iocb.ki_ioprio = req_get_ioprio(rq);
    }
    if unsafe { (*cmd).use_aio } {
        unsafe {
            (*cmd).iocb.ki_complete = Some(lo_rw_aio_complete);
            (*cmd).iocb.ki_flags = IOCB_DIRECT;
        }
    } else {
        unsafe {
            (*cmd).iocb.ki_complete = None;
            (*cmd).iocb.ki_flags = 0;
        }
    }
    if rw == ITER_SOURCE {
        kiocb_start_write(unsafe { core::ptr::addr_of_mut!((*cmd).iocb) });
        ret = unsafe {
            (*(*file).f_op).write_iter
                .unwrap()(
                core::ptr::addr_of_mut!((*cmd).iocb),
                core::ptr::addr_of_mut!(iter),
            ) as i32
        };
    } else {
        ret = unsafe {
            (*(*file).f_op).read_iter
                .unwrap()(
                core::ptr::addr_of_mut!((*cmd).iocb),
                core::ptr::addr_of_mut!(iter),
            ) as i32
        };
    }
    lo_rw_aio_do_completion(cmd);
    if ret != EIOCBQUEUED.wrapping_neg() {
        lo_rw_aio_complete(unsafe { core::ptr::addr_of_mut!((*cmd).iocb) }, ret as i64);
    }
    EIOCBQUEUED.wrapping_neg()
}

fn do_req_filebacked(lo: *mut loop_device, rq: *mut request) -> i32 {
    let cmd: *mut loop_cmd = blk_mq_rq_to_pdu(rq) as *mut loop_cmd;
    let pos: i64 = ((blk_rq_pos(rq as *const request) as i64) << 9i32)
        .wrapping_add(unsafe { (*lo).lo_offset });
    match req_op(rq as *const request) {
        REQ_OP_FLUSH => {
            return lo_req_flush(lo, rq);
        }
        REQ_OP_WRITE_ZEROES => {
            return lo_fallocate(
                lo,
                rq,
                pos,
                if (unsafe { (*rq).cmd_flags }) & REQ_NOUNMAP!() != 0 {
                    FALLOC_FL_ZERO_RANGE
                } else {
                    FALLOC_FL_PUNCH_HOLE
                },
            );
            // If the caller doesn't want deallocation, call zeroout to
            // write zeroes the range.  Otherwise, punch them out.
        }
        REQ_OP_DISCARD => {
            return lo_fallocate(lo, rq, pos, FALLOC_FL_PUNCH_HOLE);
        }
        REQ_OP_WRITE => {
            return lo_rw_aio(lo, cmd, pos, ITER_SOURCE);
        }
        REQ_OP_READ => {
            return lo_rw_aio(lo, cmd, pos, ITER_DEST);
        }
        _ => {
            let __ret_warn_on: i32 = true as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                unsafe {
                    core::arch::asm!(
                        "658: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 658b - ., 3; .popsection\n# {0}",
                        const 658i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_do_req_filebacked_0,
                        sym __slate_asm_string_do_req_filebacked_1,
                        const 434i32,
                        const 2307i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "659: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 659b - ., 4; .popsection\n# {0}",
                        const 659i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            (__ret_warn_on != 0) as i64;
            return EIO.wrapping_neg();
        }
    }
    unsafe { core::mem::zeroed() }
}

fn loop_reread_partitions(lo: *mut loop_device) {
    let mut rc: i32 = 0;
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*(*lo).lo_disk).open_mutex)) };
    rc = unsafe { bdev_disk_changed((*lo).lo_disk, false) };
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*(*lo).lo_disk).open_mutex)) };
    if rc != 0 {
        unsafe {
            printk__5!(
                c"\x014%s: partition scan of loop%d (%s) failed (rc=%d)\n".as_ptr()
                    as *mut u8,
                c"loop_reread_partitions".as_ptr() as *mut u8,
                (*lo).lo_number,
                (*lo).lo_file_name.as_mut_ptr(),
                rc
            );
        }
    }
}

fn loop_update_dio_alignment(lo: *mut loop_device) {
    let file: *mut file = unsafe { (*lo).lo_backing_file };
    let sb_bdev: *mut block_device = unsafe {
        (*(*(*(*file).f_mapping).host).i_sb).s_bdev
    };
    let mut st: kstat = kstat::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(st) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 192usize) };
    }
    // Use the dio alignment of the file system if provided.  The incomoing
    // request's bio_vec is forwarded to the backing file unchanged, so its
    // required memory alignment becomes the device's dma_alignment when
    // used for direct-io.  The file system reports zeroed alignments if the
    // file can't be used for direct-io at all, so fall back to the block
    // device limits in that case.
    if (unsafe {
        vfs_getattr(
            core::ptr::addr_of!((*file).__slate_anon_10.f_path),
            core::ptr::addr_of_mut!(st),
            STATX_DIOALIGN,
            0u32,
        )
    }) == 0 && st.result_mask & STATX_DIOALIGN != 0 && st.dio_mem_align != 0 {
        unsafe {
            (*lo).lo_min_dio_size = st.dio_offset_align;
        }
        let mut __v0: u64;
        let __UNIQUE_ID_x__660: u32 = st.dio_mem_align.wrapping_sub(1);
        let __UNIQUE_ID_y__661: u64 = PAGE_SIZE!().wrapping_sub(1);
        if __types_ok__9!(__UNIQUE_ID_x__660, __UNIQUE_ID_y__661) == 0 {
            unsafe { __compiletime_assert_662() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if (__UNIQUE_ID_x__660 as u64) < __UNIQUE_ID_y__661 {
            __UNIQUE_ID_x__660 as u64
        } else {
            __UNIQUE_ID_y__661
        };
        unsafe {
            (*lo).lo_dio_mem_align = __v0 as u32;
        }
        return;
    }
    // In a perfect world this wouldn't be needed, but as of Linux 6.13 only
    // a handful of file systems support the STATX_DIOALIGN flag.
    if !::slate_support::opaque_is_null(sb_bdev) {
        unsafe {
            (*lo).lo_min_dio_size = bdev_logical_block_size(sb_bdev);
            (*lo).lo_dio_mem_align = bdev_dma_alignment(sb_bdev);
        }
        return;
    }
    unsafe {
        (*lo).lo_min_dio_size = SECTOR_SIZE as u32;
        (*lo).lo_dio_mem_align = SECTOR_SIZE.wrapping_sub(1) as u32;
    }
}

fn is_loop_device(file: *mut file) -> i32 {
    let i: *mut inode = unsafe { (*(*file).f_mapping).host };
    (!::slate_support::opaque_is_null(i) && unsafe { S_ISBLK!((*i).i_mode) }
        && imajor(i as *const inode) == (LOOP_MAJOR as u32)) as i32
}

fn loop_validate_file(file: *mut file, bdev: *mut block_device) -> i32 {
    let inode: *mut inode = unsafe { (*(*file).f_mapping).host };
    let mut f: *mut file = file;
    // Avoid recursion
    while is_loop_device(f) != 0 {
        let mut l: *mut loop_device = core::ptr::null_mut();
        lockdep_assert_held!(core::ptr::addr_of_mut!(loop_validate_mutex));
        if unsafe { (*(*(*f).f_mapping).host).i_rdev == (*bdev).bd_dev } {
            return EBADF.wrapping_neg();
        }
        l = unsafe {
            (*(*I_BDEV((*(*f).f_mapping).host)).bd_disk).private_data as *mut loop_device
        };
        if (unsafe { (*l).lo_state }) != (Lo_bound as i32) {
            return EINVAL.wrapping_neg();
        }
        // Order wrt setting lo->lo_backing_file in loop_configure().
        kcsan_rmb!();
        unsafe {
            core::arch::asm!("lfence", options(nostack, att_syntax));
        }
        f = unsafe { (*l).lo_backing_file };
    }
    if !unsafe { S_ISREG!((*inode).i_mode) } && !unsafe { S_ISBLK!((*inode).i_mode) } {
        return EINVAL.wrapping_neg();
    }
    0
}

fn loop_assign_backing_file(lo: *mut loop_device, file: *mut file) {
    unsafe {
        (*lo).lo_backing_file = file;
        (*lo).old_gfp_mask = mapping_gfp_mask((*file).f_mapping as *const address_space);
    }
    mapping_set_gfp_mask(
        unsafe { (*file).f_mapping },
        (unsafe { (*lo).old_gfp_mask }) & !(__GFP_IO!() | __GFP_FS!()),
    );
    if (unsafe { (*(*lo).lo_backing_file).f_flags }) & (O_DIRECT as u32) != 0 {
        unsafe {
            (*lo).lo_flags |= LO_FLAGS_DIRECT_IO as i32;
        }
    }
    loop_update_dio_alignment(lo);
}

fn loop_check_backing_file(file: *mut file) -> i32 {
    if (unsafe { (*(*file).f_op).read_iter }) == None {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*file).f_mode }) & FMODE_WRITE != 0
        && (unsafe { (*(*file).f_op).write_iter }) == None {
        return EINVAL.wrapping_neg();
    }
    0
}

/// loop_change_fd switched the backing store of a loopback device to
/// a new file. This is useful for operating system installers to free up
/// the original file and in High Availability environments to switch to
/// an alternative location for the content in case of server meltdown.
/// This can only work if the loop device is used read-only, and if the
/// new backing store is the same size and type as the old backing store.
fn loop_change_fd(lo: *mut loop_device, bdev: *mut block_device, arg: u32) -> i32 {
    let file: *mut file = unsafe { fget(arg) };
    let mut old_file: *mut file = core::ptr::null_mut();
    let mut memflags: u32 = 0;
    let mut error: i32 = 0;
    let mut partscan: bool = false;
    let mut is_loop: bool = false;
    if ::slate_support::opaque_is_null(file) {
        return EBADF.wrapping_neg();
    }
    error = loop_check_backing_file(file);
    if error != 0 {
        unsafe { fput(file) };
        return error;
    }
    // suppress uevents while reconfiguring the device
    dev_set_uevent_suppress(unsafe { disk_to_dev!((*lo).lo_disk) }, 1i32);
    is_loop = is_loop_device(file) != 0;
    error = loop_global_lock_killable(lo, is_loop);
    '__join_2: {
        if error == 0 {
            error = ENXIO.wrapping_neg();
            if (unsafe { (*lo).lo_state }) == (Lo_bound as i32) {
                // the loop device has to be read-only
                error = EINVAL.wrapping_neg();
                if (unsafe { (*lo).lo_flags }) & (LO_FLAGS_READ_ONLY as i32) != 0 {
                    error = loop_validate_file(file, bdev);
                    if error == 0 {
                        old_file = unsafe { (*lo).lo_backing_file };
                        error = EINVAL.wrapping_neg();
                        // size of the new backing store needs to be the same
                        if lo_calculate_size(lo, file)
                            == lo_calculate_size(lo, old_file) {
                            // We might switch to direct I/O mode for the loop device, write back
                            // all dirty data the page cache now that so that the individual I/O
                            // operations don't have to do that.
                            unsafe { vfs_fsync(file, 0i32) };
                            // and ... switch
                            unsafe { disk_force_media_change((*lo).lo_disk) };
                            memflags = blk_mq_freeze_queue(unsafe { (*lo).lo_queue });
                            unsafe {
                                mapping_set_gfp_mask(
                                    (*old_file).f_mapping,
                                    (*lo).old_gfp_mask,
                                )
                            };
                            loop_assign_backing_file(lo, file);
                            loop_update_dio(lo);
                            blk_mq_unfreeze_queue(unsafe { (*lo).lo_queue }, memflags);
                            partscan = (unsafe { (*lo).lo_flags })
                                & (LO_FLAGS_PARTSCAN as i32) != 0;
                            loop_global_unlock(lo, is_loop);
                            // Flush loop_validate_file() before fput(), for l->lo_backing_file
                            // might be pointing at old_file which might be the last reference.
                            if !is_loop {
                                unsafe {
                                    mutex_lock(core::ptr::addr_of_mut!(loop_validate_mutex))
                                };
                                unsafe {
                                    mutex_unlock(core::ptr::addr_of_mut!(loop_validate_mutex))
                                };
                            }
                            // We must drop file reference outside of lo_mutex as dropping
                            // the file ref can take open_mutex which creates circular locking
                            // dependency.
                            unsafe { fput(old_file) };
                            dev_set_uevent_suppress(
                                unsafe { disk_to_dev!((*lo).lo_disk) },
                                0i32,
                            );
                            if partscan {
                                loop_reread_partitions(lo);
                            }
                            error = 0;
                            break '__join_2;
                        }
                    }
                }
            }
            loop_global_unlock(lo, is_loop);
        }
        unsafe { fput(file) };
        dev_set_uevent_suppress(unsafe { disk_to_dev!((*lo).lo_disk) }, 0i32);
    }
    unsafe {
        kobject_uevent(
            core::ptr::addr_of_mut!((*disk_to_dev!((*lo).lo_disk)).kobj),
            KOBJ_CHANGE,
        )
    };
    error
}

// loop sysfs attributes
fn loop_attr_show(
    dev: *mut device,
    page: *mut u8,
    callback: Option<unsafe extern "C" fn(*mut loop_device, *mut u8) -> i64>,
) -> i64 {
    let disk: *mut gendisk = unsafe { (*dev_to_bdev!(dev)).bd_disk };
    let lo: *mut loop_device = unsafe { (*disk).private_data as *mut loop_device };
    unsafe { callback.unwrap()(lo, page) }
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_backing_file_show")]
extern "C" fn loop_attr_backing_file_show(lo: *mut loop_device, buf: *mut u8) -> i64 {
    let mut ret: i64 = 0;
    let mut p: *mut u8 = core::ptr::null_mut::<u8>();
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_lock) });
    if !::slate_support::opaque_is_null(unsafe { (*lo).lo_backing_file }) {
        p = unsafe {
            file_path((*lo).lo_backing_file, buf, PAGE_SIZE!().wrapping_sub(1) as i32)
        };
    }
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_lock) });
    if IS_ERR_OR_NULL(p as *const ()) {
        ret = PTR_ERR(p as *const ());
    } else {
        ret = unsafe { strlen(p as *const u8) as i64 };
        unsafe { memmove(buf as *mut (), p as *const (), ret as u64) };
        let __v0: i64 = ret;
        ret = __v0.wrapping_add(1);
        unsafe {
            *buf.wrapping_offset(__v0 as isize) = b'\n';
            *buf.wrapping_offset(ret as isize) = 0;
        }
    }
    ret
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_offset_show")]
extern "C" fn loop_attr_offset_show(lo: *mut loop_device, buf: *mut u8) -> i64 {
    unsafe {
        sysfs_emit(buf, c"%llu\n".as_ptr() as *const u8, (*lo).lo_offset as u64) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_sizelimit_show")]
extern "C" fn loop_attr_sizelimit_show(lo: *mut loop_device, buf: *mut u8) -> i64 {
    unsafe {
        sysfs_emit(buf, c"%llu\n".as_ptr() as *const u8, (*lo).lo_sizelimit as u64)
            as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_autoclear_show")]
extern "C" fn loop_attr_autoclear_show(lo: *mut loop_device, buf: *mut u8) -> i64 {
    let autoclear: i32 = (unsafe { (*lo).lo_flags }) & (LO_FLAGS_AUTOCLEAR as i32);
    unsafe {
        sysfs_emit(
            buf,
            c"%s\n".as_ptr() as *const u8,
            if autoclear != 0 {
                c"1".as_ptr() as *mut u8
            } else {
                c"0".as_ptr() as *mut u8
            },
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_partscan_show")]
extern "C" fn loop_attr_partscan_show(lo: *mut loop_device, buf: *mut u8) -> i64 {
    let partscan: i32 = (unsafe { (*lo).lo_flags }) & (LO_FLAGS_PARTSCAN as i32);
    unsafe {
        sysfs_emit(
            buf,
            c"%s\n".as_ptr() as *const u8,
            if partscan != 0 {
                c"1".as_ptr() as *mut u8
            } else {
                c"0".as_ptr() as *mut u8
            },
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_dio_show")]
extern "C" fn loop_attr_dio_show(lo: *mut loop_device, buf: *mut u8) -> i64 {
    let dio: i32 = (unsafe { (*lo).lo_flags }) & (LO_FLAGS_DIRECT_IO as i32);
    unsafe {
        sysfs_emit(
            buf,
            c"%s\n".as_ptr() as *const u8,
            if dio != 0 { c"1".as_ptr() as *mut u8 } else { c"0".as_ptr() as *mut u8 },
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_do_show_backing_file")]
extern "C" fn loop_attr_do_show_backing_file(
    d: *mut device,
    attr: *mut device_attribute,
    b: *mut u8,
) -> i64 {
    loop_attr_show(d, b, Some(loop_attr_backing_file_show))
}

static mut loop_attr_backing_file: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"backing_file".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_loop_c_717>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_717_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_717_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_717_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_717_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_717_6>() as i32)
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(loop_attr_do_show_backing_file),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_do_show_offset")]
extern "C" fn loop_attr_do_show_offset(
    d: *mut device,
    attr: *mut device_attribute,
    b: *mut u8,
) -> i64 {
    loop_attr_show(d, b, Some(loop_attr_offset_show))
}

static mut loop_attr_offset: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"offset".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_loop_c_718>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_718_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_718_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_718_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_718_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_718_6>() as i32)
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(loop_attr_do_show_offset),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_do_show_sizelimit")]
extern "C" fn loop_attr_do_show_sizelimit(
    d: *mut device,
    attr: *mut device_attribute,
    b: *mut u8,
) -> i64 {
    loop_attr_show(d, b, Some(loop_attr_sizelimit_show))
}

static mut loop_attr_sizelimit: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"sizelimit".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_loop_c_719>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_719_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_719_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_719_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_719_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_719_6>() as i32)
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(loop_attr_do_show_sizelimit),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_do_show_autoclear")]
extern "C" fn loop_attr_do_show_autoclear(
    d: *mut device,
    attr: *mut device_attribute,
    b: *mut u8,
) -> i64 {
    loop_attr_show(d, b, Some(loop_attr_autoclear_show))
}

static mut loop_attr_autoclear: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"autoclear".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_loop_c_720>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_720_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_720_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_720_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_720_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_720_6>() as i32)
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(loop_attr_do_show_autoclear),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_do_show_partscan")]
extern "C" fn loop_attr_do_show_partscan(
    d: *mut device,
    attr: *mut device_attribute,
    b: *mut u8,
) -> i64 {
    loop_attr_show(d, b, Some(loop_attr_partscan_show))
}

static mut loop_attr_partscan: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"partscan".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_loop_c_721>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_721_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_721_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_721_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_721_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_721_6>() as i32)
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(loop_attr_do_show_partscan),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.loop.loop_attr_do_show_dio")]
extern "C" fn loop_attr_do_show_dio(
    d: *mut device,
    attr: *mut device_attribute,
    b: *mut u8,
) -> i64 {
    loop_attr_show(d, b, Some(loop_attr_dio_show))
}

static mut loop_attr_dio: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"dio".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_loop_c_722>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_722_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_722_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_722_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_722_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_722_6>() as i32)
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(loop_attr_do_show_dio),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut loop_attrs: __SlateAlign16<[*mut attribute; 7]> = __SlateAlign16(
    unsafe {
        [
            core::ptr::addr_of_mut!(loop_attr_backing_file.attr),
            core::ptr::addr_of_mut!(loop_attr_offset.attr),
            core::ptr::addr_of_mut!(loop_attr_sizelimit.attr),
            core::ptr::addr_of_mut!(loop_attr_autoclear.attr),
            core::ptr::addr_of_mut!(loop_attr_partscan.attr),
            core::ptr::addr_of_mut!(loop_attr_dio.attr),
            core::ptr::null_mut::<attribute>(),
        ]
    },
);

static mut loop_attribute_group: attribute_group = {
    let mut __t0: attribute_group = unsafe { core::mem::zeroed() };
    __t0.name = c"loop".as_ptr() as *const u8;
    __t0.__slate_anon_4 = __SlateRecord_sysfs_h_118 {
        attrs: unsafe { core::ptr::addr_of_mut!(loop_attrs.0) as *mut *mut attribute },
    };
    __t0
};

fn loop_sysfs_init(lo: *mut loop_device) {
    unsafe {
        (*lo).sysfs_inited = sysfs_create_group(
            core::ptr::addr_of_mut!((*disk_to_dev!((*lo).lo_disk)).kobj),
            core::ptr::addr_of_mut!(loop_attribute_group) as *const attribute_group,
        ) == 0;
    }
}

fn loop_sysfs_exit(lo: *mut loop_device) {
    if unsafe { (*lo).sysfs_inited } {
        unsafe {
            sysfs_remove_group(
                core::ptr::addr_of_mut!((*disk_to_dev!((*lo).lo_disk)).kobj),
                core::ptr::addr_of_mut!(loop_attribute_group) as *const attribute_group,
            )
        };
    }
}

fn loop_get_discard_config(
    lo: *mut loop_device,
    granularity: &mut u32,
    max_discard_sectors: &mut u32,
) {
    let file: *mut file = unsafe { (*lo).lo_backing_file };
    let inode: *mut inode = unsafe { (*(*file).f_mapping).host };
    let mut sbuf: kstatfs = kstatfs::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(sbuf) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 120usize) };
    }
    // If the backing device is a block device, mirror its zeroing
    // capability. Set the discard sectors to the block device's zeroing
    // capabilities because loop discards result in blkdev_issue_zeroout(),
    // not blkdev_issue_discard(). This maintains consistent behavior with
    // file-backed loop devices: discarded regions read back as zero.
    if unsafe { S_ISBLK!((*inode).i_mode) } {
        let bdev: *mut block_device = unsafe { I_BDEV(inode) };
        *max_discard_sectors = bdev_write_zeroes_sectors(bdev);
        *granularity = bdev_discard_granularity(bdev);
        // We use punch hole to reclaim the free space used by the
        // image a.k.a. discard.
    } else {
        if (unsafe { (*(*file).f_op).fallocate }) != None
            && (unsafe {
                vfs_statfs(
                    core::ptr::addr_of!((*file).__slate_anon_10.f_path),
                    core::ptr::addr_of_mut!(sbuf),
                )
            }) == 0 {
            *max_discard_sectors = UINT_MAX >> 9i32;
            *granularity = sbuf.f_bsize as u32;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct loop_worker {
    rb_node: rb_node,
    work: work_struct,
    cmd_list: list_head,
    idle_list: list_head,
    lo: *mut loop_device,
    blkcg_css: *mut cgroup_subsys_state,
    last_ran_at: u64,
}

fn queue_on_root_worker(css: *mut cgroup_subsys_state) -> i32 {
    (::slate_support::opaque_is_null(css) || css == unsafe { blkcg_root_css }) as i32
}

fn loop_queue_work(lo: *mut loop_device, cmd: *mut loop_cmd) {
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_6: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_7: __SlateRecord_types_h_195 = unsafe {
        core::mem::zeroed()
    };
    let mut node: *mut *mut rb_node = core::ptr::null_mut();
    let mut parent: *mut rb_node = core::ptr::null_mut::<rb_node>();
    let mut cur_worker: *mut loop_worker = core::ptr::null_mut();
    let mut worker: *mut loop_worker = core::ptr::null_mut::<loop_worker>();
    let mut work: *mut work_struct = core::ptr::null_mut();
    let mut cmd_list: *mut list_head = core::ptr::null_mut();
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_work_lock) });
    if queue_on_root_worker(unsafe { (*cmd).blkcg_css }) == 0 {
        node = unsafe { core::ptr::addr_of_mut!((*lo).worker_tree.rb_node) };
        while !::slate_support::opaque_is_null(unsafe { *node }) {
            parent = unsafe { *node };
            cur_worker = unsafe { container_of__101!(*node, loop_worker) };
            if unsafe { (*cur_worker).blkcg_css == (*cmd).blkcg_css } {
                worker = cur_worker;
                break;
            } else {
                if unsafe {
                    ((*cur_worker).blkcg_css as i64) < ((*cmd).blkcg_css as i64)
                } {
                    node = unsafe { core::ptr::addr_of_mut!((*(*node)).rb_left) };
                } else {
                    node = unsafe { core::ptr::addr_of_mut!((*(*node)).rb_right) };
                }
            }
        }
        if ::slate_support::opaque_is_null(worker) {
            let mut __v2: *mut loop_worker;
            let __obj_size: u64 = size_mul(
                core::mem::size_of::<loop_worker>() as u64,
                1u64,
            );
            let mut __v3: *mut ();
            let mut __v4: *mut ();
            let mut _res: *mut () = core::ptr::null_mut();
            if mem_alloc_profiling_enabled() {
                let mut _old: *mut alloc_tag = core::ptr::null_mut();
                _old = core::ptr::null_mut::<alloc_tag>();
                _res = _kzalloc_noprof(
                    __obj_size,
                    ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_NOWARN_BIT as i32)) as u32),
                    unsafe {
                        *{
                            __slate_compound_5 = __SlateRecord_slab_h_532 {};
                            core::ptr::addr_of_mut!(__slate_compound_5)
                        }
                    },
                );
                alloc_tag_restore!();
            } else {
                _res = _kzalloc_noprof(
                    __obj_size,
                    ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_NOWARN_BIT as i32)) as u32),
                    unsafe {
                        *{
                            __slate_compound_6 = __SlateRecord_slab_h_532 {};
                            core::ptr::addr_of_mut!(__slate_compound_6)
                        }
                    },
                );
            }
            __v4 = _res;
            __v3 = __v4;
            __v2 = __v3 as *mut loop_worker;
            worker = __v2;
            // In the event we cannot allocate a worker, just queue on the
            // rootcg worker and issue the I/O as the rootcg
            if ::slate_support::opaque_is_null(worker) {
                unsafe {
                    (*cmd).blkcg_css = core::ptr::null_mut::<cgroup_subsys_state>();
                }
                if !::slate_support::opaque_is_null(unsafe { (*cmd).memcg_css }) {
                    css_put(unsafe { (*cmd).memcg_css });
                }
                unsafe {
                    (*cmd).memcg_css = core::ptr::null_mut::<cgroup_subsys_state>();
                }
            } else {
                unsafe {
                    (*worker).blkcg_css = (*cmd).blkcg_css;
                }
                css_get(unsafe { (*worker).blkcg_css });
                __init_work(unsafe { core::ptr::addr_of_mut!((*worker).work) }, 0i32);
                unsafe {
                    (*core::ptr::addr_of_mut!((*worker).work)).data = *{
                        __slate_compound_7 = __SlateRecord_types_h_195 {
                            counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32))
                                .wrapping_sub(1) << (WORK_OFFQ_POOL_SHIFT as i32)) as i64,
                        };
                        core::ptr::addr_of_mut!(__slate_compound_7)
                    };
                }
                INIT_LIST_HEAD(
                    unsafe {
                        core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*worker).work)).entry)
                    },
                );
                unsafe {
                    (*core::ptr::addr_of_mut!((*worker).work)).func = Some(loop_workfn);
                }
                INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*worker).cmd_list) });
                INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*worker).idle_list) });
                unsafe {
                    (*worker).lo = lo;
                }
                rb_link_node(
                    unsafe { core::ptr::addr_of_mut!((*worker).rb_node) },
                    parent,
                    node,
                );
                unsafe {
                    rb_insert_color(
                        core::ptr::addr_of_mut!((*worker).rb_node),
                        core::ptr::addr_of_mut!((*lo).worker_tree),
                    )
                };
            }
        }
    }
    if !::slate_support::opaque_is_null(worker) {
        // We need to remove from the idle list here while
        // holding the lock so that the idle timer doesn't
        // free the worker
        if list_empty(
            unsafe { core::ptr::addr_of_mut!((*worker).idle_list) as *const list_head },
        ) == 0 {
            list_del_init(unsafe { core::ptr::addr_of_mut!((*worker).idle_list) });
        }
        work = unsafe { core::ptr::addr_of_mut!((*worker).work) };
        cmd_list = unsafe { core::ptr::addr_of_mut!((*worker).cmd_list) };
    } else {
        work = unsafe { core::ptr::addr_of_mut!((*lo).rootcg_work) };
        cmd_list = unsafe { core::ptr::addr_of_mut!((*lo).rootcg_cmd_list) };
    }
    list_add_tail(unsafe { core::ptr::addr_of_mut!((*cmd).list_entry) }, cmd_list);
    queue_work(unsafe { (*lo).workqueue }, work);
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_work_lock) });
}

static mut __key__850: lock_class_key = lock_class_key::ZERO;

fn loop_set_timer(lo: *mut loop_device) {
    unsafe {
        timer_reduce(
            core::ptr::addr_of_mut!((*lo).timer),
            core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                .wrapping_add(LOOP_IDLE_WORKER_TIMEOUT!() as u64),
        )
    };
}

fn loop_free_idle_workers(lo: *mut loop_device, delete_all: bool) {
    let mut pos: *mut loop_worker = core::ptr::null_mut();
    let mut worker: *mut loop_worker = core::ptr::null_mut();
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_work_lock) });
    worker = unsafe {
        list_first_entry__27!(core::ptr::addr_of_mut!((*lo).idle_worker_list))
    };
    pos = list_next_entry__22!(worker, idle_list);
    while (unsafe {
        list_entry_is_head!(
            worker,
            core::ptr::addr_of_mut!((*lo).idle_worker_list),
            idle_list
        )
    }) == 0 {
        let __v2: bool = if !delete_all {
            unsafe {
                time_is_after_jiffies!(
                    (*worker).last_ran_at
                        .wrapping_add(60i32.wrapping_mul(1000i32) as u64)
                )
            }
        } else {
            false
        };
        if __v2 {
            break;
        }
        list_del(unsafe { core::ptr::addr_of_mut!((*worker).idle_list) });
        unsafe {
            rb_erase(
                core::ptr::addr_of_mut!((*worker).rb_node),
                core::ptr::addr_of_mut!((*lo).worker_tree),
            )
        };
        css_put(unsafe { (*worker).blkcg_css });
        unsafe { kfree(worker as *const ()) };
        worker = pos;
        pos = list_next_entry__22!(pos, idle_list);
    }
    if list_empty(
        unsafe { core::ptr::addr_of_mut!((*lo).idle_worker_list) as *const list_head },
    ) == 0 {
        loop_set_timer(lo);
    }
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_work_lock) });
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_free_idle_workers_timer")]
extern "C" fn loop_free_idle_workers_timer(timer: *mut timer_list) {
    let lo: *mut loop_device = container_of__24!(timer, loop_device);
    loop_free_idle_workers(lo, false);
    return;
}

/// loop_set_status_from_info - configure device from loop_info
/// @lo: struct loop_device to configure
/// @info: struct loop_info64 to configure the device with
///
/// Configures the loop device parameters according to the passed
/// in loop_info64 configuration.
fn loop_set_status_from_info(lo: *mut loop_device, info: *const loop_info64) -> i32 {
    if (unsafe { (*info).lo_encrypt_key_size as u32 }) > (LO_KEY_SIZE as u32) {
        return EINVAL.wrapping_neg();
    }
    match unsafe { (*info).lo_encrypt_type } {
        0 => {}
        1 => {
            printk__2!(
                c"\x014support for the xor transformation has been removed.\n".as_ptr()
                    as *mut u8
            );
            return EINVAL.wrapping_neg();
        }
        18 => {
            printk__2!(
                c"\x014support for cryptoloop has been removed.  Use dm-crypt instead.\n"
                    .as_ptr() as *mut u8
            );
            return EINVAL.wrapping_neg();
        }
        _ => {
            return EINVAL.wrapping_neg();
        }
    }
    // Avoid assigning overflow values
    if (unsafe { (*info).lo_offset }) > (LLONG_MAX as u64)
        || (unsafe { (*info).lo_sizelimit }) > (LLONG_MAX as u64) {
        return EOVERFLOW.wrapping_neg();
    }
    unsafe {
        (*lo).lo_offset = (*info).lo_offset as i64;
        (*lo).lo_sizelimit = (*info).lo_sizelimit as i64;
    }
    unsafe {
        memcpy(
            (*lo).lo_file_name.as_mut_ptr() as *mut (),
            (*info).lo_file_name.as_ptr() as *const (),
            LO_NAME_SIZE as u64,
        )
    };
    unsafe {
        *(*lo).lo_file_name
            .as_mut_ptr()
            .wrapping_offset(LO_NAME_SIZE.wrapping_sub(1) as isize) = 0;
    }
    0
}

fn loop_default_blocksize(lo: *mut loop_device) -> u32 {
    // In case of direct I/O, match underlying minimum I/O size
    if (unsafe { (*lo).lo_flags }) & (LO_FLAGS_DIRECT_IO as i32) != 0 {
        return unsafe { (*lo).lo_min_dio_size };
    }
    SECTOR_SIZE as u32
}

fn loop_set_dma_limit(lo: *mut loop_device, lim: *mut queue_limits) {
    // Direct I/O forwards the user pages to the backing file unchanged, so
    // track the backing's DMA alignment requirement as the mode is toggled.
    if (unsafe { (*lo).lo_flags }) & (LO_FLAGS_DIRECT_IO as i32) != 0 {
        unsafe {
            (*lim).dma_alignment = max_t__2!(
                u32,
                (*lo).lo_dio_mem_align,
                SECTOR_SIZE.wrapping_sub(1)
            );
        }
    } else {
        unsafe {
            (*lim).dma_alignment = SECTOR_SIZE.wrapping_sub(1) as u32;
        }
    }
}

fn loop_update_limits(lo: *mut loop_device, lim: *mut queue_limits, mut bsize: u32) {
    let file: *mut file = unsafe { (*lo).lo_backing_file };
    let inode: *mut inode = unsafe { (*(*file).f_mapping).host };
    let mut backing_bdev: *mut block_device = core::ptr::null_mut::<block_device>();
    let mut granularity: u32 = 0;
    let mut max_discard_sectors: u32 = 0;
    if unsafe { S_ISBLK!((*inode).i_mode) } {
        backing_bdev = unsafe { I_BDEV(inode) };
    } else {
        if !::slate_support::opaque_is_null(unsafe { (*(*inode).i_sb).s_bdev }) {
            backing_bdev = unsafe { (*(*inode).i_sb).s_bdev };
        }
    }
    if bsize == 0 {
        bsize = loop_default_blocksize(lo);
    }
    loop_get_discard_config(lo, &mut granularity, &mut max_discard_sectors);
    unsafe {
        (*lim).logical_block_size = bsize;
        (*lim).physical_block_size = bsize;
        (*lim).io_min = bsize;
    }
    loop_set_dma_limit(lo, lim);
    unsafe {
        (*lim).features &= !(BLK_FEAT_WRITE_CACHE | BLK_FEAT_ROTATIONAL);
    }
    if (unsafe { (*(*file).f_op).fsync }) != None
        && (unsafe { (*lo).lo_flags }) & (LO_FLAGS_READ_ONLY as i32) == 0 {
        unsafe {
            (*lim).features |= BLK_FEAT_WRITE_CACHE;
        }
    }
    if !::slate_support::opaque_is_null(backing_bdev) && bdev_rot(backing_bdev) {
        unsafe {
            (*lim).features |= BLK_FEAT_ROTATIONAL;
        }
    }
    unsafe {
        (*lim).max_hw_discard_sectors = max_discard_sectors;
        (*lim).max_write_zeroes_sectors = max_discard_sectors;
    }
    if max_discard_sectors != 0 {
        unsafe {
            (*lim).discard_granularity = granularity;
        }
    } else {
        unsafe {
            (*lim).discard_granularity = 0;
        }
    }
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_configure")]
extern "C" fn loop_configure(
    lo: *mut loop_device,
    mode: u32,
    bdev: *mut block_device,
    config: *const loop_config,
) -> i32 {
    let file: *mut file = unsafe { fget((*config).fd) };
    let mut lim: queue_limits = queue_limits::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(lim) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 192usize) };
    }
    let mut error: i32 = 0;
    let mut size: i64 = 0;
    let mut partscan: bool = false;
    let mut is_loop: bool = false;
    if ::slate_support::opaque_is_null(file) {
        return EBADF.wrapping_neg();
    }
    error = loop_check_backing_file(file);
    if error != 0 {
        unsafe { fput(file) };
        return error;
    }
    is_loop = is_loop_device(file) != 0;
    // This is safe, since we have a reference from open().
    unsafe { __module_get(core::ptr::null_mut::<module>()) };
    // If we don't hold exclusive handle for the device, upgrade to it
    // here to avoid changing device under exclusive owner.
    '__slate_break_0: {
        if mode & BLK_OPEN_EXCL == 0 {
            error = unsafe {
                bd_prepare_to_claim(
                    bdev,
                    core::mem::transmute::<Option<unsafe extern "C" fn(*mut loop_device, u32, *mut block_device, *const loop_config) -> i32>, *mut ()>(
                        Some(loop_configure),
                    ),
                    core::ptr::null::<blk_holder_ops>(),
                )
            };
            if error != 0 {
                break '__slate_break_0;
            }
        }
        error = loop_global_lock_killable(lo, is_loop);
        if error == 0 {
            error = EBUSY.wrapping_neg();
            '__slate_break_1: {
                if (unsafe { (*lo).lo_state }) == (Lo_unbound as i32) {
                    error = loop_validate_file(file, bdev);
                    if error == 0 {
                        if (unsafe { (*config).info.lo_flags })
                            & (!LOOP_CONFIGURE_SETTABLE_FLAGS!() as u32) != 0 {
                            error = EINVAL.wrapping_neg();
                        } else {
                            error = loop_set_status_from_info(
                                lo,
                                unsafe { core::ptr::addr_of!((*config).info) },
                            );
                            if error == 0 {
                                unsafe {
                                    (*lo).lo_flags = (*config).info.lo_flags as i32;
                                }
                                if (unsafe { (*file).f_mode }) & FMODE_WRITE == 0
                                    || mode & BLK_OPEN_WRITE == 0
                                    || (unsafe { (*(*file).f_op).write_iter }) == None {
                                    unsafe {
                                        (*lo).lo_flags |= LO_FLAGS_READ_ONLY as i32;
                                    }
                                }
                                if ::slate_support::opaque_is_null(
                                    unsafe { (*lo).workqueue },
                                ) {
                                    let mut __v2: *mut workqueue_struct;
                                    let mut __v3: *mut workqueue_struct;
                                    let mut _res: *mut workqueue_struct = core::ptr::null_mut();
                                    if mem_alloc_profiling_enabled() {
                                        let mut _old: *mut alloc_tag = core::ptr::null_mut();
                                        _old = core::ptr::null_mut::<alloc_tag>();
                                        _res = unsafe {
                                            alloc_workqueue_noprof(
                                                c"loop%d".as_ptr() as *const u8,
                                                ((WQ_UNBOUND as i32) | (WQ_FREEZABLE as i32)) as u32,
                                                0i32,
                                                (*lo).lo_number,
                                            )
                                        };
                                        alloc_tag_restore!();
                                    } else {
                                        _res = unsafe {
                                            alloc_workqueue_noprof(
                                                c"loop%d".as_ptr() as *const u8,
                                                ((WQ_UNBOUND as i32) | (WQ_FREEZABLE as i32)) as u32,
                                                0i32,
                                                (*lo).lo_number,
                                            )
                                        };
                                    }
                                    __v3 = _res;
                                    __v2 = __v3;
                                    unsafe {
                                        (*lo).workqueue = __v2;
                                    }
                                    if ::slate_support::opaque_is_null(
                                        unsafe { (*lo).workqueue },
                                    ) {
                                        error = ENOMEM.wrapping_neg();
                                        break '__slate_break_1;
                                    }
                                }
                                // suppress uevents while reconfiguring the device
                                dev_set_uevent_suppress(
                                    unsafe { disk_to_dev!((*lo).lo_disk) },
                                    1i32,
                                );
                                unsafe { disk_force_media_change((*lo).lo_disk) };
                                unsafe {
                                    set_disk_ro(
                                        (*lo).lo_disk,
                                        (*lo).lo_flags & (LO_FLAGS_READ_ONLY as i32) != 0,
                                    )
                                };
                                unsafe {
                                    (*lo).lo_device = bdev;
                                }
                                loop_assign_backing_file(lo, file);
                                lim = queue_limits_start_update(unsafe { (*lo).lo_queue });
                                loop_update_limits(
                                    lo,
                                    core::ptr::addr_of_mut!(lim),
                                    unsafe { (*config).block_size },
                                );
                                // No need to freeze the queue as the device isn't bound yet.
                                error = unsafe {
                                    queue_limits_commit_update(
                                        (*lo).lo_queue,
                                        core::ptr::addr_of_mut!(lim),
                                    )
                                };
                                if error == 0 {
                                    // We might switch to direct I/O mode for the loop device, write back
                                    // all dirty data the page cache now that so that the individual I/O
                                    // operations don't have to do that.
                                    unsafe { vfs_fsync(file, 0i32) };
                                    loop_update_dio(lo);
                                    loop_sysfs_init(lo);
                                    size = lo_calculate_size(lo, file);
                                    loop_set_size(lo, size);
                                    // Order wrt reading lo_state in loop_validate_file().
                                    kcsan_wmb!();
                                    unsafe {
                                        core::arch::asm!("sfence", options(nostack, att_syntax));
                                    }
                                    if !(__native_word__11!()
                                        || ((const { core::mem::size_of::<i32>() }) as u64)
                                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                                        unsafe { __compiletime_assert_665() };
                                        unsafe { core::hint::unreachable_unchecked() };
                                    }
                                    unsafe {
                                        __WRITE_ONCE__3!((*lo).lo_state, Lo_bound as i32);
                                    }
                                    if (unsafe { part_shift }) != 0 {
                                        unsafe {
                                            (*lo).lo_flags |= LO_FLAGS_PARTSCAN as i32;
                                        }
                                    }
                                    partscan = (unsafe { (*lo).lo_flags })
                                        & (LO_FLAGS_PARTSCAN as i32) != 0;
                                    if partscan {
                                        clear_bit(
                                            GD_SUPPRESS_PART_SCAN as i64,
                                            unsafe { core::ptr::addr_of_mut!((*(*lo).lo_disk).state) },
                                        );
                                    }
                                    dev_set_uevent_suppress(
                                        unsafe { disk_to_dev!((*lo).lo_disk) },
                                        0i32,
                                    );
                                    unsafe {
                                        kobject_uevent(
                                            core::ptr::addr_of_mut!((*disk_to_dev!(
                                                (*lo).lo_disk
                                            )).kobj),
                                            KOBJ_CHANGE,
                                        )
                                    };
                                    loop_global_unlock(lo, is_loop);
                                    if partscan {
                                        loop_reread_partitions(lo);
                                    }
                                    if mode & BLK_OPEN_EXCL == 0 {
                                        unsafe {
                                            bd_abort_claiming(
                                                bdev,
                                                core::mem::transmute::<Option<unsafe extern "C" fn(*mut loop_device, u32, *mut block_device, *const loop_config) -> i32>, *mut ()>(
                                                    Some(loop_configure),
                                                ),
                                            )
                                        };
                                    }
                                    return 0;
                                }
                            }
                        }
                    }
                }
            }
            loop_global_unlock(lo, is_loop);
        }
        if mode & BLK_OPEN_EXCL == 0 {
            unsafe {
                bd_abort_claiming(
                    bdev,
                    core::mem::transmute::<Option<unsafe extern "C" fn(*mut loop_device, u32, *mut block_device, *const loop_config) -> i32>, *mut ()>(
                        Some(loop_configure),
                    ),
                )
            };
        }
    }
    unsafe { fput(file) };
    // This is safe: open() is still holding a reference.
    unsafe { module_put(core::ptr::null_mut::<module>()) };
    error
}

fn __loop_clr_fd(lo: *mut loop_device) {
    let mut lim: queue_limits = queue_limits::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(lim) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 192usize) };
    }
    let mut filp: *mut file = core::ptr::null_mut();
    let gfp: u32 = unsafe { (*lo).old_gfp_mask };
    let mut err: i32 = 0;
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_lock) });
    filp = unsafe { (*lo).lo_backing_file };
    unsafe {
        (*lo).lo_backing_file = core::ptr::null_mut::<file>();
    }
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_lock) });
    unsafe {
        (*lo).lo_device = core::ptr::null_mut::<block_device>();
        (*lo).lo_offset = 0;
        (*lo).lo_sizelimit = 0;
    }
    unsafe {
        memset((*lo).lo_file_name.as_mut_ptr() as *mut (), 0i32, LO_NAME_SIZE as u64)
    };
    // Reset the block size to the default.
    //
    // No queue freezing needed because this is called from the final
    // ->release call only, so there can't be any outstanding I/O.
    lim = queue_limits_start_update(unsafe { (*lo).lo_queue });
    lim.logical_block_size = SECTOR_SIZE as u32;
    lim.physical_block_size = SECTOR_SIZE as u32;
    lim.io_min = SECTOR_SIZE as u32;
    unsafe { queue_limits_commit_update((*lo).lo_queue, core::ptr::addr_of_mut!(lim)) };
    unsafe { invalidate_disk((*lo).lo_disk) };
    loop_sysfs_exit(lo);
    // let user-space know about this change
    unsafe {
        kobject_uevent(
            core::ptr::addr_of_mut!((*disk_to_dev!((*lo).lo_disk)).kobj),
            KOBJ_CHANGE,
        )
    };
    mapping_set_gfp_mask(unsafe { (*filp).f_mapping }, gfp);
    // This is safe: open() is still holding a reference.
    unsafe { module_put(core::ptr::null_mut::<module>()) };
    unsafe { disk_force_media_change((*lo).lo_disk) };
    // Remove all partitions, including partitions added manually with
    // BLKPG, which may exist even if LO_FLAGS_PARTSCAN is not set.
    //
    // open_mutex has been held already in release path, so don't acquire
    // it here.
    err = unsafe { bdev_disk_changed((*lo).lo_disk, false) };
    if err != 0 {
        unsafe {
            printk__4!(
                c"\x014%s: partition scan of loop%d failed (rc=%d)\n".as_ptr()
                    as *mut u8,
                c"__loop_clr_fd".as_ptr() as *mut u8,
                (*lo).lo_number,
                err
            );
        }
    }
    // Device is gone, no point in returning error
    // lo->lo_state is set to Lo_unbound here after removing partitions has
    // finished. There cannot be anybody else entering __loop_clr_fd() as
    // Lo_rundown state protects us from all the other places trying to
    // change the 'lo' device.
    unsafe {
        (*lo).lo_flags = 0;
    }
    if (unsafe { part_shift }) == 0 {
        set_bit(
            GD_SUPPRESS_PART_SCAN as i64,
            unsafe { core::ptr::addr_of_mut!((*(*lo).lo_disk).state) },
        );
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if !(__native_word__11!()
        || ((const { core::mem::size_of::<i32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_666() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__3!((*lo).lo_state, Lo_unbound as i32);
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    // Need not hold lo_mutex to fput backing file. Calling fput holding
    // lo_mutex triggers a circular lock dependency possibility warning as
    // fput can take open_mutex which is usually taken before lo_mutex.
    unsafe { fput(filp) };
}

fn loop_clr_fd(lo: *mut loop_device) -> i32 {
    let mut err: i32 = 0;
    // Since lo_ioctl() is called without locks held, it is possible that
    // loop_configure()/loop_change_fd() and loop_clr_fd() run in parallel.
    //
    // Therefore, use global lock when setting Lo_rundown state in order to
    // make sure that loop_validate_file() will fail if the "struct file"
    // which loop_configure()/loop_change_fd() found via fget() was this
    // loop device.
    err = loop_global_lock_killable(lo, true);
    if err != 0 {
        return err;
    }
    if (unsafe { (*lo).lo_state }) != (Lo_bound as i32) {
        loop_global_unlock(lo, true);
        return ENXIO.wrapping_neg();
    }
    // Mark the device for removing the backing device on last close.
    // If we are the only opener, also switch the state to roundown here to
    // prevent new openers from coming in.
    unsafe {
        (*lo).lo_flags |= LO_FLAGS_AUTOCLEAR as i32;
    }
    if disk_openers(unsafe { (*lo).lo_disk }) == 1 {
        if !(__native_word__11!()
            || ((const { core::mem::size_of::<i32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_667() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__3!((*lo).lo_state, Lo_rundown as i32);
        }
    }
    loop_global_unlock(lo, true);
    0
}

fn loop_set_status(lo: *mut loop_device, info: *const loop_info64) -> i32 {
    let mut err: i32 = 0;
    let mut partscan: bool = false;
    let mut size_changed: bool = false;
    let mut memflags: u32 = 0;
    err = unsafe { mutex_lock_killable(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if err != 0 {
        return err;
    }
    if (unsafe { (*lo).lo_state }) != (Lo_bound as i32) {
        err = ENXIO.wrapping_neg();
    } else {
        if unsafe {
            ((*lo).lo_offset as u64) != (*info).lo_offset
                || ((*lo).lo_sizelimit as u64) != (*info).lo_sizelimit
        } {
            size_changed = true;
            unsafe { sync_blockdev((*lo).lo_device) };
            unsafe { invalidate_bdev((*lo).lo_device) };
        }
        // I/O needs to be drained before changing lo_offset or lo_sizelimit
        memflags = blk_mq_freeze_queue(unsafe { (*lo).lo_queue });
        err = loop_set_status_from_info(lo, info);
        if err == 0 {
            partscan = (unsafe { (*lo).lo_flags }) & (LO_FLAGS_PARTSCAN as i32) == 0
                && (unsafe { (*info).lo_flags }) & LO_FLAGS_PARTSCAN != 0;
            unsafe {
                (*lo).lo_flags &= !LOOP_SET_STATUS_CLEARABLE_FLAGS!();
                (*lo).lo_flags = (((*lo).lo_flags as u32)
                    | (*info).lo_flags & (LOOP_SET_STATUS_SETTABLE_FLAGS!() as u32))
                    as i32;
            }
            // update the direct I/O flag if lo_offset changed
            loop_update_dio(lo);
        }
        blk_mq_unfreeze_queue(unsafe { (*lo).lo_queue }, memflags);
        if partscan {
            clear_bit(
                GD_SUPPRESS_PART_SCAN as i64,
                unsafe { core::ptr::addr_of_mut!((*(*lo).lo_disk).state) },
            );
        }
        if err == 0 && size_changed {
            let new_size: i64 = lo_calculate_size(lo, unsafe { (*lo).lo_backing_file });
            loop_set_size(lo, new_size);
        }
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if partscan {
        loop_reread_partitions(lo);
    }
    err
}

fn loop_get_status(lo: *mut loop_device, info: *mut loop_info64) -> i32 {
    let mut path: path = path::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(path) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut stat: kstat = kstat::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(stat) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 192usize) };
    }
    let mut ret: i32 = 0;
    ret = unsafe { mutex_lock_killable(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if ret != 0 {
        return ret;
    }
    if (unsafe { (*lo).lo_state }) != (Lo_bound as i32) {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
        return ENXIO.wrapping_neg();
    }
    unsafe { memset(info as *mut (), 0i32, core::mem::size_of::<loop_info64>() as u64) };
    unsafe {
        (*info).lo_number = (*lo).lo_number as u32;
        (*info).lo_offset = (*lo).lo_offset as u64;
        (*info).lo_sizelimit = (*lo).lo_sizelimit as u64;
        (*info).lo_flags = (*lo).lo_flags as u32;
    }
    unsafe {
        memcpy(
            (*info).lo_file_name.as_mut_ptr() as *mut (),
            (*lo).lo_file_name.as_mut_ptr() as *const (),
            LO_NAME_SIZE as u64,
        )
    };
    // Drop lo_mutex while we call into the filesystem.
    path = unsafe { (*(*lo).lo_backing_file).__slate_anon_10.f_path };
    unsafe { path_get(core::ptr::addr_of_mut!(path) as *const path) };
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    ret = unsafe {
        vfs_getattr(
            core::ptr::addr_of_mut!(path) as *const path,
            core::ptr::addr_of_mut!(stat),
            STATX_INO,
            AT_STATX_SYNC_AS_STAT as u32,
        )
    };
    if ret == 0 {
        unsafe {
            (*info).lo_device = huge_encode_dev(stat.dev);
            (*info).lo_inode = stat.ino;
            (*info).lo_rdevice = huge_encode_dev(stat.rdev);
        }
    }
    unsafe { path_put(core::ptr::addr_of_mut!(path) as *const path) };
    ret
}

fn loop_info64_from_old(info: *const loop_info, info64: *mut loop_info64) {
    unsafe {
        memset(info64 as *mut (), 0i32, core::mem::size_of::<loop_info64>() as u64)
    };
    unsafe {
        (*info64).lo_number = (*info).lo_number as u32;
        (*info64).lo_device = (*info).lo_device;
        (*info64).lo_inode = (*info).lo_inode;
        (*info64).lo_rdevice = (*info).lo_rdevice;
        (*info64).lo_offset = (*info).lo_offset as u64;
        (*info64).lo_sizelimit = 0;
        (*info64).lo_flags = (*info).lo_flags as u32;
    }
    unsafe {
        memcpy(
            (*info64).lo_file_name.as_mut_ptr() as *mut (),
            (*info).lo_name.as_ptr() as *const (),
            LO_NAME_SIZE as u64,
        )
    };
}

fn loop_info64_to_old(info64: *const loop_info64, info: *mut loop_info) -> i32 {
    unsafe { memset(info as *mut (), 0i32, core::mem::size_of::<loop_info>() as u64) };
    unsafe {
        (*info).lo_number = (*info64).lo_number as i32;
        (*info).lo_device = (*info64).lo_device;
        (*info).lo_inode = (*info64).lo_inode;
        (*info).lo_rdevice = (*info64).lo_rdevice;
        (*info).lo_offset = (*info64).lo_offset as i32;
        (*info).lo_flags = (*info64).lo_flags as i32;
    }
    unsafe {
        memcpy(
            (*info).lo_name.as_mut_ptr() as *mut (),
            (*info64).lo_file_name.as_ptr() as *const (),
            LO_NAME_SIZE as u64,
        )
    };
    // error in case values were truncated
    if unsafe {
        (*info).lo_device != (*info64).lo_device
            || (*info).lo_rdevice != (*info64).lo_rdevice
            || (*info).lo_inode != (*info64).lo_inode
            || ((*info).lo_offset as u64) != (*info64).lo_offset
    } {
        return EOVERFLOW.wrapping_neg();
    }
    0
}

fn loop_set_status_old(lo: *mut loop_device, arg: *const loop_info) -> i32 {
    let mut info: loop_info = loop_info::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 168usize) };
    }
    let mut info64: loop_info64 = loop_info64::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info64) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 232usize) };
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(info) as *mut (),
        arg as *const (),
        core::mem::size_of::<loop_info>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    loop_info64_from_old(
        core::ptr::addr_of_mut!(info) as *const loop_info,
        core::ptr::addr_of_mut!(info64),
    );
    loop_set_status(lo, core::ptr::addr_of_mut!(info64) as *const loop_info64)
}

fn loop_set_status64(lo: *mut loop_device, arg: *const loop_info64) -> i32 {
    let mut info64: loop_info64 = loop_info64::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info64) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 232usize) };
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(info64) as *mut (),
        arg as *const (),
        core::mem::size_of::<loop_info64>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    loop_set_status(lo, core::ptr::addr_of_mut!(info64) as *const loop_info64)
}

fn loop_get_status_old(lo: *mut loop_device, arg: *mut loop_info) -> i32 {
    let mut info: loop_info = loop_info::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 168usize) };
    }
    let mut info64: loop_info64 = loop_info64::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info64) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 232usize) };
    }
    let mut err: i32 = 0;
    if ::slate_support::opaque_is_null(arg) {
        return EINVAL.wrapping_neg();
    }
    err = loop_get_status(lo, core::ptr::addr_of_mut!(info64));
    if err == 0 {
        err = loop_info64_to_old(
            core::ptr::addr_of_mut!(info64) as *const loop_info64,
            core::ptr::addr_of_mut!(info),
        );
    }
    if err == 0
        && copy_to_user(
            arg as *mut (),
            core::ptr::addr_of_mut!(info) as *const (),
            core::mem::size_of::<loop_info>() as u64,
        ) != 0 {
        err = EFAULT.wrapping_neg();
    }
    err
}

fn loop_get_status64(lo: *mut loop_device, arg: *mut loop_info64) -> i32 {
    let mut info64: loop_info64 = loop_info64::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info64) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 232usize) };
    }
    let mut err: i32 = 0;
    if ::slate_support::opaque_is_null(arg) {
        return EINVAL.wrapping_neg();
    }
    err = loop_get_status(lo, core::ptr::addr_of_mut!(info64));
    if err == 0
        && copy_to_user(
            arg as *mut (),
            core::ptr::addr_of_mut!(info64) as *const (),
            core::mem::size_of::<loop_info64>() as u64,
        ) != 0 {
        err = EFAULT.wrapping_neg();
    }
    err
}

fn loop_set_capacity(lo: *mut loop_device) -> i32 {
    let mut size: i64 = 0;
    if unlikely!((unsafe { (*lo).lo_state }) != (Lo_bound as i32)) != 0 {
        return ENXIO.wrapping_neg();
    }
    size = lo_calculate_size(lo, unsafe { (*lo).lo_backing_file });
    loop_set_size(lo, size);
    0
}

fn loop_set_dio(lo: *mut loop_device, arg: u64) -> i32 {
    let use_dio: bool = arg != 0;
    let mut memflags: u32 = 0;
    let mut lim: queue_limits = queue_limits::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(lim) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 192usize) };
    }
    if (unsafe { (*lo).lo_state }) != (Lo_bound as i32) {
        return ENXIO.wrapping_neg();
    }
    if (use_dio as i32)
        == (((unsafe { (*lo).lo_flags }) & (LO_FLAGS_DIRECT_IO as i32) != 0) as i32) {
        return 0;
    }
    if use_dio {
        if !lo_can_use_dio(lo) {
            return EINVAL.wrapping_neg();
        }
        // flush dirty pages before starting to use direct I/O
        unsafe { vfs_fsync((*lo).lo_backing_file, 0i32) };
    }
    lim = queue_limits_start_update(unsafe { (*lo).lo_queue });
    memflags = blk_mq_freeze_queue(unsafe { (*lo).lo_queue });
    if use_dio {
        unsafe {
            (*lo).lo_flags |= LO_FLAGS_DIRECT_IO as i32;
        }
    } else {
        unsafe {
            (*lo).lo_flags &= !(LO_FLAGS_DIRECT_IO as i32);
        }
    }
    loop_set_dma_limit(lo, core::ptr::addr_of_mut!(lim));
    unsafe { queue_limits_commit_update((*lo).lo_queue, core::ptr::addr_of_mut!(lim)) };
    blk_mq_unfreeze_queue(unsafe { (*lo).lo_queue }, memflags);
    0
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_set_block_size")]
extern "C" fn loop_set_block_size(
    lo: *mut loop_device,
    mode: u32,
    bdev: *mut block_device,
    arg: u64,
) -> i32 {
    let mut lim: queue_limits = queue_limits::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(lim) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 192usize) };
    }
    let mut memflags: u32 = 0;
    let mut err: i32 = 0;
    // If we don't hold exclusive handle for the device, upgrade to it
    // here to avoid changing device under exclusive owner.
    if mode & BLK_OPEN_EXCL == 0 {
        err = unsafe {
            bd_prepare_to_claim(
                bdev,
                core::mem::transmute::<Option<unsafe extern "C" fn(*mut loop_device, u32, *mut block_device, u64) -> i32>, *mut ()>(
                    Some(loop_set_block_size),
                ),
                core::ptr::null::<blk_holder_ops>(),
            )
        };
        if err != 0 {
            return err;
        }
    }
    err = unsafe { mutex_lock_killable(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if err == 0 {
        if (unsafe { (*lo).lo_state }) != (Lo_bound as i32) {
            err = ENXIO.wrapping_neg();
        } else {
            if (unsafe { (*(*lo).lo_queue).limits.logical_block_size as u64 }) != arg {
                unsafe { sync_blockdev((*lo).lo_device) };
                unsafe { invalidate_bdev((*lo).lo_device) };
                lim = queue_limits_start_update(unsafe { (*lo).lo_queue });
                loop_update_limits(lo, core::ptr::addr_of_mut!(lim), arg as u32);
                memflags = blk_mq_freeze_queue(unsafe { (*lo).lo_queue });
                err = unsafe {
                    queue_limits_commit_update(
                        (*lo).lo_queue,
                        core::ptr::addr_of_mut!(lim),
                    )
                };
                loop_update_dio(lo);
                blk_mq_unfreeze_queue(unsafe { (*lo).lo_queue }, memflags);
            }
        }
        unsafe { mutex_unlock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    }
    if mode & BLK_OPEN_EXCL == 0 {
        unsafe {
            bd_abort_claiming(
                bdev,
                core::mem::transmute::<Option<unsafe extern "C" fn(*mut loop_device, u32, *mut block_device, u64) -> i32>, *mut ()>(
                    Some(loop_set_block_size),
                ),
            )
        };
    }
    err
}

fn lo_simple_ioctl(lo: *mut loop_device, cmd: u32, arg: u64) -> i32 {
    let mut err: i32 = 0;
    err = unsafe { mutex_lock_killable(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if err != 0 {
        return err;
    }
    match cmd {
        0x4c07 => {
            err = loop_set_capacity(lo);
        }
        0x4c08 => {
            err = loop_set_dio(lo, arg);
        }
        _ => {
            err = EINVAL.wrapping_neg();
        }
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    err
}

#[unsafe(link_section = ".text.slate_distinct.loop.lo_ioctl")]
extern "C" fn lo_ioctl(bdev: *mut block_device, mode: u32, cmd: u32, arg: u64) -> i32 {
    let lo: *mut loop_device = unsafe {
        (*(*bdev).bd_disk).private_data as *mut loop_device
    };
    let argp: *mut () = arg as *mut ();
    let mut err: i32 = 0;
    match cmd {
        0x4c00 => {
            // Legacy case - pass in a zeroed out struct loop_config with
            // only the file descriptor set , which corresponds with the
            // default parameters we'd have used otherwise.
            let mut config: loop_config = loop_config::ZERO;
            {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(config) as *mut _)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 304usize)
                };
            }
            unsafe {
                memset(
                    core::ptr::addr_of_mut!(config) as *mut (),
                    0i32,
                    core::mem::size_of::<loop_config>() as u64,
                )
            };
            config.fd = arg as u32;
            return loop_configure(
                lo,
                mode,
                bdev,
                core::ptr::addr_of_mut!(config) as *const loop_config,
            );
        }
        0x4c0a => {
            let mut config: loop_config = loop_config::ZERO;
            {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(config) as *mut _)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 304usize)
                };
            }
            if copy_from_user(
                core::ptr::addr_of_mut!(config) as *mut (),
                argp as *const (),
                core::mem::size_of::<loop_config>() as u64,
            ) != 0 {
                return EFAULT.wrapping_neg();
            }
            return loop_configure(
                lo,
                mode,
                bdev,
                core::ptr::addr_of_mut!(config) as *const loop_config,
            );
        }
        0x4c06 => {
            return loop_change_fd(lo, bdev, arg as u32);
        }
        0x4c01 => {
            return loop_clr_fd(lo);
        }
        0x4c02 => {
            err = EPERM.wrapping_neg();
            if mode & BLK_OPEN_WRITE != 0 || unsafe { capable(CAP_SYS_ADMIN) } {
                err = loop_set_status_old(lo, argp as *const loop_info);
            }
        }
        0x4c03 => {
            return loop_get_status_old(lo, argp as *mut loop_info);
        }
        0x4c04 => {
            err = EPERM.wrapping_neg();
            if mode & BLK_OPEN_WRITE != 0 || unsafe { capable(CAP_SYS_ADMIN) } {
                err = loop_set_status64(lo, argp as *const loop_info64);
            }
        }
        0x4c05 => {
            return loop_get_status64(lo, argp as *mut loop_info64);
        }
        0x4c09 => {
            if mode & BLK_OPEN_WRITE == 0 && !unsafe { capable(CAP_SYS_ADMIN) } {
                return EPERM.wrapping_neg();
            }
            return loop_set_block_size(lo, mode, bdev, arg);
        }
        0x4c07 | 0x4c08 => {
            if mode & BLK_OPEN_WRITE == 0 && !unsafe { capable(CAP_SYS_ADMIN) } {
                return EPERM.wrapping_neg();
            }
            err = lo_simple_ioctl(lo, cmd, arg);
        }
        _ => {
            err = lo_simple_ioctl(lo, cmd, arg);
        }
    }
    err
}

#[repr(C)]
#[derive(Clone, Copy)]
struct compat_loop_info {
    /// ioctl r/o
    lo_number: i32,
    /// ioctl r/o
    lo_device: u16,
    /// ioctl r/o
    lo_inode: u32,
    /// ioctl r/o
    lo_rdevice: u16,
    lo_offset: i32,
    /// obsolete, ignored
    lo_encrypt_type: i32,
    /// ioctl w/o
    lo_encrypt_key_size: i32,
    /// ioctl r/o
    lo_flags: i32,
    lo_name: [u8; 64],
    /// ioctl w/o
    lo_encrypt_key: [u8; 32],
    lo_init: [u32; 2],
    reserved: [u8; 4],
}

impl compat_loop_info {
    const ZERO: Self = Self {
        lo_number: 0i32,
        lo_device: 0u16,
        lo_inode: 0u32,
        lo_rdevice: 0u16,
        lo_offset: 0i32,
        lo_encrypt_type: 0i32,
        lo_encrypt_key_size: 0i32,
        lo_flags: 0i32,
        lo_name: [0u8; 64],
        lo_encrypt_key: [0u8; 32],
        lo_init: [0u32; 2],
        reserved: [0u8; 4],
    };
}

/// Transfer 32-bit compatibility structure in userspace to 64-bit loop info
/// - noinlined to reduce stack space usage in main part of driver
#[inline(never)]
fn loop_info64_from_compat(
    arg: *const compat_loop_info,
    info64: *mut loop_info64,
) -> i32 {
    let mut info: compat_loop_info = compat_loop_info::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 140usize) };
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(info) as *mut (),
        arg as *const (),
        core::mem::size_of::<compat_loop_info>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    unsafe {
        memset(info64 as *mut (), 0i32, core::mem::size_of::<loop_info64>() as u64)
    };
    unsafe {
        (*info64).lo_number = info.lo_number as u32;
        (*info64).lo_device = info.lo_device as u64;
        (*info64).lo_inode = info.lo_inode as u64;
        (*info64).lo_rdevice = info.lo_rdevice as u64;
        (*info64).lo_offset = info.lo_offset as u64;
        (*info64).lo_sizelimit = 0;
        (*info64).lo_flags = info.lo_flags as u32;
    }
    unsafe {
        memcpy(
            (*info64).lo_file_name.as_mut_ptr() as *mut (),
            info.lo_name.as_mut_ptr() as *const (),
            LO_NAME_SIZE as u64,
        )
    };
    0
}

/// Transfer 64-bit loop info to 32-bit compatibility structure in userspace
/// - noinlined to reduce stack space usage in main part of driver
#[inline(never)]
fn loop_info64_to_compat(info64: *const loop_info64, arg: *mut compat_loop_info) -> i32 {
    let mut info: compat_loop_info = compat_loop_info::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 140usize) };
    }
    unsafe {
        memset(
            core::ptr::addr_of_mut!(info) as *mut (),
            0i32,
            core::mem::size_of::<compat_loop_info>() as u64,
        )
    };
    info.lo_number = unsafe { (*info64).lo_number as i32 };
    info.lo_device = unsafe { (*info64).lo_device as u16 };
    info.lo_inode = unsafe { (*info64).lo_inode as u32 };
    info.lo_rdevice = unsafe { (*info64).lo_rdevice as u16 };
    info.lo_offset = unsafe { (*info64).lo_offset as i32 };
    info.lo_flags = unsafe { (*info64).lo_flags as i32 };
    unsafe {
        memcpy(
            info.lo_name.as_mut_ptr() as *mut (),
            (*info64).lo_file_name.as_ptr() as *const (),
            LO_NAME_SIZE as u64,
        )
    };
    // error in case values were truncated
    if (info.lo_device as u64) != unsafe { (*info64).lo_device }
        || (info.lo_rdevice as u64) != unsafe { (*info64).lo_rdevice }
        || (info.lo_inode as u64) != unsafe { (*info64).lo_inode }
        || (info.lo_offset as u64) != unsafe { (*info64).lo_offset } {
        return EOVERFLOW.wrapping_neg();
    }
    if copy_to_user(
        arg as *mut (),
        core::ptr::addr_of_mut!(info) as *const (),
        core::mem::size_of::<compat_loop_info>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn loop_set_status_compat(lo: *mut loop_device, arg: *const compat_loop_info) -> i32 {
    let mut info64: loop_info64 = loop_info64::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info64) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 232usize) };
    }
    let mut ret: i32 = 0;
    ret = loop_info64_from_compat(arg, core::ptr::addr_of_mut!(info64));
    if ret < 0 {
        return ret;
    }
    loop_set_status(lo, core::ptr::addr_of_mut!(info64) as *const loop_info64)
}

fn loop_get_status_compat(lo: *mut loop_device, arg: *mut compat_loop_info) -> i32 {
    let mut info64: loop_info64 = loop_info64::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info64) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 232usize) };
    }
    let mut err: i32 = 0;
    if ::slate_support::opaque_is_null(arg) {
        return EINVAL.wrapping_neg();
    }
    err = loop_get_status(lo, core::ptr::addr_of_mut!(info64));
    if err == 0 {
        err = loop_info64_to_compat(
            core::ptr::addr_of_mut!(info64) as *const loop_info64,
            arg,
        );
    }
    err
}

#[unsafe(link_section = ".text.slate_distinct.loop.lo_compat_ioctl")]
extern "C" fn lo_compat_ioctl(
    bdev: *mut block_device,
    mode: u32,
    cmd: u32,
    mut arg: u64,
) -> i32 {
    let lo: *mut loop_device = unsafe {
        (*(*bdev).bd_disk).private_data as *mut loop_device
    };
    let mut err: i32 = 0;
    match cmd {
        0x4c02 => {
            err = loop_set_status_compat(lo, arg as *const compat_loop_info);
        }
        0x4c03 => {
            err = loop_get_status_compat(lo, arg as *mut compat_loop_info);
        }
        0x4c01 | 0x4c04 | 0x4c05 | 0x4c07 | 0x4c0a => {
            arg = compat_ptr(arg as u32) as u64;
            err = lo_ioctl(bdev, mode, cmd, arg);
        }
        0x4c00 | 0x4c06 | 0x4c08 | 0x4c09 => {
            err = lo_ioctl(bdev, mode, cmd, arg);
        }
        _ => {
            err = ENOIOCTLCMD.wrapping_neg();
        }
    }
    err
}

#[unsafe(link_section = ".text.slate_distinct.loop.lo_open")]
extern "C" fn lo_open(disk: *mut gendisk, mode: u32) -> i32 {
    let lo: *mut loop_device = unsafe { (*disk).private_data as *mut loop_device };
    let mut err: i32 = 0;
    err = unsafe { mutex_lock_killable(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if err != 0 {
        return err;
    }
    if (unsafe { (*lo).lo_state }) == (Lo_deleting as i32)
        || (unsafe { (*lo).lo_state }) == (Lo_rundown as i32) {
        err = ENXIO.wrapping_neg();
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    err
}

#[unsafe(link_section = ".text.slate_distinct.loop.lo_release")]
extern "C" fn lo_release(disk: *mut gendisk) {
    let lo: *mut loop_device = unsafe { (*disk).private_data as *mut loop_device };
    let mut need_clear: bool = false;
    if disk_openers(disk) > 0 {
        return;
    }
    // Clear the backing device information if this is the last close of
    // a device that's been marked for auto clear, or on which LOOP_CLR_FD
    // has been called.
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if (unsafe { (*lo).lo_state }) == (Lo_bound as i32)
        && (unsafe { (*lo).lo_flags }) & (LO_FLAGS_AUTOCLEAR as i32) != 0 {
        if !(__native_word__11!()
            || ((const { core::mem::size_of::<i32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_668() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__3!((*lo).lo_state, Lo_rundown as i32);
        }
    }
    need_clear = (unsafe { (*lo).lo_state }) == (Lo_rundown as i32);
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if need_clear {
        __loop_clr_fd(lo);
    }
}

#[unsafe(link_section = ".text.slate_distinct.loop.lo_free_disk")]
extern "C" fn lo_free_disk(disk: *mut gendisk) {
    let lo: *mut loop_device = unsafe { (*disk).private_data as *mut loop_device };
    if !::slate_support::opaque_is_null(unsafe { (*lo).workqueue }) {
        unsafe { destroy_workqueue((*lo).workqueue) };
    }
    loop_free_idle_workers(lo, true);
    unsafe { timer_shutdown_sync(core::ptr::addr_of_mut!((*lo).timer)) };
    mutex_destroy(unsafe { core::ptr::addr_of_mut!((*lo).lo_mutex) });
    unsafe { kfree(lo as *const ()) };
}

static lo_fops: __SlateConst<block_device_operations> = __SlateConst(
    block_device_operations {
        open: Some(lo_open),
        release: Some(lo_release),
        ioctl: Some(lo_ioctl),
        compat_ioctl: Some(lo_compat_ioctl),
        free_disk: Some(lo_free_disk),
        owner: core::ptr::null_mut::<module>(),
        ..block_device_operations::ZERO
    },
);

// And now the modules code and kernel interface.
/// If max_loop is specified, create that many devices upfront.
/// This also becomes a hard limit. If max_loop is not specified,
/// the default isn't a hard limit (as before commit 85c50197716c
/// changed the default value from 0 for max_loop=0 reasons), just
/// create CONFIG_BLK_DEV_LOOP_MIN_COUNT loop devices at module
/// init time. Loop devices can be requested on-demand with the
/// /dev/loop-control interface, or be instantiated by accessing
/// a 'dead' device node.
static mut max_loop: i32 = 8;

static mut max_loop_specified: bool = unsafe { core::mem::zeroed() };

#[unsafe(link_section = ".text.slate_distinct.loop.max_loop_param_set_int")]
extern "C" fn max_loop_param_set_int(val: *const u8, kp: *const kernel_param) -> i32 {
    let mut ret: i32 = 0;
    ret = unsafe { param_set_int(val, kp) };
    if ret < 0 {
        return ret;
    }
    unsafe {
        max_loop_specified = true;
    }
    0
}

static max_loop_param_ops: __SlateConst<kernel_param_ops> = __SlateConst(
    {
        let mut __t0: kernel_param_ops = unsafe { core::mem::zeroed() };
        __t0.set = Some(max_loop_param_set_int);
        __t0.get = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut u8, *const kernel_param) -> i32>>(
                param_get_int as *const (),
            )
        };
        __t0
    },
);

static __param_str_max_loop: [u8; 14] = *b"loop.max_loop\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_max_loop: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_max_loop) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(max_loop_param_ops.0);
        __t0.perm = (core::mem::size_of::<__SlateRecord_loop_c_1838>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1838_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1838_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1838_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1838_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1838_6>() as i32)
            .wrapping_add(0o444i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(max_loop) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_669: [u8; 50] = *b"loop.parm=max_loop:Maximum number of loop devices\0";

fn __check_max_part() -> *mut i32 {
    core::ptr::addr_of_mut!(max_part)
}

static __param_str_max_part: [u8; 14] = *b"loop.max_part\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_max_part: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_max_part) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_int);
        __t0.perm = (core::mem::size_of::<__SlateRecord_loop_c_1845>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1845_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1845_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1845_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1845_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1845_6>() as i32)
            .wrapping_add(0o444i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(max_part) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_670: [u8; 27] = *b"loop.parmtype=max_part:int\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_671: [u8; 64] = *b"loop.parm=max_part:Maximum number of partitions per loop device\0";

static mut hw_queue_depth: i32 = 128;

#[unsafe(link_section = ".text.slate_distinct.loop.loop_set_hw_queue_depth")]
extern "C" fn loop_set_hw_queue_depth(s: *const u8, p: *const kernel_param) -> i32 {
    let mut qd: i32 = 0;
    let mut ret: i32 = 0;
    ret = unsafe { kstrtoint(s, 0u32, core::ptr::addr_of_mut!(qd)) };
    if ret < 0 {
        return ret;
    }
    if qd < 1 {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        hw_queue_depth = qd;
    }
    0
}

static loop_hw_qdepth_param_ops: __SlateConst<kernel_param_ops> = __SlateConst(
    {
        let mut __t0: kernel_param_ops = unsafe { core::mem::zeroed() };
        __t0.set = Some(loop_set_hw_queue_depth);
        __t0.get = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut u8, *const kernel_param) -> i32>>(
                param_get_int as *const (),
            )
        };
        __t0
    },
);

static __param_str_hw_queue_depth: __SlateAlign16<[u8; 20]> = __SlateAlign16(
    *b"loop.hw_queue_depth\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_hw_queue_depth: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_hw_queue_depth.0) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(loop_hw_qdepth_param_ops.0);
        __t0.perm = (core::mem::size_of::<__SlateRecord_loop_c_1868>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1868_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1868_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1868_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1868_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_loop_c_1868_6>() as i32)
            .wrapping_add(0o444i32) as u16;
        __t0.level = 6i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(hw_queue_depth) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_672: [u8; 75] = *b"loop.parm=hw_queue_depth:Queue depth for each hardware queue. Default: 128\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_673: [u8; 41] = *b"loop.description=Loopback device support\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_674: [u8; 29] = *b"loop.file=drivers/block/loop\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_675: [u8; 17] = *b"loop.license=GPL\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_676: [u8; 27] = *b"loop.alias=block-major-7-*\0";

#[unsafe(link_section = ".text.slate_distinct.loop.loop_queue_rq")]
extern "C" fn loop_queue_rq(
    hctx: *mut blk_mq_hw_ctx,
    bd: *const blk_mq_queue_data,
) -> u8 {
    let rq: *mut request = unsafe { (*bd).rq };
    let cmd: *mut loop_cmd = blk_mq_rq_to_pdu(rq) as *mut loop_cmd;
    let lo: *mut loop_device = unsafe { (*(*rq).q).queuedata as *mut loop_device };
    unsafe { blk_mq_start_request(rq) };
    let mut __v0: i32;
    __kcsan_disable_current();
    let mut __v1: i32;
    if !(__native_word__11!()
        || ((const { core::mem::size_of::<i32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_677() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of_mut!((*lo).lo_state) as *const i32)
    };
    let __v: i32 = __v1;
    __kcsan_enable_current();
    __v0 = __v;
    if __v0 != (Lo_bound as i32) {
        return BLK_STS_IOERR;
    }
    match req_op(rq as *const request) {
        REQ_OP_FLUSH | REQ_OP_DISCARD | REQ_OP_WRITE_ZEROES => {
            unsafe {
                (*cmd).use_aio = false;
            }
        }
        _ => {
            unsafe {
                (*cmd).use_aio = (*lo).lo_flags & (LO_FLAGS_DIRECT_IO as i32) != 0;
            }
        }
    }
    // always use the first bio's css
    unsafe {
        (*cmd).blkcg_css = core::ptr::null_mut::<cgroup_subsys_state>();
        (*cmd).memcg_css = core::ptr::null_mut::<cgroup_subsys_state>();
    }
    if !::slate_support::opaque_is_null(unsafe { (*rq).bio }) {
        unsafe {
            (*cmd).blkcg_css = bio_blkcg_css((*rq).bio);
        }
    }
    loop_queue_work(lo, cmd);
    BLK_STS_OK as u8
}

fn loop_handle_cmd(cmd: *mut loop_cmd) {
    let cmd_blkcg_css: *mut cgroup_subsys_state = unsafe { (*cmd).blkcg_css };
    let cmd_memcg_css: *mut cgroup_subsys_state = unsafe { (*cmd).memcg_css };
    let rq: *mut request = blk_mq_rq_from_pdu(cmd as *mut ());
    let write: bool = op_is_write(req_op(rq as *const request));
    let lo: *mut loop_device = unsafe { (*(*rq).q).queuedata as *mut loop_device };
    let mut ret: i32 = 0;
    let mut old_memcg: *mut mem_cgroup = core::ptr::null_mut::<mem_cgroup>();
    if write && (unsafe { (*lo).lo_flags }) & (LO_FLAGS_READ_ONLY as i32) != 0 {
        ret = EIO.wrapping_neg();
    } else {
        // We can block in this context, so ignore REQ_NOWAIT.
        if (unsafe { (*rq).cmd_flags }) & REQ_NOWAIT!() != 0 {
            unsafe {
                (*rq).cmd_flags &= !REQ_NOWAIT!();
            }
        }
        if !::slate_support::opaque_is_null(cmd_blkcg_css) {
            unsafe { kthread_associate_blkcg(cmd_blkcg_css) };
        }
        if !::slate_support::opaque_is_null(cmd_memcg_css) {
            old_memcg = set_active_memcg(mem_cgroup_from_css(cmd_memcg_css));
        }
        // do_req_filebacked() may call blk_mq_complete_request() synchronously
        // or asynchronously if using aio. Hence, do not touch 'cmd' after
        // do_req_filebacked() has returned unless we are sure that 'cmd' has
        // not yet been completed.
        ret = do_req_filebacked(lo, rq);
        if !::slate_support::opaque_is_null(cmd_blkcg_css) {
            unsafe {
                kthread_associate_blkcg(core::ptr::null_mut::<cgroup_subsys_state>())
            };
        }
        if !::slate_support::opaque_is_null(cmd_memcg_css) {
            set_active_memcg(old_memcg);
            css_put(cmd_memcg_css);
        }
    }
    if ret != EIOCBQUEUED.wrapping_neg() {
        if ret == EOPNOTSUPP.wrapping_neg() {
            unsafe {
                (*cmd).ret = ret as i64;
            }
        } else {
            unsafe {
                (*cmd).ret = (if ret != 0 { EIO.wrapping_neg() } else { 0i32 }) as i64;
            }
        }
        if likely!(!blk_should_fake_timeout(unsafe { (*rq).q })) != 0 {
            unsafe { blk_mq_complete_request(rq) };
        }
    } // complete non-aio request
}

fn loop_process_work(
    worker: *mut loop_worker,
    cmd_list: *mut list_head,
    lo: *mut loop_device,
) {
    let orig_flags: i32 = unsafe { (*get_current()).flags as i32 };
    let mut cmd: *mut loop_cmd = core::ptr::null_mut();
    let __v0: *mut task_struct = get_current();
    unsafe {
        (*__v0).flags |= (PF_LOCAL_THROTTLE | PF_MEMALLOC_NOIO) as u32;
    }
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_work_lock) });
    while list_empty(cmd_list as *const list_head) == 0 {
        cmd = unsafe { container_of__69!((*cmd_list).next, loop_cmd) };
        list_del(unsafe { (*cmd_list).next });
        spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_work_lock) });
        loop_handle_cmd(cmd);
        cond_resched__5!();
        spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_work_lock) });
    }
    // We only add to the idle list if there are no pending cmds
    // *and* the worker will not run again which ensures that it
    // is safe to free any worker on the idle list
    if !::slate_support::opaque_is_null(worker)
        && (unsafe { work_pending!(core::ptr::addr_of_mut!((*worker).work)) }) == 0 {
        unsafe {
            (*worker).last_ran_at = core::ptr::read_volatile(
                core::ptr::addr_of!(jiffies),
            );
        }
        unsafe {
            list_add_tail(
                core::ptr::addr_of_mut!((*worker).idle_list),
                core::ptr::addr_of_mut!((*lo).idle_worker_list),
            )
        };
        loop_set_timer(lo);
    }
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*lo).lo_work_lock) });
    unsafe {
        (*get_current()).flags = orig_flags as u32;
    }
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_workfn")]
extern "C" fn loop_workfn(work: *mut work_struct) {
    let worker: *mut loop_worker = container_of__15!(work, loop_worker);
    unsafe {
        loop_process_work(
            worker,
            core::ptr::addr_of_mut!((*worker).cmd_list),
            (*worker).lo,
        )
    };
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_rootcg_workfn")]
extern "C" fn loop_rootcg_workfn(work: *mut work_struct) {
    let lo: *mut loop_device = container_of__37!(work, loop_device);
    loop_process_work(
        core::ptr::null_mut::<loop_worker>(),
        unsafe { core::ptr::addr_of_mut!((*lo).rootcg_cmd_list) },
        lo,
    );
}

static loop_mq_ops: __SlateConst<blk_mq_ops> = __SlateConst(
    blk_mq_ops {
        queue_rq: Some(loop_queue_rq),
        complete: Some(lo_complete_rq),
        ..blk_mq_ops::ZERO
    },
);

fn loop_add(mut i: i32) -> i32 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: rb_root = unsafe { core::mem::zeroed() };
    let mut __slate_compound_7: spinlock = unsafe { core::mem::zeroed() };
    let mut __slate_compound_8: spinlock = unsafe { core::mem::zeroed() };
    let mut __slate_compound_9: __SlateRecord_types_h_195 = unsafe {
        core::mem::zeroed()
    };
    let mut lim: queue_limits = {
        let mut __t0: queue_limits = unsafe { core::mem::zeroed() };
        __t0.max_hw_sectors = 2560u32;
        __t0
    }; // Random number picked from the historic block max_sectors cap.
    let mut lo: *mut loop_device = core::ptr::null_mut();
    let mut disk: *mut gendisk = core::ptr::null_mut();
    let mut err: i32 = 0;
    err = ENOMEM.wrapping_neg();
    let mut __v0: *mut loop_device;
    let __obj_size: u64 = size_mul(core::mem::size_of::<loop_device>() as u64, 1u64);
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
    __v0 = __v1 as *mut loop_device;
    lo = __v0;
    if !::slate_support::opaque_is_null(lo) {
        unsafe {
            (*lo).worker_tree = *{
                __slate_compound_5 = rb_root {
                    rb_node: core::ptr::null_mut::<rb_node>(),
                };
                core::ptr::addr_of_mut!(__slate_compound_5)
            };
        }
        INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*lo).idle_worker_list) });
        unsafe {
            timer_setup!(
                core::ptr::addr_of_mut!((*lo).timer),
                Some(loop_free_idle_workers_timer),
                TIMER_DEFERRABLE
            );
        }
        if !(__native_word__11!()
            || ((const { core::mem::size_of::<i32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_678() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__3!((*lo).lo_state, Lo_unbound as i32);
        }
        err = unsafe { mutex_lock_killable(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
        if err == 0 {
            // allocate id, if @id >= 0, we're requesting that specific id
            if i >= 0 {
                err = unsafe {
                    idr_alloc(
                        core::ptr::addr_of_mut!(loop_index_idr),
                        lo as *mut (),
                        i,
                        i.wrapping_add(1),
                        GFP_KERNEL!(),
                    )
                };
                if err == ENOSPC.wrapping_neg() {
                    err = EEXIST.wrapping_neg();
                }
            } else {
                err = unsafe {
                    idr_alloc(
                        core::ptr::addr_of_mut!(loop_index_idr),
                        lo as *mut (),
                        0i32,
                        0i32,
                        GFP_KERNEL!(),
                    )
                };
            }
            unsafe { mutex_unlock(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
            if err >= 0 {
                i = err;
                unsafe {
                    (*lo).tag_set.ops = core::ptr::addr_of!(loop_mq_ops.0);
                    (*lo).tag_set.nr_hw_queues = 1;
                    (*lo).tag_set.queue_depth = hw_queue_depth as u32;
                    (*lo).tag_set.numa_node = NUMA_NO_NODE!();
                    (*lo).tag_set.cmd_size = core::mem::size_of::<loop_cmd>() as u32;
                    (*lo).tag_set.flags = ((BLK_MQ_F_STACKING as i32)
                        | (BLK_MQ_F_NO_SCHED_BY_DEFAULT as i32)) as u32;
                    (*lo).tag_set.driver_data = lo as *mut ();
                }
                err = unsafe {
                    blk_mq_alloc_tag_set(core::ptr::addr_of_mut!((*lo).tag_set))
                };
                if err == 0 {
                    let mut __v6: *mut gendisk;
                    __v6 = unsafe {
                        __blk_mq_alloc_disk(
                            core::ptr::addr_of_mut!((*lo).tag_set),
                            core::ptr::addr_of_mut!(lim),
                            lo as *mut (),
                            core::ptr::addr_of_mut!(__key__2073),
                        )
                    };
                    unsafe {
                        (*lo).lo_disk = __v6;
                    }
                    disk = __v6;
                    if IS_ERR(disk as *const ()) {
                        err = PTR_ERR(disk as *const ()) as i32;
                    } else {
                        unsafe {
                            (*lo).lo_queue = (*(*lo).lo_disk).queue;
                        }
                        // Disable partition scanning by default. The in-kernel partition
                        // scanning can be requested individually per-device during its
                        // setup. Userspace can always add and remove partitions from all
                        // devices. The needed partition minors are allocated from the
                        // extended minor space, the main loop device numbers will continue
                        // to match the loop minors, regardless of the number of partitions
                        // used.
                        //
                        // If max_part is given, partition scanning is globally enabled for
                        // all loop devices. The minors for the main loop devices will be
                        // multiples of max_part.
                        //
                        // Note: Global-for-all-devices, set-only-at-init, read-only module
                        // parameteters like 'max_loop' and 'max_part' make things needlessly
                        // complicated, are too static, inflexible and may surprise
                        // userspace tools. Parameters like this in general should be avoided.
                        if (unsafe { part_shift }) == 0 {
                            set_bit(
                                GD_SUPPRESS_PART_SCAN as i64,
                                unsafe { core::ptr::addr_of_mut!((*disk).state) },
                            );
                        }
                        __mutex_init(
                            unsafe { core::ptr::addr_of_mut!((*lo).lo_mutex) },
                            c"&lo->lo_mutex".as_ptr() as *const u8,
                            core::ptr::addr_of_mut!(__key__2100),
                        );
                        unsafe {
                            (*lo).lo_number = i;
                        }
                        spinlock_check(
                            unsafe { core::ptr::addr_of_mut!((*lo).lo_lock) },
                        );
                        unsafe {
                            *core::ptr::addr_of_mut!((*lo).lo_lock) = *{
                                __slate_compound_7 = spinlock {
                                    __slate_anon_0: {
                                        let mut __t1: __SlateRecord_spinlock_types_h_18 = core::mem::zeroed();
                                        __t1.rlock = raw_spinlock {
                                            raw_lock: qspinlock {
                                                __slate_anon_0: {
                                                    let mut __t2: __SlateRecord_qspinlock_types_h_15 = core::mem::zeroed();
                                                    __t2.val = __SlateRecord_types_h_188 {
                                                        counter: 0,
                                                    };
                                                    __t2
                                                },
                                            },
                                        };
                                        __t1
                                    },
                                };
                                core::ptr::addr_of_mut!(__slate_compound_7)
                            };
                        }
                        spinlock_check(
                            unsafe { core::ptr::addr_of_mut!((*lo).lo_work_lock) },
                        );
                        unsafe {
                            *core::ptr::addr_of_mut!((*lo).lo_work_lock) = *{
                                __slate_compound_8 = spinlock {
                                    __slate_anon_0: {
                                        let mut __t3: __SlateRecord_spinlock_types_h_18 = core::mem::zeroed();
                                        __t3.rlock = raw_spinlock {
                                            raw_lock: qspinlock {
                                                __slate_anon_0: {
                                                    let mut __t4: __SlateRecord_qspinlock_types_h_15 = core::mem::zeroed();
                                                    __t4.val = __SlateRecord_types_h_188 {
                                                        counter: 0,
                                                    };
                                                    __t4
                                                },
                                            },
                                        };
                                        __t3
                                    },
                                };
                                core::ptr::addr_of_mut!(__slate_compound_8)
                            };
                        }
                        __init_work(
                            unsafe { core::ptr::addr_of_mut!((*lo).rootcg_work) },
                            0i32,
                        );
                        unsafe {
                            (*core::ptr::addr_of_mut!((*lo).rootcg_work)).data = *{
                                __slate_compound_9 = __SlateRecord_types_h_195 {
                                    counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32))
                                        .wrapping_sub(1) << (WORK_OFFQ_POOL_SHIFT as i32)) as i64,
                                };
                                core::ptr::addr_of_mut!(__slate_compound_9)
                            };
                        }
                        INIT_LIST_HEAD(
                            unsafe {
                                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*lo).rootcg_work)).entry)
                            },
                        );
                        unsafe {
                            (*core::ptr::addr_of_mut!((*lo).rootcg_work)).func = Some(
                                loop_rootcg_workfn,
                            );
                        }
                        INIT_LIST_HEAD(
                            unsafe { core::ptr::addr_of_mut!((*lo).rootcg_cmd_list) },
                        );
                        unsafe {
                            (*disk).major = LOOP_MAJOR;
                            (*disk).first_minor = i << part_shift;
                            (*disk).minors = 1i32 << part_shift;
                            (*disk).fops = core::ptr::addr_of!(lo_fops.0);
                            (*disk).private_data = lo as *mut ();
                            (*disk).queue = (*lo).lo_queue;
                            (*disk).events = DISK_EVENT_MEDIA_CHANGE as u16;
                            (*disk).event_flags = DISK_EVENT_FLAG_UEVENT as u16;
                        }
                        unsafe {
                            sprintf(
                                (*disk).disk_name.as_mut_ptr(),
                                c"loop%d".as_ptr() as *const u8,
                                i,
                            )
                        };
                        // Make this loop device reachable from pathname.
                        err = add_disk(disk);
                        if err == 0 {
                            // Show this loop device.
                            unsafe {
                                mutex_lock(core::ptr::addr_of_mut!(loop_ctl_mutex))
                            };
                            unsafe {
                                (*lo).idr_visible = true;
                            }
                            unsafe {
                                mutex_unlock(core::ptr::addr_of_mut!(loop_ctl_mutex))
                            };
                            return i;
                        }
                        unsafe { put_disk(disk) };
                    }
                    unsafe {
                        blk_mq_free_tag_set(core::ptr::addr_of_mut!((*lo).tag_set))
                    };
                }
                unsafe { mutex_lock(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
                unsafe { idr_remove(core::ptr::addr_of_mut!(loop_index_idr), i as u64) };
                unsafe { mutex_unlock(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
            }
        }
        unsafe { kfree(lo as *const ()) };
    }
    err
}

static mut __key__2073: lock_class_key = unsafe { core::mem::zeroed() };

static mut __key__2100: lock_class_key = lock_class_key::ZERO;

static mut __key__2104: lock_class_key = lock_class_key::ZERO;

fn loop_remove(lo: *mut loop_device) {
    // Make this loop device unreachable from pathname.
    unsafe { del_gendisk((*lo).lo_disk) };
    unsafe { blk_mq_free_tag_set(core::ptr::addr_of_mut!((*lo).tag_set)) };
    unsafe { mutex_lock(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
    unsafe {
        idr_remove(core::ptr::addr_of_mut!(loop_index_idr), (*lo).lo_number as u64)
    };
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
    unsafe { put_disk((*lo).lo_disk) };
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_probe")]
extern "C" fn loop_probe(dev: u32) {
    let idx: i32 = (MINOR!(dev) >> unsafe { part_shift }) as i32;
    if (unsafe { max_loop_specified }) && (unsafe { max_loop }) != 0
        && idx >= unsafe { max_loop } {
        return;
    }
    loop_add(idx);
}

fn loop_control_remove(idx: i32) -> i32 {
    let mut lo: *mut loop_device = core::ptr::null_mut();
    let mut ret: i32 = 0;
    if idx < 0 {
        let __ret_do_once: bool = true;
        let mut __v0: i64;
        let __ret_cond: bool = __ret_do_once;
        let mut __ret_once: bool = false;
        if unlikely!(__ret_cond) != 0 && unlikely!(!unsafe { __already_done }) != 0 {
            unsafe {
                __already_done = true;
            }
            __ret_once = true;
        }
        __v0 = __ret_once as i64;
        if __v0 != 0 {
            printk_index_wrap__2!(
                c"\x014deleting an unspecified loop device is not supported.\n".as_ptr()
                    as *mut u8
            );
        }
        __ret_do_once as i64;
        return EINVAL.wrapping_neg();
    }
    // Hide this loop device for serialization.
    ret = unsafe { mutex_lock_killable(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
    if ret != 0 {
        return ret;
    }
    lo = unsafe {
        idr_find(core::ptr::addr_of_mut!(loop_index_idr) as *const idr, idx as u64)
            as *mut loop_device
    };
    if ::slate_support::opaque_is_null(lo) || !unsafe { (*lo).idr_visible } {
        ret = ENODEV.wrapping_neg();
    } else {
        unsafe {
            (*lo).idr_visible = false;
        }
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
    if ret != 0 {
        return ret;
    }
    // Check whether this loop device can be removed.
    ret = unsafe { mutex_lock_killable(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
    if ret == 0 {
        if (unsafe { (*lo).lo_state }) != (Lo_unbound as i32)
            || disk_openers(unsafe { (*lo).lo_disk }) > 0 {
            unsafe { mutex_unlock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
            ret = EBUSY.wrapping_neg();
        } else {
            // Mark this loop device as no more bound, but not quite unbound yet
            if !(__native_word__11!()
                || ((const { core::mem::size_of::<i32>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_679() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            unsafe {
                __WRITE_ONCE__3!((*lo).lo_state, Lo_deleting as i32);
            }
            unsafe { mutex_unlock(core::ptr::addr_of_mut!((*lo).lo_mutex)) };
            loop_remove(lo);
            return 0;
        }
    }
    unsafe {
        mutex_lock(core::ptr::addr_of_mut!(loop_ctl_mutex))
    }; // Show this loop device again.
    unsafe {
        (*lo).idr_visible = true;
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
    ret
}

#[unsafe(link_section = ".data..once")]
static mut __already_done: bool = unsafe { core::mem::zeroed() };

fn loop_control_get_free(idx: i32) -> i32 {
    let mut lo: *mut loop_device = core::ptr::null_mut();
    let mut id: i32 = 0;
    let mut ret: i32 = 0;
    ret = unsafe { mutex_lock_killable(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
    if ret != 0 {
        return ret;
    }
    id = 0;
    loop {
        let __v3: *mut loop_device = unsafe {
            idr_get_next(
                core::ptr::addr_of_mut!(loop_index_idr),
                core::ptr::addr_of_mut!(id),
            ) as *mut loop_device
        };
        lo = __v3;
        if ::slate_support::opaque_is_null(__v3) {
            break;
        }
        // Hitting a race results in creating a new loop device
        // which is harmless.
        let __v0: bool = if unsafe { (*lo).idr_visible } {
            let mut __v1: i32;
            __kcsan_disable_current();
            let mut __v2: i32;
            if !(__native_word__11!()
                || ((const { core::mem::size_of::<i32>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_680() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v2 = unsafe {
                core::ptr::read_volatile(
                    core::ptr::addr_of_mut!((*lo).lo_state) as *const i32,
                )
            };
            let __v: i32 = __v2;
            __kcsan_enable_current();
            __v1 = __v;
            __v1 == (Lo_unbound as i32)
        } else {
            false
        };
        if __v0 {
            unsafe { mutex_unlock(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
            return id;
        }
        id = (id as u32).wrapping_add(1) as i32;
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(loop_ctl_mutex)) };
    loop_add(-1i32)
}

#[unsafe(link_section = ".text.slate_distinct.loop.loop_control_ioctl")]
extern "C" fn loop_control_ioctl(file: *mut file, cmd: u32, parm: u64) -> i64 {
    match cmd {
        0x4c80 => {
            return loop_add(parm as i32) as i64;
        }
        0x4c81 => {
            return loop_control_remove(parm as i32) as i64;
        }
        0x4c82 => {
            return loop_control_get_free(parm as i32) as i64;
        }
        _ => {
            return ENOSYS.wrapping_neg() as i64;
        }
    }
    unsafe { core::mem::zeroed() }
}

static loop_ctl_fops: __SlateConst<file_operations> = __SlateConst(
    {
        let mut __t0: file_operations = unsafe { core::mem::zeroed() };
        __t0.owner = core::ptr::null_mut::<module>();
        __t0.llseek = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut file, i64, i32) -> i64>>(
                noop_llseek as *const (),
            )
        };
        __t0.unlocked_ioctl = Some(loop_control_ioctl);
        __t0.compat_ioctl = Some(loop_control_ioctl);
        __t0.open = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut inode, *mut file) -> i32>>(
                nonseekable_open as *const (),
            )
        };
        __t0
    },
);

static mut loop_misc: miscdevice = {
    let mut __t0: miscdevice = unsafe { core::mem::zeroed() };
    __t0.minor = 237i32;
    __t0.name = c"loop-control".as_ptr() as *const u8;
    __t0.fops = core::ptr::addr_of!(loop_ctl_fops.0);
    __t0
};

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_681: [u8; 29] = *b"loop.alias=char-major-10-237\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_682: [u8; 32] = *b"loop.alias=devname:loop-control\0";

#[unsafe(link_section = ".init.text")]
extern "C" fn loop_init() -> i32 {
    let mut i: i32 = 0;
    let mut err: i32 = 0;
    unsafe {
        part_shift = 0;
    }
    if (unsafe { max_part }) > 0 {
        unsafe {
            part_shift = fls(max_part as u32);
        }
        // Adjust max_part according to part_shift as it is exported
        // to user space so that user can decide correct minor number
        // if [s]he want to create more devices.
        //
        // Note that -1 is required because partition 0 is reserved
        // for the whole disk.
        unsafe {
            max_part = (1u64 << part_shift).wrapping_sub(1) as i32;
        }
    }
    if 1u64 << unsafe { part_shift } > (DISK_MAX_PARTS as u64) {
        err = EINVAL.wrapping_neg();
    } else {
        if (unsafe { max_loop as u64 })
            > 1u64 << MINORBITS.wrapping_sub(unsafe { part_shift }) {
            err = EINVAL.wrapping_neg();
        } else {
            err = unsafe { misc_register(core::ptr::addr_of_mut!(loop_misc)) };
            if err >= 0 {
                if (unsafe {
                    __register_blkdev(
                        LOOP_MAJOR as u32,
                        c"loop".as_ptr() as *const u8,
                        Some(loop_probe),
                    )
                }) != 0 {
                    err = EIO.wrapping_neg();
                } else {
                    // pre-create number of devices given by config or max_loop
                    i = 0;
                    while i < unsafe { max_loop } {
                        loop_add(i);
                        i = i.wrapping_add(1);
                    }
                    printk__2!(c"\x016loop: module loaded\n".as_ptr() as *mut u8);
                    return 0;
                }
                unsafe { misc_deregister(core::ptr::addr_of_mut!(loop_misc)) };
            }
        }
    }
    err
}

#[unsafe(link_section = ".exit.text")]
extern "C" fn loop_exit() {
    let mut lo: *mut loop_device = core::ptr::null_mut();
    let mut id: i32 = 0;
    unsafe { unregister_blkdev(LOOP_MAJOR as u32, c"loop".as_ptr() as *const u8) };
    unsafe { misc_deregister(core::ptr::addr_of_mut!(loop_misc)) };
    // There is no need to use loop_ctl_mutex here, for nobody else can
    // access loop_index_idr when this module is unloading (unless forced
    // module unloading is requested). If this is not a clean unloading,
    // we have no means to avoid kernel crash.
    id = 0;
    loop {
        let __v0: *mut loop_device = unsafe {
            idr_get_next(
                core::ptr::addr_of_mut!(loop_index_idr),
                core::ptr::addr_of_mut!(id),
            ) as *mut loop_device
        };
        lo = __v0;
        if ::slate_support::opaque_is_null(__v0) {
            break;
        }
        loop_remove(lo);
        id = (id as u32).wrapping_add(1) as i32;
    }
    unsafe { idr_destroy(core::ptr::addr_of_mut!(loop_index_idr)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_loop_init_684: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(loop_init),
    )
};

#[unsafe(link_section = ".exitcall.exit")]
static mut __exitcall_loop_exit: Option<unsafe extern "C" fn()> = Some(loop_exit);

#[unsafe(link_section = ".init.text")]
extern "C" fn max_loop_setup(str: *mut u8) -> i32 {
    unsafe {
        max_loop = simple_strtol(
            str as *const u8,
            core::ptr::null_mut::<*mut u8>(),
            0u32,
        ) as i32;
        max_loop_specified = true;
    }
    1
}

#[unsafe(link_section = ".init.rodata")]
static __setup_str_max_loop_setup: [u8; 10] = *b"max_loop=\0";

#[used(compiler)]
#[unsafe(link_section = ".init.setup")]
static mut __setup_max_loop_setup: obs_kernel_param = {
    let mut __t0: obs_kernel_param = unsafe { core::mem::zeroed() };
    __t0.str = core::ptr::addr_of!(__setup_str_max_loop_setup) as *const u8;
    __t0.setup_func = Some(max_loop_setup);
    __t0.early = 0i32;
    __t0
};

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_check_copy_size_1: [u8; 1] = *b"\0";

static __slate_asm_string_check_copy_size_2: [u8; 55] = *b"/home/takashi/c-corpus/linux/include/linux/ucopysize.h\0";

static __slate_asm_string_do_req_filebacked_0: [u8; 1] = *b"\0";

static __slate_asm_string_do_req_filebacked_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/drivers/block/loop.c\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_loop_update_dio_0: [u8; 1] = *b"\0";

static __slate_asm_string_loop_update_dio_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/drivers/block/loop.c\0";
