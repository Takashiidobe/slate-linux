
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
//! SPDX-License-Identifier: GPL-2.0
//!
//! Copyright (C) 1991, 1992  Linus Torvalds
//! small_const_nbits(n) is true precisely when it is known at compile-time
//! that BITMAP_SIZE(n) is 1, i.e. 1 <= n <= BITS_PER_LONG. This allows
//! various bit/bitmap APIs to provide a fast inline implementation. Bitmaps
//! of size 0 are very rare, and a compile-time-known-size 0 is most likely
//! a sign of error. They will be handled correctly by the bit/bitmap APIs,
//! but using the out-of-line functions, so that the inline implementations
//! can unconditionally dereference the pointer(s).
//! __struct_group() - Create a mirrored named and anonyomous struct
//!
//! @TAG: The tag name for the named sub-struct (usually empty)
//! @NAME: The identifier name of the mirrored sub-struct
//! @ATTRS: Any struct attributes (usually empty)
//! @MEMBERS: The member declarations for the mirrored structs
//!
//! Used to create an anonymous union of two structs with identical layout
//! and size: one anonymous and one named. The former's members can be used
//! normally without sub-struct naming, and the latter can be used to
//! reason about the start, end, and size of the group of struct members.
//! The named struct can also be explicitly tagged for layer reuse (C only),
//! as well as both having struct attributes appended.
//! aligned_u64 should be used in defining kernel<->userspace ABIs to avoid
//! common 32/64-bit compat problems.
//! 64-bit values align to 4-byte boundaries on x86_32 (and possibly other
//! architectures) and to 8-byte boundaries on 64-bit architectures.  The new
//! aligned_64 type enforces 8-byte alignment so that structs containing
//! aligned_64 values have the same alignment on 32-bit and 64-bit architectures.
//! No conversions are necessary between 32-bit user-space and a 64-bit kernel.
//! These are the special 64-bit data types that are 8-byte aligned
//! See linux/instrumentation.h
//! Begin/end of an instrumentation safe region
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! warning conditions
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
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! issue num suppressed message on exit
//! strlen("ratelimit") + 1
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! label
//! array_index_mask_nospec() - generate a mask that is ~0UL when the
//! 	bounds check succeeds and 0 otherwise
//! @idx: array element index
//! @sz: number of elements in array
//!
//! Returns:
//!     0 - (@idx < @sz)
//! LIST_HEAD_INIT - initialize a &struct list_head's links to point to itself
//! @name: name of the list_head
//! ignore signal
//! bit-flags
//! This counts to 15. Any more, it will return 16th argument.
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
//! const_*() definitions provide good compile-time optimizations when
//! the passed arguments can be resolved at compile time.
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
//! The IDs of the various system clocks (for POSIX.1b interval timers):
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
//! Used to create numbers.
//!
//! NOTE: _IOW means userland is writing and kernel is reading. _IOR
//! means userland is reading and kernel is writing.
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
//! We handle most unaligned accesses in hardware.  On the other hand
//! unaligned DMA can be quite expensive on some Nehalem processors.
//!
//! Based on this we disable the IP header alignment in network drivers.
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
//! This function is needed by all SMP systems. It must _always_ be valid
//! from the initial startup.
//! New user namespace
//! These constants are defined in the MSan LLVM instrumentation pass.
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
//! Convenience macros for the sake of set_current_state:
//! Instruction opcode for WRMSRNS supported in binutils >= 2.40
//! Valid hint values for F_{GET,SET}_RW_HINT. 0 is "not set", or can be
//! used to clear any hints previously set.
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
//! Values for SRCU Tree srcu_data ->srcu_reader_flavor, but also used by rcutorture.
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
//! Helper macro to avoid gfp flags if they are the default one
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
//! Keep the same order as in fs/proc/proc_sysctl.c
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
//! Gives us 8 prio classes with 13-bits of data for each class
//! per-IO O_SYNC
//! Map CR to NL on input
//! Needed for POSIX tcsendbreak()
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
//! number of env pointers
//! Generate SD flag indexes
//! Resource type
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
//! The default fd array needs to be at least BITS_PER_LONG,
//! as this is the granularity returned by copy_fdset().
//! Must be a compile-time constant, so implement it as a macro
//! Bits set in the VMA until the stack is in its final location
//! These are specified by iBCS2
//! kunmap_local - Unmap a page mapped via kmap_local_page().
//! @__addr: An address within the page mapped
//!
//! @__addr can be any address within the mapped page.  Commonly it is the
//! address return from kmap_local_page(), but it can also include offsets.
//!
//! Unmapping should be done in the reverse order of the mapping.  See
//! kmap_local_page() for details.
//! See the comment in asm-generic/io.h about ioremap_np().
//! These macros should be used after a dma_map_sg call has been done
//! to get bus addresses of each of the SG entries and their lengths.
//! You should only work with the number of sg entries dma_map_sg
//! returns, or alternatively stop on the first sg_dma_len(sg) which
//! is 0.
//! DMA_ATTR_WRITE_COMBINE: Specifies that writes to the mapping may be
//! buffered to improve performance.
//! copy'n'paste compression ;)
//! Octets in one ethernet addr
//! MQPRIO
//! These macros are put here for binary compatibility with userspace apps that
//! make use of them. For kernel code and new userspace apps, use the TCA_ID_*
//! versions.
//! struct flow_keys_digest:
//!
//! This structure is used to hold a digest of the full flow keys. This is a
//! larger "hash" of a flow to allow definitively matching specific flows where
//! the 32 bit skb->hash is not large enough. The size is limited to 16 bytes so
//! that it can be used in CB of skb (see sch_choke for an example).
//! To someone else
//!  We overload the LSB of the struct page pointer to indicate whether it's
//! a page or net_iov.
//! Don't change this without changing skb_csum_unnecessary!
//! get ppp unit number
//! FIFO and shifting register empty
//! max nr of strings assigned to keys
//! serial lines start at 64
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
// Used by functions that use '__builtin_return_address'. These function
// don't want to be splited or made inline, which can make
// the '__builtin_return_address' get unexpected address.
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
// __DECLARE_FLEX_ARRAY() - Declare a flexible array usable in a union
//
// @TYPE: The type of each flexible array element
// @NAME: The name of the flexible array member
//
// In order to have a flexible array member in a union or alone in a
// struct, it needs to be wrapped in an anonymous struct with at least 1
// named member, but that member can be empty.
// struct_group() - Wrap a set of declarations in a mirrored struct
//
// @NAME: The identifier name of the mirrored sub-struct
// @MEMBERS: The member declarations for the mirrored structs
//
// Used to create an anonymous union of two structs with identical
// layout and size: one anonymous and one named. The former can be
// used normally without sub-struct naming, and the latter can be
// used to reason about the start, end, and size of the group of
// struct members.
// no tag
// no attrs
// struct_group_tagged() - Create a struct_group with a reusable tag
//
// @TAG: The tag name for the named sub-struct
// @NAME: The identifier name of the mirrored sub-struct
// @MEMBERS: The member declarations for the mirrored structs
//
// Used to create an anonymous union of two structs with identical
// layout and size: one anonymous and one named. The former can be
// used normally without sub-struct naming, and the latter can be
// used to reason about the start, end, and size of the group of
// struct members. Includes struct tag argument for the named copy,
// so the specified layout can be reused later.
// no attrs
// DECLARE_FLEX_ARRAY() - Declare a flexible array usable in a union
//
// @TYPE: The type of each flexible array element
// @NAME: The name of the flexible array member
//
// In order to have a flexible array member in a union or alone in a
// struct, it needs to be wrapped in an anonymous struct with at least 1
// named member, but that member can be empty.
// No such file or directory
// Argument list too long
// Text file busy
// No space left on device
// Memory page has hardware error
// restart by calling sys_restart_syscall
// Operation is not supported
// objtool annotation to ignore the alternatives and only consider the original
// instruction(s).
// This should be used to refer to an instruction that is considered
// terminating, like a noreturn CALL or UD2 when we know they are not -- eg
// WARN using UD2.
// Annotate a special section entry.  This emables livepatch module generation
// to find and extract individual special section entries as needed.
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
// reg := -EIO
// reg := -EIO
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
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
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
// disable sas during sighandling
// Concatenate two parameters, but allow them to be expanded beforehand.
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
// The following macros are non-atomic versions of their non-underscored
// counterparts.
// N 32-bit words worth of info
// N 32-bit bug flags
// "tsc" Time Stamp Counter
// "apic" Onboard APIC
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
// Check that the bitops prototypes are sane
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
// AUX clock support. AUXiliary clocks are dynamically configured by
// enabling a clock ID. These clock can be steered independently of the
// core timekeeper. The kernel can support up to 8 auxiliary clocks, but
// the actual limit depends on eventual architecture constraints vs. VDSO.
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
// min_t - return minimum of two values, using the specified type
// @type: data type to use
// @x: first value
// @y: second value
// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
// used to decode ioctl numbers..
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
// rescheduling necessary
// idle is polling for TIF_NEED_RESCHED
// re-arm the timer
// SCHED_ISO: reserved but not implemented yet
// For trivial one-depth nesting of a lock-class, the following
// global define can be used. (Subsystems with multiple levels
// of nesting should define their own lock-nesting subclasses.)
// Writer mask
// Remapping rwlock architecture specific functions to the corresponding
// queued rwlock functions.
// used to be O_SYNC, see below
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
// hlist_for_each_entry_rcu - iterate over rcu list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the hlist_node within the struct.
// @cond:	optional lockdep expression if called from non-RCU protection.
//
// This list-traversal primitive may safely run concurrently with
// the _rcu list-mutation primitives such as hlist_add_head_rcu()
// as long as the traversal is guarded by rcu_read_lock().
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
// c_oflag bits
// Perform output processing
// tcflush() QUEUE_SELECTOR argument and TCFLSH use these
// Discard data received but not yet read
// Discard all pending data
// BSD compatibility
// Return the session ID of FD
// Get primary device node of /dev/console
// SYS5 TCGETX compatibility
// Get exclusive mode state
// Safely open the slave
// Get line status register
// wait for a change on serial input line(s)
// read serial port inline interrupt counts
// Set the IDR flag and the IDR_FREE tag
// Generate SD flag bits
// Resource extended types
// No address assigned yet
// Implementation specific max size
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// We overload the LSB of the page pointer to indicate whether it's
// a valid sg entry, or whether it points to the start of a new scatterlist.
// Those low bits are there for everyone! (thanks mason :-)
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
// If one device supports one of these features, then enable them
// for all in netdev_increment_features.
// If one device doesn't support one of these features, then disable it
// for all in netdev_increment_features.
// obsoleted, can be reused
// XXX: How to extract netmem_desc from page must be changed, once
// netmem_desc no longer overlays on page and will be allocated through
// slab.
// Maximum value in skb->csum_level
// Set skb_shinfo(skb)->gso_size to this in case you want skb_segment to
// segment using its current segmentation instead.
// DOC: dataref and headerless skbs
//
// Transport layers send out clones of payload skbs they hold for
// retransmissions. To allow lower layers of the stack to prepend their headers
// we split &skb_shared_info.dataref into two halves.
// The lower 16 bits count the overall number of references.
// The higher 16 bits indicate how many of the references are payload-only.
// skb_header_cloned() checks if skb is allowed to add / write the headers.
//
// The creator of the skb (e.g. TCP) marks its skb as &sk_buff.nohdr
// (via __skb_header_release()). Any clone created from marked skb will get
// &sk_buff.hdr_len populated with the available headroom.
// If there's the only clone in existence it's able to modify the headroom
// at will. The sequence of calls inside the transport layer is::
//
//  <alloc skb>
//  skb_reserve()
//  __skb_header_release()
//  skb_clone()
//  // send the clone down the stack
//
// This is not a very generic construct and it depends on the transport layers
// doing the right thing. In practice there's usually only one payload-only skb.
// Having multiple payload-only skbs with different lengths of hdr_len is not
// possible. The payload-only skbs should never leave their owner.
// skb might have a dst pointer attached, refcounted or not.
// _skb_refdst low order bit is set if refcount was _not_ taken
// Internal
// For small packets <= CHECKSUM_BREAK perform checksum complete directly
// in checksum_init.
// get ppp channel number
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
macro_rules! ARRAY_SIZE {
    () => {
        ((core::mem::size_of::<[*mut console; 16]>() as u64)
                / (core::mem::size_of::<*mut console>() as u64))
            .wrapping_add(__must_be_array__15!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__13 {
    () => {
        ((core::mem::size_of::<[ctl_table; 2]>() as u64)
                / (core::mem::size_of::<ctl_table>() as u64))
            .wrapping_add(__must_be_array__21!() as u64)
    };
}

const ASYNC_DEPRECATED: u32 = 1u32 << 3i32 | 1u32 << 8i32 | 1u32 << 9i32 | 1u32 << 10i32
    | 1u32 << 15i32;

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

const CAP_SYS_ADMIN: i32 = 21i32;

const DELAY_CONST_MAX: i32 = 20000i32;

const EAGAIN: i32 = 11i32;

const EBADF: i32 = 9i32;

const EBUSY: i32 = 16i32;

const EFAULT: i32 = 14i32;

const EINTR: i32 = 4i32;

const EINVAL: i32 = 22i32;

const EIO: i32 = 5i32;

const ENODEV: i32 = 19i32;

const ENOIOCTLCMD: i32 = 515i32;

const ENOMEM: i32 = 12i32;

const ENOTTY: i32 = 25i32;

const ENXIO: i32 = 6i32;

const EOPNOTSUPP: i32 = 95i32;

const EOVERFLOW: i32 = 75i32;

const EPERM: i32 = 1i32;

const EPOLLERR: u32 = 0x00000008i32 as u32;

const EPOLLHUP: u32 = 0x00000010i32 as u32;

const EPOLLIN: u32 = 0x00000001i32 as u32;

const EPOLLOUT: u32 = 0x00000004i32 as u32;

const EPOLLRDNORM: u32 = 0x00000040i32 as u32;

const EPOLLWRNORM: u32 = 0x00000100i32 as u32;

const ERESTARTSYS: i32 = 512i32;

const FMODE_CAN_WRITE: u32 = (1i32 << 18i32) as u32;

const FMODE_WRITE: u32 = (1i32 << 1i32) as u32;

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

/// Maximum size for which we actually use a slab cache
macro_rules! KMALLOC_MAX_CACHE_SIZE {
    () => {
        1u64 << 12i32.wrapping_add(1i32)
    };
}

const KMALLOC_MIN_SIZE: i32 = 1i32 << 3i32;

const KMALLOC_SHIFT_LOW: i32 = 3i32;

macro_rules! MAJOR {
    ($dev:expr) => {
        (($dev) >> 20i32) as u32
    };
}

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

const MAX_SCHEDULE_TIMEOUT: i64 = (!0u64 >> 1i32) as i64;

macro_rules! MINOR {
    ($dev:expr) => {
        (($dev) & (1u32 << 20i32).wrapping_sub(1)) as u32
    };
}

macro_rules! MKDEV {
    ($ma:expr, $mi:expr) => {
        ($ma) << 20i32 | $mi
    };
}

const MSEC_PER_SEC: i64 = 1000i64;

macro_rules! NDELAY_CONST_MULT {
    () => {
        ((1u64 << 32i32).wrapping_add(1000000000).wrapping_sub(1) / 1000000000) as u64
    };
}

const O_NDELAY: i32 = 1i32 << 11i32;

const O_NOCTTY: i32 = 1i32 << 8i32;

const O_NONBLOCK: i32 = 1i32 << 11i32;

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

macro_rules! RELOC_HIDE {
    ($ptr:expr, $off:expr) => {
        (($ptr) as u64).wrapping_add(($off) as u64) as *mut ()
    };
}

const SIGKILL: i32 = 9i32;

const SIGWINCH: i32 = 28i32;

const SIZE_MAX: u64 = !(0i32 as u64);

const TIF_NOTIFY_SIGNAL: i32 = 2i32;

const TIF_SIGPENDING: i32 = 1i32;

const TIOCCBRK: i32 = 0x5428i32;

const TIOCM_DTR: i32 = 0x002i32;

const TIOCM_LOOP: i32 = 0x8000i32;

const TIOCM_OUT1: i32 = 0x2000i32;

const TIOCM_OUT2: i32 = 0x4000i32;

const TIOCM_RTS: i32 = 0x004i32;

const TIOCSPGRP: i32 = 0x5410i32;

const TTYAUX_MAJOR: i32 = 5i32;

const TTY_MAJOR: i32 = 4i32;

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

macro_rules! __WRITE_ONCE__5 {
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

macro_rules! __WRITE_ONCE__4 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut i32, $val)
        };
    };
}

macro_rules! __WRITE_ONCE__3 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut u32,
                ($val) as u32,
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

macro_rules! ___wait_cond_timeout {
    ($condition:expr, $__ret:expr) => {
        {
            let mut __v: bool;
            let __cond: bool = $condition;
            if __cond && !(($__ret) != 0) {
                $__ret = 1i64;
            }
            __v = __cond || !(($__ret) != 0);
            __v
        }
    };
}

macro_rules! ___wait_is_interruptible {
    ($state:expr) => {
        !(1i32 != 0i32) || ($state) & (0x00000001 | 0x00000100) != 0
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

macro_rules! __chk_user_ptr {
    () => {
        0i32;
    };
}

macro_rules! __is_cond_ptr__2 {
    () => {
        unsafe { class_spinlock_irqsave_is_conditional }
    };
}

macro_rules! __is_cond_ptr__3 {
    () => {
        unsafe { class_mutex_is_conditional }
    };
}

macro_rules! __is_cond_ptr__10 {
    () => {
        unsafe { class_spinlock_is_conditional }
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

macro_rules! __must_be_array__15 {
    () => {
        core::mem::size_of::<__SlateRecord_tty_io_c_3575>() as i32
    };
}

macro_rules! __must_be_array__21 {
    () => {
        core::mem::size_of::<__SlateRecord_tty_io_c_3646>() as i32
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__3 {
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
macro_rules! __native_word__4 {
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

macro_rules! __ratelimit__3 {
    ($state:expr) => {
        unsafe { ___ratelimit($state, c"tty_init_dev".as_ptr() as *const u8) }
    };
}

macro_rules! __ratelimit__6 {
    ($state:expr) => {
        unsafe { ___ratelimit($state, c"tty_set_serial".as_ptr() as *const u8) }
    };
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

macro_rules! arch_atomic_fetch_sub {
    ($i:expr, $v:expr) => {
        arch_atomic_fetch_add($i.wrapping_neg(), $v)
    };
}

/// assign_bit - Assign value to a bit in memory
/// @nr: the bit to set
/// @addr: the address to start counting from
/// @value: the value to assign
macro_rules! assign_bit {
    ($nr:expr, $addr:expr, $value:expr) => {
        if $value {
            set_bit(($nr) as i64, ($addr) as *mut u64);
        } else {
            clear_bit(($nr) as i64, ($addr) as *mut u64);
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
macro_rules! bitop__2 {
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
            c"/home/takashi/c-corpus/linux/drivers/tty/tty_io.c".as_ptr() as *const u8,
            1026i32,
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
macro_rules! container_of__4 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__25!($type) as isize)) as *mut ())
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
macro_rules! container_of__11 {
    ($ptr:expr) => {
        {
            let mut __v: *mut console;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__21!() as isize)) as *mut ())
                    as *mut console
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
macro_rules! container_of__12 {
    ($ptr:expr) => {
        {
            let mut __v: *mut tty_driver;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__16!() as isize)) as *mut ())
                    as *mut tty_driver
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
                    .wrapping_offset(-(offsetof__9!($type) as isize)) as *mut ())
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
macro_rules! container_of__21 {
    ($ptr:expr) => {
        {
            let mut __v: *mut tty_file_private;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__28!() as isize)) as *mut ())
                    as *mut tty_file_private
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
macro_rules! container_of__6 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__11!($type) as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

macro_rules! dev_dbg__2 {
    ($dev:expr, $fmt:expr) => {
        dev_no_printk__2!(c"\x017".as_ptr() as *mut u8, $dev, $fmt);
    };
}

/// Dummy dev_printk for disabled debugging statements to use whilst maintaining
/// gcc's format checking.
macro_rules! dev_no_printk__2 {
    ($level:expr, $dev:expr, $fmt:expr) => {
        if 0i32 != 0i32 {
            unsafe {
                _dev_printk(
                    ($level) as *const u8,
                    ($dev) as *const device,
                    ($fmt) as *const u8,
                )
            };
        }
    };
}

macro_rules! hlist_entry__2 {
    ($ptr:expr) => {
        container_of__11!($ptr)
    };
}

macro_rules! hlist_entry_safe__3 {
    ($ptr:expr) => {
        {
            let mut __v: *mut console;
            let ____ptr: *mut hlist_node = $ptr;
            let __v2: *mut console = if !::slate_support::opaque_is_null(____ptr) {
                hlist_entry__2!(____ptr)
            } else {
                core::ptr::null_mut::<console>()
            };
            __v = __v2;
            __v
        }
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
        let mut __v: u8;
        let mut __tmp: u64 = ($to) as u64;
        kmsan_unpoison_memory(
            core::ptr::addr_of_mut!(__tmp) as *const (),
            core::mem::size_of::<u64>() as u64,
        );
        let __v2: u8 = __tmp as u8;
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

/// instrument_put_user() - add instrumentation to put_user()-like macros
/// @from: source address
/// @ptr: userspace pointer to copy to
/// @size: number of bytes to copy
///
/// put_user() and friends are fragile, so it may depend on the implementation
/// whether the instrumentation happens before or after the data is copied from
/// the userspace.
macro_rules! instrument_put_user__2 {
    ($from:expr, $ptr:expr) => {
        kmsan_copy_to_user(
            ($ptr) as *mut (),
            core::ptr::addr_of_mut!($from) as *const (),
            core::mem::size_of::<u32>() as u64,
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
            core::mem::size_of::<i32>() as u64,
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

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__3 {
    ($ptr:expr) => {
        container_of__12!($ptr)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__4 {
    ($ptr:expr) => {
        container_of__21!($ptr)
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
        unsafe { list_entry__4!((*$ptr).next) }
    };
}

/// list_first_entry - get the first element from a list
/// @ptr:	the list head to take the element from.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
///
/// Note, that list is expected to be not empty.
macro_rules! list_first_entry__3 {
    ($ptr:expr) => {
        unsafe { list_entry__3!((*$ptr).next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__3!((*$pos).$member.next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__3 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__4!((*$pos).$member.next) }
    };
}

macro_rules! might_sleep {
    () => {
        might_resched();
    };
}

/// Dummy printk for disabled debugging statements to use whilst maintaining
/// gcc's format checking.
macro_rules! no_printk {
    ($fmt:expr $(, $__VA_ARGS__:expr)*) => {
        let mut __v: i32;
        if 0i32 != 0i32 {
            unsafe { _printk(($fmt) as *const u8, $($__VA_ARGS__,)*) };
        }
        __v = 0;
    };
}

macro_rules! offsetof__11 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, kref) as u64
    };
}

macro_rules! offsetof__6 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, iomem_base) as u64
    };
}

macro_rules! offsetof__4 {
    () => {
        1688u64
    };
}

macro_rules! offsetof__16 {
    () => {
        core::mem::offset_of!(tty_driver, tty_drivers) as u64
    };
}

macro_rules! offsetof__21 {
    () => {
        core::mem::offset_of!(console, node) as u64
    };
}

macro_rules! offsetof__25 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, hangup_work) as u64
    };
}

macro_rules! offsetof__7 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, tasks) as u64
    };
}

macro_rules! offsetof__8 {
    () => {
        core::mem::offset_of!(task_struct, thread_node) as u64
    };
}

macro_rules! offsetof__28 {
    () => {
        core::mem::offset_of!(tty_file_private, list) as u64
    };
}

macro_rules! offsetof__9 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, SAK_work) as u64
    };
}

/// Wakeup macros to be used to report events to the targets.
macro_rules! poll_to_key {
    ($m:expr) => {
        (($m) as u64) as *mut ()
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
macro_rules! printk__4 {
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

macro_rules! printk_index_wrap {
    ($_fmt:expr $(, $__VA_ARGS__:expr)*) => {
        let mut __v: i32;
        __printk_index_emit!();
        __v = unsafe { _printk(($_fmt) as *const u8, $($__VA_ARGS__,)*) };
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

macro_rules! raw_spin_lock_irqsave {
    ($lock:expr, $flags:expr) => {
        typecheck!(u64);
        $flags = unsafe { _raw_spin_lock_irqsave($lock) };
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

macro_rules! raw_spin_unlock_irqrestore {
    ($lock:expr, $flags:expr) => {
        typecheck!(u64);
        unsafe { _raw_spin_unlock_irqrestore($lock, $flags) };
    };
}

macro_rules! read_lock {
    ($lock:expr) => {
        unsafe { _raw_read_lock($lock) };
    };
}

macro_rules! read_unlock {
    ($lock:expr) => {
        unsafe { _raw_read_unlock($lock) };
    };
}

macro_rules! register_sysctl_init {
    ($path:expr, $table:expr) => {
        unsafe {
            __register_sysctl_init(
                ($path) as *const u8,
                $table,
                c"tty_table".as_ptr() as *const u8,
                ARRAY_SIZE__13!(),
            )
        };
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

macro_rules! task_thread_info {
    ($task:expr) => {
        unsafe { core::ptr::addr_of_mut!((*$task).thread_info) }
    };
}

macro_rules! test_bit {
    ($nr:expr, $addr:expr) => {
        bitop!($nr, $addr)
    };
}

macro_rules! test_bit__3 {
    ($nr:expr, $addr:expr) => {
        bitop__3!($nr, $addr)
    };
}

macro_rules! test_bit__2 {
    ($nr:expr, $addr:expr) => {
        bitop__2!($nr, $addr)
    };
}

macro_rules! tty_debug_hangup {
    () => {};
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

macro_rules! wake_up_interruptible {
    ($x:expr) => {
        unsafe { __wake_up($x, 0x00000001u32, 1i32, core::ptr::null_mut::<()>()) };
    };
}

macro_rules! wake_up_interruptible_poll {
    ($x:expr, $m:expr) => {
        unsafe { __wake_up($x, 0x00000001u32, 1i32, poll_to_key!($m)) };
    };
}

macro_rules! wake_up_poll {
    ($x:expr, $m:expr) => {
        unsafe {
            __wake_up($x, (0x00000001i32 | 0x00000002i32) as u32, 1i32, poll_to_key!($m))
        };
    };
}

unsafe extern "C" {
    static mut __SCK__WARN_trap: static_call_key;
    static kmsg_fops: file_operations;
    static mut sighand_cachep: *mut kmem_cache;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut __SCK__might_resched: static_call_key;
    static mut __invalid_size_argument_for_IOC: u32;
    static cpuinfo_op: seq_operations;
    static mut __SCK__cond_resched: static_call_key;
    static mut system_percpu_wq: *mut workqueue_struct;
    static mut tasklist_lock: rwlock;
    static mut init_task: task_struct;
    static sysctl_vals: [i32; 0];
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static mut console_list: hlist_head;
    static mut fg_console: i32;
    static mut last_console: i32;
    static mut want_console: i32;
    static mut tty_ldisc_autoload: i32;
    static mut console_driver: *mut tty_driver;
    fn __WARN_trap(arg0: *mut bug_entry, ...);
    fn __SCT__WARN_trap(arg0: *mut bug_entry, ...);
    fn panic(arg0: *const u8, ...);
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn ___ratelimit(arg0: *mut ratelimit_state, arg1: *const u8) -> i32;
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __compiletime_assert_0();
    fn __compiletime_assert_1();
    fn __compiletime_assert_2();
    fn __compiletime_assert_5();
    fn __compiletime_assert_6();
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memcmp(arg0: *const (), arg1: *const (), arg2: u64) -> i32;
    fn strlen(arg0: *const u8) -> u64;
    fn strncmp(arg0: *const u8, arg1: *const u8, arg2: u64) -> i32;
    fn group_send_sig_info(
        arg0: i32,
        arg1: *mut kernel_siginfo,
        arg2: *mut task_struct,
        arg3: u32,
    ) -> i32;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_38();
    fn __xadd_wrong_size();
    fn kstrtoint(arg0: *const u8, arg1: u32, arg2: *mut i32) -> i32;
    fn sprintf(arg0: *mut u8, arg1: *const u8, ...) -> i32;
    fn __cond_resched() -> i32;
    fn __SCT__might_resched() -> i32;
    fn _raw_spin_lock(arg0: *mut raw_spinlock);
    fn _raw_spin_lock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_lock_irqsave(arg0: *mut raw_spinlock) -> u64;
    fn _raw_spin_unlock(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irqrestore(arg0: *mut raw_spinlock, arg1: u64);
    fn _raw_read_lock(arg0: *mut rwlock);
    fn _raw_read_unlock(arg0: *mut rwlock);
    fn schedule_timeout(arg0: i64) -> i64;
    fn schedule_timeout_killable(arg0: i64) -> i64;
    fn schedule();
    fn __SCT__cond_resched() -> i32;
    fn refcount_warn_saturate(arg0: *mut refcount_struct, arg1: u32);
    fn __bad_copy_from();
    fn __bad_copy_to();
    fn __copy_overflow(arg0: i32, arg1: u64);
    fn __init_rwsem(arg0: *mut rw_semaphore, arg1: *const u8, arg2: *mut lock_class_key);
    fn down_read(arg0: *mut rw_semaphore);
    fn up_read(arg0: *mut rw_semaphore);
    fn __init_waitqueue_head(
        arg0: *mut wait_queue_head,
        arg1: *const u8,
        arg2: *mut lock_class_key,
    );
    fn __wake_up(arg0: *mut wait_queue_head, arg1: u32, arg2: i32, arg3: *mut ()) -> i32;
    fn init_wait_entry(arg0: *mut wait_queue_entry, arg1: i32);
    fn prepare_to_wait_event(
        arg0: *mut wait_queue_head,
        arg1: *mut wait_queue_entry,
        arg2: i32,
    ) -> i64;
    fn finish_wait(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn __msecs_to_jiffies(arg0: u32) -> u64;
    fn ktime_get_real_seconds() -> i64;
    fn mutex_init_generic(arg0: *mut mutex);
    fn mutex_is_locked(arg0: *mut mutex) -> bool;
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_lock_interruptible(arg0: *mut mutex) -> i32;
    fn mutex_trylock(arg0: *mut mutex) -> i32;
    fn mutex_unlock(arg0: *mut mutex);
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
    fn flush_work(arg0: *mut work_struct) -> bool;
    fn _copy_from_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn _copy_to_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn capable(arg0: i32) -> bool;
    fn proc_dobool(
        arg0: *const ctl_table,
        arg1: i32,
        arg2: *mut (),
        arg3: *mut u64,
        arg4: *mut i64,
    ) -> i32;
    fn proc_dointvec_minmax(
        arg0: *const ctl_table,
        arg1: i32,
        arg2: *mut (),
        arg3: *mut u64,
        arg4: *mut i64,
    ) -> i32;
    fn __register_sysctl_init(
        arg0: *const u8,
        arg1: *const ctl_table,
        arg2: *const u8,
        arg3: u64,
    );
    fn put_pid(arg0: *mut pid);
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn kill_pgrp(arg0: *mut pid, arg1: i32, arg2: i32) -> i32;
    fn __compiletime_assert_344();
    fn __compiletime_assert_384();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_390();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kvmalloc_node_noprof(arg0: u64, arg1: u64, arg2: u32, arg3: i32) -> *mut ();
    fn kvfree(arg0: *const ());
    fn file_f_owner_allocate(arg0: *mut file) -> i32;
    fn fasync_helper(
        arg0: i32,
        arg1: *mut file,
        arg2: i32,
        arg3: *mut *mut fasync_struct,
    ) -> i32;
    fn __f_setown(arg0: *mut file, arg1: *mut pid, arg2: u32, arg3: i32);
    fn __compiletime_assert_406();
    fn __compiletime_assert_407();
    fn __compiletime_assert_408();
    fn __compiletime_assert_409();
    fn __compiletime_assert_410();
    fn __compiletime_assert_411();
    fn __compiletime_assert_412();
    fn __compiletime_assert_413();
    fn alloc_chrdev_region(arg0: *mut u32, arg1: u32, arg2: u32, arg3: *const u8) -> i32;
    fn register_chrdev_region(arg0: u32, arg1: u32, arg2: *const u8) -> i32;
    fn unregister_chrdev_region(arg0: u32, arg1: u32);
    fn copy_splice_read(
        arg0: *mut file,
        arg1: *mut i64,
        arg2: *mut pipe_inode_info,
        arg3: u64,
        arg4: u32,
    ) -> i64;
    fn iter_file_splice_write(
        arg0: *mut pipe_inode_info,
        arg1: *mut file,
        arg2: *mut i64,
        arg3: u64,
        arg4: u32,
    ) -> i64;
    fn nonseekable_open(arg0: *mut inode, arg1: *mut file) -> i32;
    fn sysfs_notify(arg0: *mut kobject, arg1: *const u8, arg2: *const u8);
    fn kobject_put(arg0: *mut kobject);
    fn kobject_uevent(arg0: *mut kobject, arg1: u32) -> i32;
    fn _dev_printk(arg0: *const u8, arg1: *const device, arg2: *const u8, ...);
    fn device_match_devt(arg0: *mut device, arg1: *const ()) -> i32;
    fn class_register(arg0: *const class) -> i32;
    fn class_find_device(
        arg0: *const class,
        arg1: *const device,
        arg2: *const (),
        arg3: Option<unsafe extern "C" fn(*mut device, *const ()) -> i32>,
    ) -> *mut device;
    fn iov_iter_revert(arg0: *mut iov_iter, arg1: u64);
    fn _copy_to_iter(arg0: *const (), arg1: u64, arg2: *mut iov_iter) -> u64;
    fn _copy_from_iter(arg0: *mut (), arg1: u64, arg2: *mut iov_iter) -> u64;
    fn try_module_get(arg0: *mut module) -> bool;
    fn module_put(arg0: *mut module);
    fn dev_set_name(arg0: *mut device, arg1: *const u8, ...) -> i32;
    fn device_register(arg0: *mut device) -> i32;
    fn device_del(arg0: *mut device);
    fn device_create(
        arg0: *const class,
        arg1: *mut device,
        arg2: u32,
        arg3: *mut (),
        arg4: *const u8,
        ...
    ) -> *mut device;
    fn device_create_with_groups(
        arg0: *const class,
        arg1: *mut device,
        arg2: u32,
        arg3: *mut (),
        arg4: *mut *const attribute_group,
        arg5: *const u8,
        ...
    ) -> *mut device;
    fn device_destroy(arg0: *const class, arg1: u32);
    fn put_device(arg0: *mut device);
    fn cdev_init(arg0: *mut cdev, arg1: *const file_operations);
    fn cdev_alloc() -> *mut cdev;
    fn cdev_add(arg0: *mut cdev, arg1: u32, arg2: u32) -> i32;
    fn cdev_del(arg0: *mut cdev);
    fn proc_tty_register_driver(arg0: *mut tty_driver);
    fn proc_tty_unregister_driver(arg0: *mut tty_driver);
    fn __init_ldsem(arg0: *mut ld_semaphore, arg1: *const u8, arg2: *mut lock_class_key);
    fn tty_ldisc_ref(arg0: *mut tty_struct) -> *mut tty_ldisc;
    fn tty_ldisc_deref(arg0: *mut tty_ldisc);
    fn tty_ldisc_ref_wait(arg0: *mut tty_struct) -> *mut tty_ldisc;
    fn tty_ldisc_flush(arg0: *mut tty_struct);
    fn tty_set_ldisc(arg0: *mut tty_struct, arg1: i32) -> i32;
    fn tty_port_link_wq(arg0: *mut tty_port, arg1: *mut workqueue_struct);
    fn tty_get_pgrp(arg0: *mut tty_struct) -> *mut pid;
    fn get_current_tty() -> *mut tty_struct;
    fn tty_wait_until_sent(arg0: *mut tty_struct, arg1: i64);
    fn tty_driver_flush_buffer(arg0: *mut tty_struct);
    fn tty_termios_baud_rate(arg0: *const ktermios) -> u32;
    fn tty_lock(arg0: *mut tty_struct);
    fn tty_lock_interruptible(arg0: *mut tty_struct) -> i32;
    fn tty_unlock(arg0: *mut tty_struct);
    fn tty_lock_slave(arg0: *mut tty_struct);
    fn tty_unlock_slave(arg0: *mut tty_struct);
    fn tty_buffer_lock_exclusive(arg0: *mut tty_port);
    fn tty_buffer_unlock_exclusive(arg0: *mut tty_port);
    fn ptm_open_peer(arg0: *mut file, arg1: *mut tty_struct, arg2: i32) -> i32;
    fn fput(arg0: *mut file);
    fn iterate_fd(
        arg0: *mut files_struct,
        arg1: u32,
        arg2: Option<unsafe extern "C" fn(*const (), *mut file, u32) -> i32>,
        arg3: *const (),
    ) -> i32;
    fn console_list_lock();
    fn console_list_unlock();
    fn console_lock();
    fn console_unlock();
    fn console_device(arg0: *mut i32) -> *mut tty_driver;
    fn __bad_ndelay();
    fn __ndelay(arg0: u64);
    fn __const_udelay(arg0: u64);
    fn vty_init(arg0: *const file_operations) -> i32;
    fn tty_ldisc_lock(arg0: *mut tty_struct, arg1: u64) -> i32;
    fn tty_ldisc_unlock(arg0: *mut tty_struct);
    fn tty_check_change(arg0: *mut tty_struct) -> i32;
    fn tty_open_proc_set_tty(arg0: *mut file, arg1: *mut tty_struct);
    fn tty_signal_session_leader(arg0: *mut tty_struct, arg1: i32) -> i32;
    fn session_clear_tty(arg0: *mut pid);
    fn tty_buffer_flush(arg0: *mut tty_struct, arg1: *mut tty_ldisc);
    fn tty_buffer_cancel_work(arg0: *mut tty_port) -> bool;
    fn tty_termios_input_baud_rate(arg0: *const ktermios) -> u32;
    fn tty_ldisc_hangup(arg0: *mut tty_struct, arg1: bool);
    fn tty_ldisc_reinit(arg0: *mut tty_struct, arg1: i32) -> i32;
    fn tty_jobctrl_ioctl(
        arg0: *mut tty_struct,
        arg1: *mut tty_struct,
        arg2: *mut file,
        arg3: u32,
        arg4: u64,
    ) -> i64;
    fn tty_ldisc_setup(arg0: *mut tty_struct, arg1: *mut tty_struct) -> i32;
    fn tty_ldisc_release(arg0: *mut tty_struct);
    fn tty_ldisc_init(arg0: *mut tty_struct) -> i32;
    fn tty_ldisc_deinit(arg0: *mut tty_struct);
    fn tty_audit_tiocsti(arg0: *const tty_struct, arg1: u8);
    fn __compiletime_assert_641();
    fn __compiletime_assert_644();
    fn __compiletime_assert_670();
    fn __compiletime_assert_672();
    fn __compiletime_assert_673();
    fn __compiletime_assert_674();
    fn __compiletime_assert_675();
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

impl list_head {
    const ZERO: Self = Self {
        next: core::ptr::null_mut(),
        prev: core::ptr::null_mut(),
    };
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

#[repr(C)]
#[derive(Clone, Copy)]
struct static_call_mod {}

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

impl ratelimit_state {
    const ZERO: Self = Self {
        lock: raw_spinlock::ZERO,
        interval: 0i32,
        burst: 0i32,
        rs_n_left: __SlateRecord_types_h_188::ZERO,
        missed: __SlateRecord_types_h_188::ZERO,
        flags: 0u32,
        begin: 0u64,
    };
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

// LIST_HEAD - definition of a &struct list_head with initialization values
// @name: name of the list_head
fn INIT_LIST_HEAD(list: *mut list_head) {
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_0() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).next, list);
    }
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_1() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).prev, list);
    }
}

fn __list_add_valid(
    new: *mut list_head,
    prev: *mut list_head,
    next: *mut list_head,
) -> bool {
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

fn __list_del_entry_valid(entry: *mut list_head) -> bool {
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
fn __list_add(new: *mut list_head, prev: *mut list_head, next: *mut list_head) {
    if !__list_add_valid(new, prev, next) {
        return;
    }
    unsafe {
        (*next).prev = new;
        (*new).next = next;
        (*new).prev = prev;
    }
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_2() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*prev).next, new);
    }
}

#[inline(always)]
fn list_add(new: *mut list_head, head: *mut list_head) {
    __list_add(new, head, unsafe { (*head).next });
}

fn __list_del(prev: *mut list_head, next: *mut list_head) {
    unsafe {
        (*next).prev = prev;
    }
    if !(__native_word__3!()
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

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache {}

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
    if !(__native_word__3!()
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
// hlist_for_each_entry	- iterate over list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the hlist_node within the struct.
#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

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
struct k_sigaction {
    sa: sigaction,
}

#[inline(always)]
fn ERR_PTR(error: i64) -> *mut () {
    error as *mut ()
}

#[inline(always)]
fn PTR_ERR(ptr: *const ()) -> i64 {
    ptr as i64
}

#[inline(always)]
fn IS_ERR(ptr: *const ()) -> bool {
    IS_ERR_VALUE!(ptr as u64) != 0
}

#[inline(always)]
fn ERR_CAST(ptr: *const ()) -> *mut () {
    // cast away the const
    ptr as *mut ()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct jump_entry {
    code: i32,
    target: i32,
    key: i64,
}

fn memzero_explicit(s: *mut (), count: u64) {
    unsafe { memset(s, 0i32, count) };
    unsafe {
        core::arch::asm!("\n# {0:r}", in(reg) s, options(nostack, att_syntax));
    }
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
struct perf_event {}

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
fn kmsan_unpoison_memory(address: *const (), size: u64) {}

fn kmsan_copy_to_user(to: *mut (), from: *const (), to_copy: u64, left: u64) {}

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
                    "31: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 31b - ., 3; .popsection\n# {0}",
                    const 31i32,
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
                    "32: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 32b - ., 4; .popsection\n# {0}",
                    const 32i32,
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
fn instrument_atomic_read_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_atomic_read_write!(v, size);
    instrument_atomic_check_alignment(v, size);
}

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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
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
            unsafe { __compiletime_assert_38() };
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
struct mutex_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct range {
    start: u64,
    end: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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
struct futex_private_hash {}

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
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pgtable_types_h_368 {
    pud: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits151U0,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct orc_entry {
    sp_offset: i16,
    bp_offset: i16,
    __slate_bits_0: __slate_bits::__SlateBits152U0,
}

#[inline(always)]
fn arch_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    unsafe {
        __WRITE_ONCE__4!((*v).counter, i);
    }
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
fn arch_atomic64_fetch_add(i: i64, v: *mut __SlateRecord_types_h_195) -> i64 {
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
    __v0
}

#[inline(always)]
fn raw_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    arch_atomic_set(v, i);
}

#[inline(always)]
fn raw_atomic_fetch_add_relaxed(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_fetch_add(i, v)
}

#[inline(always)]
fn raw_atomic_fetch_sub_release(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_fetch_sub!(i, v)
}

#[inline(always)]
fn raw_atomic64_fetch_add_relaxed(i: i64, v: *mut __SlateRecord_types_h_195) -> i64 {
    arch_atomic64_fetch_add(i, v)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

#[inline(always)]
fn raw_atomic64_fetch_inc_relaxed(v: *mut __SlateRecord_types_h_195) -> i64 {
    raw_atomic64_fetch_add_relaxed(1i64, v)
}

#[inline(always)]
fn raw_atomic_long_fetch_inc_relaxed(v: *mut __SlateRecord_types_h_195) -> i64 {
    raw_atomic64_fetch_inc_relaxed(v)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

#[inline(always)]
fn atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    instrument_atomic_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_set(v, i);
}

#[inline(always)]
fn atomic_fetch_add_relaxed(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_fetch_add_relaxed(i, v)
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
fn atomic_long_fetch_inc_relaxed(v: *mut __SlateRecord_types_h_195) -> i64 {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_fetch_inc_relaxed(v)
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
static mut __UNIQUE_ID_addressable___SCK__might_resched_47: *mut () = core::ptr::addr_of_mut!(__SCK__might_resched)
    as *mut ();

fn __might_resched(file: *const u8, line: i32, offsets: u32) {}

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
    __slate_bits_0: __slate_bits::__SlateBits153U0,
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
struct llist_node {
    next: *mut llist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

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
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct restart_block {
    arch_data: u64,
    r#fn: Option<unsafe extern "C" fn(*mut restart_block) -> i64>,
    __slate_anon_2: __SlateRecord_restart_block_h_29,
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
struct thread_info {
    flags: u64,
    syscall_work: u64,
    status: u32,
    cpu: u32,
}

// 32-bit address space on 64 bits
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

fn test_ti_thread_flag(ti: *mut thread_info, flag: i32) -> i32 {
    unsafe { test_bit__3!(flag, core::ptr::addr_of_mut!((*ti).flags)) }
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_unlock_cs_ranges {
    cs_ranges: [futex_unlock_cs_range; 2],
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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
struct rq_flags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp {
    mode: i32,
    filter_count: __SlateRecord_types_h_188,
    filter: *mut seccomp_filter,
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
struct refcount_struct {
    refs: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rlimit {
    rlim_cur: u64,
    rlim_max: u64,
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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

#[inline(always)]
fn spin_lock(lock: *mut spinlock) {
    unsafe {
        raw_spin_lock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[inline(always)]
fn spin_lock_irq(lock: *mut spinlock) {
    unsafe {
        raw_spin_lock_irq!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[inline(always)]
fn spin_unlock(lock: *mut spinlock) {
    unsafe {
        raw_spin_unlock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[inline(always)]
fn spin_unlock_irq(lock: *mut spinlock) {
    unsafe {
        raw_spin_unlock_irq!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[inline(always)]
fn spin_unlock_irqrestore(lock: *mut spinlock, flags: u64) {
    unsafe {
        raw_spin_unlock_irqrestore!(
            core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock),
            flags
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_restriction {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct css_set {}

static class_spinlock_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_spinlock_h_610 {
    lock: *mut spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_struct {}

#[inline(always)]
fn class_spinlock_destructor(_T: *mut __SlateRecord_spinlock_h_610) {
    spin_unlock(unsafe { (*_T).lock });
}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {}

#[inline(always)]
fn class_spinlock_lock_ptr(_T: &__SlateRecord_spinlock_h_610) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut spinlock) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

#[inline(always)]
fn class_spinlock_constructor(l: *mut spinlock) -> __SlateRecord_spinlock_h_610 {
    let mut _t: __SlateRecord_spinlock_h_610 = __SlateRecord_spinlock_h_610 {
        lock: l,
    };
    let _T: *mut __SlateRecord_spinlock_h_610 = core::ptr::addr_of_mut!(_t);
    spin_lock(unsafe { (*_T).lock });
    return _t;
}

#[inline(always)]
fn __class_spinlock_cleanup_ctx(_T: *mut *mut __SlateRecord_spinlock_h_610) {}

static class_spinlock_irqsave_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct rwsem_waiter {}

#[inline(always)]
fn class_spinlock_irqsave_destructor(_T: *mut __SlateRecord_spinlock_h_642) {
    unsafe { spin_unlock_irqrestore((*_T).lock, (*_T).flags) };
}

#[inline(always)]
fn class_spinlock_irqsave_lock_ptr(_T: &__SlateRecord_spinlock_h_642) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut spinlock) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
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
struct uprobe {}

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
struct uprobe_xol_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_work {
    node: __call_single_node,
    func: Option<unsafe extern "C" fn(*mut irq_work)>,
    irqwait: rcuwait,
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
struct rseq_data {
    usrptr: *mut rseq,
    len: u32,
    sig: u32,
    event: rseq_event,
    ids: rseq_ids,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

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
struct ldt_struct {}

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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct seqlock {
    seqcount: seqcount_spinlock,
    lock: spinlock,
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
struct unwind_cache {
    unwind_completed: u64,
    nr_entries: u32,
    entries: [u64; 0],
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
    __slate_bits_0: __slate_bits::__SlateBits285U0,
    dl_timer: hrtimer,
    inactive_timer: hrtimer,
    rq: *mut rq,
    server_pick_task: Option<unsafe extern "C" fn(*mut sched_dl_entity, *mut rq_flags) -> *mut task_struct>,
    pi_se: *mut sched_dl_entity,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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
struct mnt_idmap {}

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
    __slate_bits_0: __slate_bits::__SlateBits66U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits66U1,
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
    __slate_bits_2: __slate_bits::__SlateBits66U2,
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
fn test_tsk_thread_flag(tsk: *mut task_struct, flag: i32) -> i32 {
    test_ti_thread_flag(task_thread_info!(tsk), flag)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct net {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__cond_resched_93: *mut () = core::ptr::addr_of_mut!(__SCK__cond_resched)
    as *mut ();

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_cache_time {
    runtime: u64,
    epoch: u64,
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
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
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
#[repr(C)]
#[derive(Clone, Copy)]
struct pidfs_attr {}

fn refcount_set(r: *mut refcount_struct, n: i32) {
    atomic_set(unsafe { core::ptr::addr_of_mut!((*r).refs) }, n);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
}

fn __refcount_add(i: i32, r: *mut refcount_struct, oldp: Option<&mut i32>) {
    let mut oldp = oldp;
    let old: i32 = atomic_fetch_add_relaxed(
        i,
        unsafe { core::ptr::addr_of_mut!((*r).refs) },
    );
    if let Some(oldp) = oldp.as_deref_mut() {
        *oldp = old;
    }
    if unlikely!(!(old != 0)) != 0 {
        unsafe { refcount_warn_saturate(r, REFCOUNT_ADD_UAF) };
    } else {
        if unlikely!(old < 0 || old.wrapping_add(i) < 0) != 0 {
            unsafe { refcount_warn_saturate(r, REFCOUNT_ADD_OVF) };
        }
    }
}

fn __refcount_inc(r: *mut refcount_struct, oldp: Option<&mut i32>) {
    let mut oldp = oldp;
    __refcount_add(1i32, r, oldp.as_deref_mut());
}

fn refcount_inc(r: *mut refcount_struct) {
    __refcount_inc(r, None);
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
    if unlikely!(old <= 0 || old.wrapping_sub(i) < 0) != 0 {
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

fn check_object_size(ptr: *const (), n: u64, to_user: bool) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct taskstats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

#[repr(C)]
#[derive(Clone, Copy)]
struct proc_dir_entry {}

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
                "164: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 164b - ., 3; .popsection\n# {0}",
                const 164i32,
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
                "165: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 165b - ., 4; .popsection\n# {0}",
                const 165i32,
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
struct kref {
    refcount: refcount_struct,
}

fn kref_init(kref: *mut kref) {
    refcount_set(unsafe { core::ptr::addr_of_mut!((*kref).refcount) }, 1i32);
}

fn kref_get(kref: *mut kref) {
    refcount_inc(unsafe { core::ptr::addr_of_mut!((*kref).refcount) });
}

fn kref_put(kref: *mut kref, release: Option<unsafe extern "C" fn(*mut kref)>) -> i32 {
    if refcount_dec_and_test(unsafe { core::ptr::addr_of_mut!((*kref).refcount) }) {
        unsafe { release.unwrap()(kref) };
        return 1;
    }
    0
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
struct wait_queue_entry {
    flags: u32,
    private: *mut (),
    func: Option<unsafe extern "C" fn(*mut wait_queue_entry, u32, i32, *mut ()) -> i32>,
    entry: list_head,
}

impl wait_queue_entry {
    const ZERO: Self = Self {
        flags: 0u32,
        private: core::ptr::null_mut(),
        func: None,
        entry: list_head::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
}

fn waitqueue_active(wq_head: *mut wait_queue_head) -> i32 {
    (list_empty(unsafe { core::ptr::addr_of_mut!((*wq_head).head) as *const list_head })
        == 0) as i32
}

// explicit shadow
// wait_event_interruptible_timeout - sleep until a condition gets true or a timeout elapses
// @wq_head: the waitqueue to wait on
// @condition: a C expression for the event to wait for
// @timeout: timeout, in jiffies
//
// The process is put to sleep (TASK_INTERRUPTIBLE) until the
// @condition evaluates to true or a signal is received.
// The @condition is checked each time the waitqueue @wq_head is woken up.
//
// wake_up() has to be called after changing any variable that could
// change the result of the wait condition.
//
// Returns:
// 0 if the @condition evaluated to %false after the @timeout elapsed,
// 1 if the @condition evaluated to %true after the @timeout elapsed,
// the remaining jiffies (at least 1) if the @condition evaluated
// to %true before the @timeout elapsed, or -%ERESTARTSYS if it was
// interrupted by a signal.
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

fn _msecs_to_jiffies(m: u32) -> u64 {
    ((m as i64).wrapping_add(MSEC_PER_SEC / (HZ as i64)).wrapping_sub(1)
        / (MSEC_PER_SEC / (HZ as i64))) as u64
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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

// Add a ktime_t variable and a scalar nanosecond value.
// res = kt + nsval:
// Subtract a scalar nanosecod from a ktime_t variable
// res = kt - nsval:
// Map the ktime_t to timespec conversion to ns_to_timespec function
fn ktime_to_ns(kt: i64) -> i64 {
    kt
}

fn __mutex_init(lock: *mut mutex, name: *const u8, key: *mut lock_class_key) {
    unsafe { mutex_init_generic(lock) };
}

static class_mutex_is_conditional: bool = false;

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
struct delayed_work {
    work: work_struct,
    timer: timer_list,
    wq: *mut workqueue_struct,
    cpu: i32,
}

fn __init_work(work: *mut work_struct, onstack: i32) {}

fn queue_work(wq: *mut workqueue_struct, work: *mut work_struct) -> bool {
    unsafe { queue_work_on(WORK_CPU_UNBOUND as i32, wq, work) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

fn schedule_work(work: *mut work_struct) -> bool {
    queue_work(unsafe { system_percpu_wq }, work)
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
struct srcu_struct {
    srcu_ctrp: *mut srcu_ctr,
    sda: *mut srcu_data,
    srcu_reader_flavor: u8,
    dep_map: lockdep_map,
    srcu_sup: *mut srcu_usage,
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
struct arch_uprobe {
    __slate_anon_0: __SlateRecord_uprobes_h_31,
    ops: *const uprobe_xol_ops,
    __slate_anon_2: __SlateRecord_uprobes_h_38,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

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
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_info_struct {}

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
struct fsnotify_mark_connector {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_parameter_spec {}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_kattr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_286 {
    val: u64,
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
struct folio {
    __slate_anon_0: __SlateRecord_mm_types_h_406,
    __slate_anon_1: __SlateRecord_mm_types_h_451,
    __slate_anon_2: __SlateRecord_mm_types_h_483,
    __slate_anon_3: __SlateRecord_mm_types_h_497,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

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
    __slate_bits_0: __slate_bits::__SlateBits415U0,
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
struct io_uring_cmd {}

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

#[inline(always)]
fn copy_from_user(to: *mut (), from: *const (), n: u64) -> u64 {
    if !check_copy_size(to as *const (), n, false) {
        return n;
    }
    unsafe { _copy_from_user(to, from, n) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

#[inline(always)]
fn copy_to_user(to: *mut (), from: *const (), n: u64) -> u64 {
    if !check_copy_size(from, n, true) {
        return n;
    }
    unsafe { _copy_to_user(to, from, n) }
}

fn task_lock(p: *mut task_struct) {
    spin_lock(unsafe { core::ptr::addr_of_mut!((*p).alloc_lock) });
}

fn task_unlock(p: *mut task_struct) {
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*p).alloc_lock) });
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_task_h_229 {
    lock: *mut task_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
}

#[inline(always)]
fn class_task_lock_destructor(_T: *mut __SlateRecord_task_h_229) {
    task_unlock(unsafe { (*_T).lock });
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sock {}

#[inline(always)]
fn class_task_lock_constructor(l: *mut task_struct) -> __SlateRecord_task_h_229 {
    let mut _t: __SlateRecord_task_h_229 = __SlateRecord_task_h_229 {
        lock: l,
    };
    let _T: *mut __SlateRecord_task_h_229 = core::ptr::addr_of_mut!(_t);
    task_lock(unsafe { (*_T).lock });
    return _t;
}

#[inline(always)]
fn __class_task_lock_cleanup_ctx(_T: *mut *mut __SlateRecord_task_h_229) {}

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
struct wake_irq {}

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
struct dev_pm_qos {}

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

fn get_pid(pid: *mut pid) -> *mut pid {
    if !::slate_support::opaque_is_null(pid) {
        refcount_inc(unsafe { core::ptr::addr_of_mut!((*pid).count) });
    }
    pid
}

// Both old and new leaders may be attached to
// the same pid in the middle of de_thread().
fn task_pid(task: *mut task_struct) -> *mut pid {
    unsafe { (*task).thread_pid }
}

fn task_pid_nr(tsk: *mut task_struct) -> i32 {
    unsafe { (*tsk).pid }
}

fn hrtimer_get_expires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer).node.expires }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct folio_queue {}

fn hrtimer_get_softexpires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer)._softexpires }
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
union __SlateRecord_uio_h_78 {
    nr_segs: u64,
    folioq_slot: u8,
    xarray_start: i64,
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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
    __slate_bits_0: __slate_bits::__SlateBits287U0,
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
fn task_sigpending(p: *mut task_struct) -> i32 {
    unlikely__2!(test_tsk_thread_flag(p, TIF_SIGPENDING)) as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct module_param_attrs {}

fn signal_pending(p: *mut task_struct) -> i32 {
    // TIF_NOTIFY_SIGNAL isn't really a signal, but it requires the same
    // behavior in terms of ensuring that we break out of wait loops
    // so that notify signal callbacks can be processed.
    if unlikely__2!(test_tsk_thread_flag(p, TIF_NOTIFY_SIGNAL)) != 0 {
        return 1;
    }
    task_sigpending(p)
}

// Careful: this is a double loop, 'break' won't work as expected.
fn task_rlimit(task: *const task_struct, limit: u32) -> u64 {
    let mut __v0: u64;
    if !(__native_word!()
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
struct xarray {
    xa_lock: spinlock,
    xa_flags: u32,
    xa_head: *mut (),
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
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
struct list_lru_one {
    list: list_head,
    nr_items: i64,
    lock: spinlock,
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

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct list_lru_node {
    lru: list_lru_one,
    nr_items: __SlateRecord_types_h_195,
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
union __SlateRecord_tty_buffer_h_11 {
    next: *mut tty_buffer,
    free: llist_node,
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
struct __SlateRecord_tty_port_h_118 {
    __slate_anon_0: __SlateRecord_tty_port_h_118_2,
    buf: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_tty_port_h_118_2 {
    kfifo: __kfifo,
    r#type: *mut u8,
    const_type: *const u8,
    rectype: *mut [u8; 0],
    ptr: *mut u8,
    ptr_const: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_h_212 {
    lock: spinlock,
    stopped: bool,
    tco_stopped: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_h_218 {
    pgrp: *mut pid,
    session: *mut pid,
    lock: spinlock,
    pktstatus: u8,
    packet: bool,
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
struct printk_buffers {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_io_c_3575 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_io_c_3604 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_io_c_3604_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_io_c_3604_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_io_c_3604_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_io_c_3604_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_io_c_3604_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_io_c_3646 {}

const PIDTYPE_TGID: u32 = 1;

const PIDTYPE_PGID: u32 = 2;

const PIDTYPE_SID: u32 = 3;

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_RETRY_MAYFAIL_BIT: u32 = 14;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const REFCOUNT_ADD_OVF: u32 = 1;

const REFCOUNT_ADD_UAF: u32 = 2;

const REFCOUNT_SUB_UAF: u32 = 3;

const WORK_OFFQ_POOL_SHIFT: u32 = 21;

const WORK_OFFQ_POOL_BITS: u32 = 31;

const WORK_CPU_UNBOUND: u32 = 64;

const WQ_UNBOUND: u32 = 2;

const WQ_SYSFS: u32 = 64;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const KOBJ_ADD: u32 = 0;

const TTY_DRIVER_INSTALLED: u32 = 1;

const TTY_DRIVER_RESET_TERMIOS: u32 = 2;

const TTY_DRIVER_DYNAMIC_DEV: u32 = 8;

const TTY_DRIVER_DEVPTS_MEM: u32 = 16;

const TTY_DRIVER_HARDWARE_BREAK: u32 = 32;

const TTY_DRIVER_DYNAMIC_ALLOC: u32 = 64;

const TTY_DRIVER_UNNUMBERED_NODE: u32 = 128;

const TTY_DRIVER_NO_WORKQUEUE: u32 = 256;

const TTY_DRIVER_RESET_SAVED_TERMIOS: u32 = 512;

const TTY_DRIVER_TYPE_PTY: u32 = 3;

const PTY_TYPE_MASTER: u32 = 1;

const PTY_TYPE_SLAVE: u32 = 2;

const TTY_THROTTLED: u32 = 0;

const TTY_IO_ERROR: u32 = 1;

const TTY_EXCLUSIVE: u32 = 3;

const TTY_DO_WRITE_WAKEUP: u32 = 4;

const TTY_NO_WRITE_SPLIT: u32 = 7;

const TTY_HUPPED: u32 = 8;

const TTY_HUPPING: u32 = 9;

const CON_ENABLED: u32 = 4;

const CON_NBCON: u32 = 256;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits285U0 {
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
    pub struct __SlateBits66U0 {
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
    pub struct __SlateBits66U1 {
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
    pub struct __SlateBits287U0 {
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
    pub struct __SlateBits663U0 {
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
    pub struct __SlateBits660U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits663U1 {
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
    pub struct __SlateBits663U2 {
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
    pub struct __SlateBits663U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits751U0 {
        #[bits(1)]
        pub console: u8,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u64, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits66U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits151U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits153U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits570U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits637U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits582U0 {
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
    pub struct __SlateBits152U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits415U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits772U0 {
        #[bits(1)]
        pub allow_unsafe_takeover: u32,
        #[bits(1)]
        pub backlog: u32,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
}

impl __slate_bits::__SlateBits151U0 {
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

impl __slate_bits::__SlateBits152U0 {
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

#[inline(always)]
fn new_encode_dev(dev: u32) -> u32 {
    let major: u32 = MAJOR!(dev);
    let minor: u32 = MINOR!(dev);
    minor & 0xff | major << 8i32 | (minor & (!0xffi32 as u32)) << 12i32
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
    __slate_bits_0: __slate_bits::__SlateBits570U0,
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
// kmalloc_obj - Allocate a single instance of the given type
// @VAR_OR_TYPE: Variable or type to allocate.
// @...: optional GFP flags for the allocation (GFP_KERNEL when not specified).
//
// Returns: newly allocated pointer to a @VAR_OR_TYPE on success, or NULL
// on failure.
// All kzalloc aliases for kmalloc_(obj|objs|flex).
fn _kzalloc_noprof(size: u64, flags: u32, token: __SlateRecord_slab_h_532) -> *mut () {
    _kmalloc_noprof(size, flags | __GFP_ZERO!(), token)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_file_ref_h_46 {
    refcnt: __SlateRecord_types_h_195,
}

#[inline(always)]
fn file_ref_inc(r#ref: *mut __SlateRecord_file_ref_h_46) {
    let prior: i64 = atomic_long_fetch_inc_relaxed(
        unsafe { core::ptr::addr_of_mut!((*r#ref).refcnt) },
    );
    let __ret_warn_on: i32 = (prior < 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"file_ref_inc() on a released file reference".as_ptr() as *const u8,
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
                sym __slate_asm_string_file_ref_inc_2,
                sym __slate_asm_string_file_ref_inc_3,
                const 121i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe { __v0.unwrap()(__v1) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __ret_warn_on;
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_392: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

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
fn iminor(inode: *const inode) -> u32 {
    unsafe { MINOR!((*inode).i_rdev) }
}

fn imajor(inode: *const inode) -> u32 {
    unsafe { MAJOR!((*inode).i_rdev) }
}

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

fn get_file(f: *mut file) -> *mut file {
    file_ref_inc(unsafe { core::ptr::addr_of_mut!((*f).f_ref) });
    f
}

fn file_inode(f: *const file) -> *mut inode {
    unsafe { (*f).f_inode }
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

fn inode_get_atime_sec(inode: *const inode) -> i64 {
    let mut __v0: i64;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<i64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_406() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of!((*inode).i_atime_sec) as *const i64)
    };
    __v0
}

fn inode_get_atime_nsec(inode: *const inode) -> i64 {
    let mut __v0: u32;
    if !(__native_word__4!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_407() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*inode).i_atime_nsec) as *const u32,
        )
    };
    __v0 as i64
}

fn inode_get_atime(inode: *const inode) -> timespec64 {
    let ts: timespec64 = timespec64 {
        tv_sec: inode_get_atime_sec(inode),
        tv_nsec: inode_get_atime_nsec(inode),
    };
    return ts;
}

fn inode_set_atime_to_ts(inode: *mut inode, ts: timespec64) -> timespec64 {
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<i64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_408() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__5!((*inode).i_atime_sec, ts.tv_sec);
    }
    if !(__native_word__4!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_409() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__3!((*inode).i_atime_nsec, ts.tv_nsec);
    }
    return ts;
}

fn inode_set_atime(inode: *mut inode, sec: i64, nsec: i64) -> timespec64 {
    let ts: timespec64 = timespec64 {
        tv_sec: sec,
        tv_nsec: nsec,
    };
    return inode_set_atime_to_ts(inode, ts);
}

fn inode_get_mtime_sec(inode: *const inode) -> i64 {
    let mut __v0: i64;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<i64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_410() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of!((*inode).i_mtime_sec) as *const i64)
    };
    __v0
}

fn inode_get_mtime_nsec(inode: *const inode) -> i64 {
    let mut __v0: u32;
    if !(__native_word__4!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_411() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*inode).i_mtime_nsec) as *const u32,
        )
    };
    __v0 as i64
}

fn inode_get_mtime(inode: *const inode) -> timespec64 {
    let ts: timespec64 = timespec64 {
        tv_sec: inode_get_mtime_sec(inode),
        tv_nsec: inode_get_mtime_nsec(inode),
    };
    return ts;
}

fn inode_set_mtime_to_ts(inode: *mut inode, ts: timespec64) -> timespec64 {
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<i64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_412() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__5!((*inode).i_mtime_sec, ts.tv_sec);
    }
    if !(__native_word__4!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_413() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__3!((*inode).i_mtime_nsec, ts.tv_nsec);
    }
    return ts;
}

fn inode_set_mtime(inode: *mut inode, sec: i64, nsec: i64) -> timespec64 {
    let ts: timespec64 = timespec64 {
        tv_sec: sec,
        tv_nsec: nsec,
    };
    return inode_set_mtime_to_ts(inode, ts);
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
struct ktermios {
    c_iflag: u32,
    c_oflag: u32,
    c_cflag: u32,
    c_lflag: u32,
    c_line: u8,
    c_cc: [u8; 19],
    c_ispeed: u32,
    c_ospeed: u32,
}

impl ktermios {
    const ZERO: Self = Self {
        c_iflag: 0u32,
        c_oflag: 0u32,
        c_cflag: 0u32,
        c_lflag: 0u32,
        c_line: 0u8,
        c_cc: [0u8; 19],
        c_ispeed: 0u32,
        c_ospeed: 0u32,
    };
}

// c_lflag bits
#[repr(C)]
#[derive(Clone, Copy)]
struct winsize {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
}

impl winsize {
    const ZERO: Self = Self {
        ws_row: 0u16,
        ws_col: 0u16,
        ws_xpixel: 0u16,
        ws_ypixel: 0u16,
    };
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
    __slate_bits_0: __slate_bits::__SlateBits637U0,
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
    __slate_bits_0: __slate_bits::__SlateBits582U0,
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
    __slate_bits_0: __slate_bits::__SlateBits663U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits663U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits663U2,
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
    __slate_bits_3: __slate_bits::__SlateBits663U3,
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

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_tty_std_termios: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_dev_name_to_number: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_wakeup: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_hangup: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_vhangup: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_hung_up_p: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_stop_tty: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_start_tty: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_init_termios: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_standard_install: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_save_termios: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_kref_put: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_kclose: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_release_struct: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_kopen_exclusive: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_kopen_shared: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {16} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_do_resize: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_get_tiocm: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {18} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_get_icount: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {19} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_do_SAK: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {20} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_put_char: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {21} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_register_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {22} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_register_device_attr: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {23} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_unregister_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {24} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___tty_alloc_driver: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {25} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_driver_kref_put: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {26} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_register_driver: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {27} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_unregister_driver: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {28} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_tty_devnum: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {29} ; .previous\n.section\t\".initcall2.init\", \"a\"\t\t\n__initcall__kmod_tty_io__694_3546_tty_class_init2:\t\t\t\n.long\t{30} - .\t\n.previous\t\t\t\t\t\n",
    sym tty_std_termios,
    sym tty_name,
    sym tty_dev_name_to_number,
    sym tty_wakeup,
    sym tty_hangup,
    sym tty_vhangup,
    sym tty_hung_up_p,
    sym stop_tty,
    sym start_tty,
    sym tty_init_termios,
    sym tty_standard_install,
    sym tty_save_termios,
    sym tty_kref_put,
    sym tty_kclose,
    sym tty_release_struct,
    sym tty_kopen_exclusive,
    sym tty_kopen_shared,
    sym tty_do_resize,
    sym tty_get_tiocm,
    sym tty_get_icount,
    sym do_SAK,
    sym tty_put_char,
    sym tty_register_device,
    sym tty_register_device_attr,
    sym tty_unregister_device,
    sym __tty_alloc_driver,
    sym tty_driver_kref_put,
    sym tty_register_driver,
    sym tty_unregister_driver,
    sym tty_devnum,
    sym tty_class_init,
    options(att_syntax),
);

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

fn class_find_device_by_devt(class: *const class, mut devt: u32) -> *mut device {
    unsafe {
        class_find_device(
            class,
            core::ptr::null::<device>(),
            core::ptr::addr_of_mut!(devt) as *const (),
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut device, *const ()) -> i32>>(
                device_match_devt as *const (),
            ),
        )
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
struct iov_iter {
    iter_type: u8,
    nofault: bool,
    data_source: bool,
    iov_offset: u64,
    __slate_anon_4: __SlateRecord_uio_h_58,
    __slate_anon_5: __SlateRecord_uio_h_78,
}

#[inline(always)]
fn copy_to_iter(addr: *const (), bytes: u64, i: *mut iov_iter) -> u64 {
    if check_copy_size(addr, bytes, true) {
        return unsafe { _copy_to_iter(addr, bytes, i) };
    }
    0
}

#[inline(always)]
fn copy_from_iter(addr: *mut (), bytes: u64, i: *mut iov_iter) -> u64 {
    if check_copy_size(addr as *const (), bytes, false) {
        return unsafe { _copy_from_iter(addr, bytes, i) };
    }
    0
}

fn iov_iter_count(i: *const iov_iter) -> u64 {
    unsafe { (*i).__slate_anon_4.__slate_anon_1.count }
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
    __slate_bits_0: __slate_bits::__SlateBits660U0,
}

fn dev_set_drvdata(dev: *mut device, data: *mut ()) {
    unsafe {
        (*dev).driver_data = data;
    }
}

fn dev_set_uevent_suppress(dev: *mut device, val: i32) {
    unsafe { (*dev).kobj.__slate_bits_0.__set_uevent_suppress(val as u32) };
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

fn isdigit(c: i32) -> i32 {
    ((b'0' as i32) <= c && c <= (b'9' as i32)) as i32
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
struct tty_operations {
    lookup: Option<unsafe extern "C" fn(*mut tty_driver, *mut file, i32) -> *mut tty_struct>,
    install: Option<unsafe extern "C" fn(*mut tty_driver, *mut tty_struct) -> i32>,
    remove: Option<unsafe extern "C" fn(*mut tty_driver, *mut tty_struct)>,
    open: Option<unsafe extern "C" fn(*mut tty_struct, *mut file) -> i32>,
    close: Option<unsafe extern "C" fn(*mut tty_struct, *mut file)>,
    shutdown: Option<unsafe extern "C" fn(*mut tty_struct)>,
    cleanup: Option<unsafe extern "C" fn(*mut tty_struct)>,
    write: Option<unsafe extern "C" fn(*mut tty_struct, *const u8, u64) -> i64>,
    put_char: Option<unsafe extern "C" fn(*mut tty_struct, u8) -> i32>,
    flush_chars: Option<unsafe extern "C" fn(*mut tty_struct)>,
    write_room: Option<unsafe extern "C" fn(*mut tty_struct) -> u32>,
    chars_in_buffer: Option<unsafe extern "C" fn(*mut tty_struct) -> u32>,
    ioctl: Option<unsafe extern "C" fn(*mut tty_struct, u32, u64) -> i32>,
    compat_ioctl: Option<unsafe extern "C" fn(*mut tty_struct, u32, u64) -> i64>,
    set_termios: Option<unsafe extern "C" fn(*mut tty_struct, *const ktermios)>,
    throttle: Option<unsafe extern "C" fn(*mut tty_struct)>,
    unthrottle: Option<unsafe extern "C" fn(*mut tty_struct)>,
    stop: Option<unsafe extern "C" fn(*mut tty_struct)>,
    start: Option<unsafe extern "C" fn(*mut tty_struct)>,
    hangup: Option<unsafe extern "C" fn(*mut tty_struct)>,
    break_ctl: Option<unsafe extern "C" fn(*mut tty_struct, i32) -> i32>,
    flush_buffer: Option<unsafe extern "C" fn(*mut tty_struct)>,
    ldisc_ok: Option<unsafe extern "C" fn(*mut tty_struct, i32) -> i32>,
    set_ldisc: Option<unsafe extern "C" fn(*mut tty_struct)>,
    wait_until_sent: Option<unsafe extern "C" fn(*mut tty_struct, i32)>,
    send_xchar: Option<unsafe extern "C" fn(*mut tty_struct, u8)>,
    tiocmget: Option<unsafe extern "C" fn(*mut tty_struct) -> i32>,
    tiocmset: Option<unsafe extern "C" fn(*mut tty_struct, u32, u32) -> i32>,
    resize: Option<unsafe extern "C" fn(*mut tty_struct, *mut winsize) -> i32>,
    get_icount: Option<unsafe extern "C" fn(*mut tty_struct, *mut serial_icounter_struct) -> i32>,
    get_serial: Option<unsafe extern "C" fn(*mut tty_struct, *mut serial_struct) -> i32>,
    set_serial: Option<unsafe extern "C" fn(*mut tty_struct, *mut serial_struct) -> i32>,
    show_fdinfo: Option<unsafe extern "C" fn(*mut tty_struct, *mut seq_file)>,
    proc_show: Option<unsafe extern "C" fn(*mut seq_file, *mut ()) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_driver {
    kref: kref,
    cdevs: *mut *mut cdev,
    owner: *mut module,
    driver_name: *const u8,
    name: *const u8,
    name_base: i32,
    major: i32,
    minor_start: i32,
    num: u32,
    r#type: u32,
    subtype: u32,
    init_termios: ktermios,
    flags: u64,
    proc_entry: *mut proc_dir_entry,
    other: *mut tty_driver,
    flip_wq: *mut workqueue_struct,
    ttys: *mut *mut tty_struct,
    ports: *mut *mut tty_port,
    termios: *mut *mut ktermios,
    driver_state: *mut (),
    ops: *const tty_operations,
    tty_drivers: list_head,
}

fn tty_driver_kref_get(d: *mut tty_driver) -> *mut tty_driver {
    kref_get(unsafe { core::ptr::addr_of_mut!((*d).kref) });
    d
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ld_semaphore {
    count: __SlateRecord_types_h_195,
    wait_lock: raw_spinlock,
    wait_readers: u32,
    read_wait: list_head,
    write_wait: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_ldisc_ops {
    name: *mut u8,
    num: i32,
    open: Option<unsafe extern "C" fn(*mut tty_struct) -> i32>,
    close: Option<unsafe extern "C" fn(*mut tty_struct)>,
    flush_buffer: Option<unsafe extern "C" fn(*mut tty_struct)>,
    read: Option<unsafe extern "C" fn(*mut tty_struct, *mut file, *mut u8, u64, *mut *mut (), u64) -> i64>,
    write: Option<unsafe extern "C" fn(*mut tty_struct, *mut file, *const u8, u64) -> i64>,
    ioctl: Option<unsafe extern "C" fn(*mut tty_struct, u32, u64) -> i32>,
    compat_ioctl: Option<unsafe extern "C" fn(*mut tty_struct, u32, u64) -> i32>,
    set_termios: Option<unsafe extern "C" fn(*mut tty_struct, *const ktermios)>,
    poll: Option<unsafe extern "C" fn(*mut tty_struct, *mut file, *mut poll_table_struct) -> u32>,
    hangup: Option<unsafe extern "C" fn(*mut tty_struct)>,
    receive_buf: Option<unsafe extern "C" fn(*mut tty_struct, *const u8, *const u8, u64)>,
    write_wakeup: Option<unsafe extern "C" fn(*mut tty_struct)>,
    dcd_change: Option<unsafe extern "C" fn(*mut tty_struct, bool)>,
    receive_buf2: Option<unsafe extern "C" fn(*mut tty_struct, *const u8, *const u8, u64) -> u64>,
    lookahead_buf: Option<unsafe extern "C" fn(*mut tty_struct, *const u8, *const u8, u64)>,
    owner: *mut module,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_ldisc {
    ops: *const tty_ldisc_ops,
    tty: *mut tty_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __kfifo {
    r#in: u32,
    out: u32,
    mask: u32,
    esize: u32,
    data: *mut (),
}

// DECLARE_KFIFO_PTR - macro to declare a fifo pointer object
// @fifo: name of the declared fifo
// @type: type of the fifo elements
#[repr(C)]
#[derive(Clone, Copy)]
struct tty_buffer {
    __slate_anon_0: __SlateRecord_tty_buffer_h_11,
    used: u32,
    size: u32,
    commit: u32,
    lookahead: u32,
    read: u32,
    flags: bool,
    __slate_pad_7: [u8; 3],
    data: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_bufhead {
    head: *mut tty_buffer,
    flip_wq: *mut workqueue_struct,
    work: work_struct,
    lock: mutex,
    priority: __SlateRecord_types_h_188,
    sentinel: tty_buffer,
    free: llist_head,
    mem_used: __SlateRecord_types_h_188,
    mem_limit: i32,
    tail: *mut tty_buffer,
}

// When a break, frame error, or parity error happens, these codes are
// stuffed into the flags buffer.
#[repr(C)]
#[derive(Clone, Copy)]
struct tty_port_operations {
    carrier_raised: Option<unsafe extern "C" fn(*mut tty_port) -> bool>,
    dtr_rts: Option<unsafe extern "C" fn(*mut tty_port, bool)>,
    shutdown: Option<unsafe extern "C" fn(*mut tty_port)>,
    activate: Option<unsafe extern "C" fn(*mut tty_port, *mut tty_struct) -> i32>,
    destruct: Option<unsafe extern "C" fn(*mut tty_port)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_port_client_operations {
    receive_buf: Option<unsafe extern "C" fn(*mut tty_port, *const u8, *const u8, u64) -> u64>,
    lookahead_buf: Option<unsafe extern "C" fn(*mut tty_port, *const u8, *const u8, u64)>,
    write_wakeup: Option<unsafe extern "C" fn(*mut tty_port)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_port {
    buf: tty_bufhead,
    tty: *mut tty_struct,
    itty: *mut tty_struct,
    ops: *const tty_port_operations,
    client_ops: *const tty_port_client_operations,
    lock: spinlock,
    blocked_open: i32,
    count: i32,
    open_wait: wait_queue_head,
    delta_msr_wait: wait_queue_head,
    flags: u64,
    iflags: u64,
    __slate_bits_0: __slate_bits::__SlateBits751U0,
    mutex: mutex,
    buf_mutex: mutex,
    xmit_buf: *mut u8,
    xmit_fifo: __SlateRecord_tty_port_h_118,
    close_delay: u32,
    closing_wait: u32,
    drain_delay: i32,
    kref: kref,
    client_data: *mut (),
}

// tty_port::iflags bits -- use atomic bit ops
// device is initialized
// device is suspended
// device is open
// uart drivers: use the uart_port::status field and the UPSTAT_* defines
// for s/w-based flow control steering and carrier detection status
// h/w flow control enabled
// carrier detect enabled
// device exclusively opened by
// kernel
fn tty_port_link_driver_wq(port: *mut tty_port, driver: *mut tty_driver) {
    if ::slate_support::opaque_is_null(unsafe { (*port).buf.flip_wq }) {
        unsafe { tty_port_link_wq(port, (*driver).flip_wq) };
    }
}

fn tty_port_kopened(port: *const tty_port) -> bool {
    (unsafe { test_bit__2!(5i32, core::ptr::addr_of!((*port).iflags)) }) != 0
}

fn tty_port_set_kopened(port: *mut tty_port, val: bool) {
    unsafe {
        assign_bit!(5i32, core::ptr::addr_of_mut!((*port).iflags), val);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_struct {
    kref: kref,
    index: i32,
    dev: *mut device,
    driver: *mut tty_driver,
    port: *mut tty_port,
    ops: *const tty_operations,
    ldisc: *mut tty_ldisc,
    ldisc_sem: ld_semaphore,
    atomic_write_lock: mutex,
    legacy_mutex: mutex,
    throttle_mutex: mutex,
    termios_rwsem: rw_semaphore,
    winsize_mutex: mutex,
    termios: ktermios,
    termios_locked: ktermios,
    name: [u8; 64],
    flags: u64,
    count: i32,
    receive_room: u32,
    winsize: winsize,
    flow: __SlateRecord_tty_h_212,
    ctrl: __SlateRecord_tty_h_218,
    hw_stopped: bool,
    closing: bool,
    flow_change: i32,
    link: *mut tty_struct,
    fasync: *mut fasync_struct,
    write_wait: wait_queue_head,
    read_wait: wait_queue_head,
    break_wait: wait_queue_head,
    hangup_work: work_struct,
    disc_data: *mut (),
    driver_data: *mut (),
    files_lock: spinlock,
    write_cnt: i32,
    write_buf: *mut u8,
    tty_files: list_head,
    SAK_work: work_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_file_private {
    tty: *mut tty_struct,
    file: *mut file,
    list: list_head,
}

fn tty_io_error(tty: *mut tty_struct) -> bool {
    (unsafe { test_bit!(TTY_IO_ERROR as i32, core::ptr::addr_of_mut!((*tty).flags)) })
        != 0
}

#[unsafe(no_mangle)]
static tty_class: __SlateConst<class> = __SlateConst(
    class {
        name: c"tty".as_ptr() as *const u8,
        devnode: Some(tty_devnode),
        ..class::ZERO
    },
);

fn tty_kref_get(tty: *mut tty_struct) -> *mut tty_struct {
    if !::slate_support::opaque_is_null(tty) {
        kref_get(unsafe { core::ptr::addr_of_mut!((*tty).kref) });
    }
    tty
}

#[unsafe(no_mangle)]
extern "C" fn __do_SAK(tty: *mut tty_struct) {
    let mut g: *mut task_struct = core::ptr::null_mut();
    let mut p: *mut task_struct = core::ptr::null_mut();
    let mut session: *mut pid = core::ptr::null_mut();
    let mut i: i32 = 0;
    {
        let mut scope: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
            unsafe { core::ptr::addr_of_mut!((*tty).ctrl.lock) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_668: *mut __SlateRecord_spinlock_h_642 = unsafe {
            ((core::ptr::addr_of_mut!((*tty).ctrl.lock) as u64) as *mut ())
                as *mut __SlateRecord_spinlock_h_642
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_668)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_spinlock_irqsave_lock_ptr(&scope))
            || !__is_cond_ptr__2!() {
            if false {
                break;
            } else {
                session = get_pid(unsafe { (*tty).ctrl.session });
            }
            break;
        }
    }
    unsafe { tty_ldisc_flush(tty) };
    unsafe { tty_driver_flush_buffer(tty) };
    read_lock!(core::ptr::addr_of_mut!(tasklist_lock));
    // Kill the entire session
    if !::slate_support::opaque_is_null(session) {
        let mut __v3: *mut task_struct;
        let mut __v4: *mut hlist_node;
        let mut __v5: *mut hlist_node;
        if !(((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_670() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v5 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*(*session).tasks
                    .as_mut_ptr()
                    .wrapping_offset((PIDTYPE_SID as i32) as isize)).first)
                    as *const *mut hlist_node,
            )
        };
        let __UNIQUE_ID_rcu_669: *mut hlist_node = __v5;
        __v4 = __UNIQUE_ID_rcu_669;
        let ____ptr: *mut hlist_node = __v4;
        let __v6: *mut task_struct = if !::slate_support::opaque_is_null(____ptr) {
            let mut __v7: *mut task_struct;
            __v7 = unsafe {
                (((____ptr as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__4!() as isize)) as *mut ())
                    as *mut task_struct
            };
            __v7
        } else {
            core::ptr::null_mut::<task_struct>()
        };
        __v3 = __v6;
        p = __v3;
        while !::slate_support::opaque_is_null(p) {
            unsafe {
                printk__4!(
                    c"\x015%s %s: SAK: killed process %d (%s): by session\n".as_ptr()
                        as *mut u8,
                    tty_driver_name(tty as *const tty_struct),
                    tty_name(tty as *const tty_struct),
                    task_pid_nr(p),
                    (*p).comm.as_mut_ptr()
                );
            }
            unsafe {
                group_send_sig_info(SIGKILL, 1i32 as *mut kernel_siginfo, p, PIDTYPE_SID)
            };
            if false {
                break;
            }
            let mut __v10: *mut task_struct;
            let mut __v12: *mut hlist_node;
            let mut __v14: *mut hlist_node;
            if !(((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<u8>() }) as u64)
                || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                    == ((const { core::mem::size_of::<i16>() }) as u64)
                || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                    == ((const { core::mem::size_of::<i32>() }) as u64)
                || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)
                || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_672() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v14 = unsafe {
                core::ptr::read_volatile(
                    core::ptr::addr_of_mut!((*(*p).pid_links
                        .as_mut_ptr()
                        .wrapping_offset((PIDTYPE_SID as i32) as isize)).next)
                        as *const *mut hlist_node,
                )
            };
            let __v13: *mut hlist_node = __v14;
            __v12 = __v13;
            let __v11: *mut hlist_node = __v12;
            let __v15: *mut task_struct = if !::slate_support::opaque_is_null(__v11) {
                let mut __v16: *mut task_struct;
                __v16 = unsafe {
                    (((__v11 as *mut ()) as *const u8)
                        .wrapping_offset(-(offsetof__4!() as isize)) as *mut ())
                        as *mut task_struct
                };
                __v16
            } else {
                core::ptr::null_mut::<task_struct>()
            };
            __v10 = __v15;
            p = __v10;
        }
    }
    // Now kill any processes that happen to have the tty open
    g = core::ptr::addr_of_mut!(init_task);
    loop {
        let mut __v26: *mut task_struct;
        let mut __v27: *mut list_head;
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
            unsafe { __compiletime_assert_673() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v27 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*g).tasks.next) as *const *mut list_head,
            )
        };
        __v26 = unsafe {
            (((__v27 as *mut ()) as *const u8)
                .wrapping_offset(-(offsetof__7!(task_struct) as isize)) as *mut ())
                as *mut task_struct
        };
        let __v28: *mut task_struct = __v26;
        g = __v28;
        if __v28 == core::ptr::addr_of_mut!(init_task) {
            break;
        }
        let mut __v17: *mut task_struct;
        let mut __v18: *mut list_head;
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
            unsafe { __compiletime_assert_674() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v18 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*(*g).signal).thread_head)).next)
                    as *const *mut list_head,
            )
        };
        __v17 = unsafe {
            (((__v18 as *mut ()) as *const u8)
                .wrapping_offset(-(offsetof__8!() as isize)) as *mut ())
                as *mut task_struct
        };
        p = __v17;
        while unsafe {
            core::ptr::addr_of_mut!((*p).thread_node)
                != core::ptr::addr_of_mut!((*(*g).signal).thread_head)
        } {
            if (unsafe { (*(*p).signal).tty }) == tty {
                unsafe {
                    printk__4!(
                        c"\x015%s %s: SAK: killed process %d (%s): by controlling tty\n"
                            .as_ptr() as *mut u8,
                        tty_driver_name(tty as *const tty_struct),
                        tty_name(tty as *const tty_struct),
                        task_pid_nr(p),
                        (*p).comm.as_mut_ptr()
                    );
                }
                unsafe {
                    group_send_sig_info(
                        SIGKILL,
                        1i32 as *mut kernel_siginfo,
                        p,
                        PIDTYPE_SID,
                    )
                };
            } else {
                let mut __UNIQUE_ID_guard_676: __SlateRecord_task_h_229 = class_task_lock_constructor(
                    p,
                );
                let __slate_cleanup_ptr_21 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_676)
                    as *mut _;
                let __slate_cleanup_21 = ::slate_support::Guard(
                    &mut || class_task_lock_destructor(__slate_cleanup_ptr_21 as *mut _),
                );
                let mut __UNIQUE_ID_unlock_677: *mut __SlateRecord_task_h_229 = ((p
                    as u64) as *mut ()) as *mut __SlateRecord_task_h_229;
                let __slate_cleanup_ptr_22 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_677)
                    as *mut _;
                let __slate_cleanup_22 = ::slate_support::Guard(
                    &mut || __class_task_lock_cleanup_ctx(
                        __slate_cleanup_ptr_22 as *mut _,
                    ),
                );
                i = unsafe {
                    iterate_fd((*p).files, 0u32, Some(this_tty), tty as *const ())
                };
                if i != 0 {
                    unsafe {
                        printk__6!(
                            c"\x015%s %s: SAK: killed process %d (%s): by fd#%d\n"
                                .as_ptr() as *mut u8,
                            tty_driver_name(tty as *const tty_struct),
                            tty_name(tty as *const tty_struct),
                            task_pid_nr(p),
                            (*p).comm.as_mut_ptr(),
                            i.wrapping_sub(1)
                        );
                    }
                    unsafe {
                        group_send_sig_info(
                            SIGKILL,
                            1i32 as *mut kernel_siginfo,
                            p,
                            PIDTYPE_SID,
                        )
                    };
                }
            }
            let mut __v24: *mut task_struct;
            let mut __v25: *mut list_head;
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
                unsafe { __compiletime_assert_675() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v25 = unsafe {
                core::ptr::read_volatile(
                    core::ptr::addr_of_mut!((*p).thread_node.next)
                        as *const *mut list_head,
                )
            };
            __v24 = unsafe {
                (((__v25 as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__8!() as isize)) as *mut ())
                    as *mut task_struct
            };
            p = __v24;
        }
    }
    read_unlock!(core::ptr::addr_of_mut!(tasklist_lock));
    unsafe { put_pid(session) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fdtable {
    max_fds: u32,
    fd: *mut *mut file,
    close_on_exec: *mut u64,
    open_fds: *mut u64,
    full_fds_bits: *mut u64,
    rcu: callback_head,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct files_struct {
    count: __SlateRecord_types_h_188,
    resize_in_progress: bool,
    resize_wait: wait_queue_head,
    fdt: *mut fdtable,
    fdtab: fdtable,
    __slate_pad_5: [u8; 32],
    file_lock: spinlock,
    next_fd: u32,
    close_on_exec_init: [u64; 1],
    open_fds_init: [u64; 1],
    full_fds_bits_init: [u64; 1],
    fd_array: [*mut file; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct nbcon_context {
    console: *mut console,
    spinwait_max_us: u32,
    prio: u32,
    __slate_bits_0: __slate_bits::__SlateBits772U0,
    pbufs: *mut printk_buffers,
    seq: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct nbcon_write_context {
    ctxt: nbcon_context,
    outbuf: *mut u8,
    len: u32,
    unsafe_takeover: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct console {
    name: [u8; 16],
    write: Option<unsafe extern "C" fn(*mut console, *const u8, u32)>,
    read: Option<unsafe extern "C" fn(*mut console, *mut u8, u32) -> i32>,
    device: Option<unsafe extern "C" fn(*mut console, *mut i32) -> *mut tty_driver>,
    unblank: Option<unsafe extern "C" fn()>,
    setup: Option<unsafe extern "C" fn(*mut console, *mut u8) -> i32>,
    exit: Option<unsafe extern "C" fn(*mut console) -> i32>,
    r#match: Option<unsafe extern "C" fn(*mut console, *mut u8, i32, *mut u8) -> i32>,
    flags: i16,
    index: i16,
    cflag: i32,
    ispeed: u32,
    ospeed: u32,
    seq: u64,
    dropped: u64,
    data: *mut (),
    node: hlist_node,
    write_atomic: Option<unsafe extern "C" fn(*mut console, *mut nbcon_write_context)>,
    write_thread: Option<unsafe extern "C" fn(*mut console, *mut nbcon_write_context)>,
    device_lock: Option<unsafe extern "C" fn(*mut console, *mut u64)>,
    device_unlock: Option<unsafe extern "C" fn(*mut console, u64)>,
    nbcon_state: __SlateRecord_types_h_188,
    nbcon_seq: __SlateRecord_types_h_195,
    nbcon_device_ctxt: nbcon_context,
    nbcon_prev_seq: __SlateRecord_types_h_195,
    pbufs: *mut printk_buffers,
    kthread: *mut task_struct,
    rcuwait: rcuwait,
    irq_work: irq_work,
}

fn lockdep_assert_console_list_lock_held() {}

// for_each_console() - Iterator over registered consoles
// @con:	struct console pointer used as loop cursor
//
// The console list and the &console.flags are immutable while iterating.
//
// Requires console_list_lock to be held.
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

#[repr(C)]
#[derive(Clone, Copy)]
struct bio_vec {
    bv_page: *mut page,
    bv_len: u32,
    bv_offset: u32,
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

// The microseconds/nanosecond delay multiplicators are used to convert a
// constant microseconds/nanoseconds value to a value which can be used by the
// architectures specific implementation to transform it into loops.
#[inline(always)]
fn ndelay(nsec: u64) {
    if unsafe { __slate_intrinsic_f217c4720f04f6db(nsec) } {
        if nsec >= (DELAY_CONST_MAX as u64) {
            unsafe { __bad_ndelay() };
        } else {
            unsafe { __const_udelay(nsec.wrapping_mul(NDELAY_CONST_MULT!())) };
        }
    } else {
        unsafe { __ndelay(nsec) };
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct serial_struct {
    r#type: i32,
    line: i32,
    port: u32,
    irq: i32,
    flags: i32,
    xmit_fifo_size: i32,
    custom_divisor: i32,
    baud_base: i32,
    close_delay: u16,
    io_type: u8,
    reserved_char: [u8; 1],
    hub6: i32,
    closing_wait: u16,
    closing_wait2: u16,
    iomem_base: *mut u8,
    iomem_reg_shift: u16,
    port_high: u32,
    iomap_base: u64,
}

impl serial_struct {
    const ZERO: Self = Self {
        r#type: 0i32,
        line: 0i32,
        port: 0u32,
        irq: 0i32,
        flags: 0i32,
        xmit_fifo_size: 0i32,
        custom_divisor: 0i32,
        baud_base: 0i32,
        close_delay: 0u16,
        io_type: 0u8,
        reserved_char: [0u8; 1],
        hub6: 0i32,
        closing_wait: 0u16,
        closing_wait2: 0u16,
        iomem_base: core::ptr::null_mut(),
        iomem_reg_shift: 0u16,
        port_high: 0u32,
        iomap_base: 0u64,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct serial_icounter_struct {
    cts: i32,
    dsr: i32,
    rng: i32,
    dcd: i32,
    rx: i32,
    tx: i32,
    frame: i32,
    overrun: i32,
    parity: i32,
    brk: i32,
    buf_overrun: i32,
    reserved: [i32; 9],
}

impl serial_icounter_struct {
    const ZERO: Self = Self {
        cts: 0i32,
        dsr: 0i32,
        rng: 0i32,
        dcd: 0i32,
        rx: 0i32,
        tx: 0i32,
        frame: 0i32,
        overrun: 0i32,
        parity: 0i32,
        brk: 0i32,
        buf_overrun: 0i32,
        reserved: [0i32; 9],
    };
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

// 'tty_io.c' gives an orthogonal feeling to tty's, be they consoles
// or rs-channels. It also implements echoing, cooked mode etc.
//
// Kill-line thanks to John T Kohl, who also corrected VMIN = VTIME = 0.
//
// Modified by Theodore Ts'o, 9/14/92, to dynamically allocate the
// tty_struct and tty_queue structures.  Previously there was an array
// of 256 tty_struct's which was statically allocated, and the
// tty_queue structures were allocated at boot time.  Both are now
// dynamically allocated only when the tty is open.
//
// Also restructured routines so that there is more of a separation
// between the high-level tty routines (tty_io.c and tty_ioctl.c) and
// the low-level tty routines (serial.c, pty.c, console.c).  This
// makes for cleaner and more compact code.  -TYT, 9/17/92
//
// Modified by Fred N. van Kempen, 01/29/93, to add line disciplines
// which can be dynamically activated and de-activated by the line
// discipline handling modules (like SLIP).
//
// NOTE: pay no attention to the line discipline code (yet); its
// interface is still subject to change in this version...
// -- TYT, 1/31/92
//
// Added functionality to the OPOST tty handling.  No delays, but all
// other bits should be there.
// 	-- Nick Holloway <alfie@dcs.warwick.ac.uk>, 27th May 1993.
//
// Rewrote canonical mode and added more termios flags.
// 	-- julian@uhunix.uhcc.hawaii.edu (J. Cowley), 13Jan94
//
// Reorganized FASYNC support so mouse code can share it.
// 	-- ctm@ardi.com, 9Sep95
//
// New TIOCLINUX variants added.
// 	-- mj@k332.feld.cvut.cz, 19-Nov-95
//
// Restrict vt switching via ioctl()
//      -- grif@cs.ucr.edu, 5-Dec-95
//
// Move console and virtual terminal code to more appropriate files,
// implement CONFIG_VT and generalize console device interface.
// 	-- Marko Kohtala <Marko.Kohtala@hut.fi>, March 97
//
// Rewrote tty_init_dev and tty_release_dev to eliminate races.
// 	-- Bill Hawes <whawes@star.net>, June 97
//
// Added devfs support.
//      -- C. Scott Ananian <cananian@alumni.princeton.edu>, 13-Jan-1998
//
// Added support for a Unix98-style ptmx device.
//      -- C. Scott Ananian <cananian@alumni.princeton.edu>, 14-Jan-1998
//
// Reduced memory usage for older ARM systems
//      -- Russell King <rmk@arm.linux.org.uk>
//
// Move do_SAK() into process context.  Less stack use in devfs functions.
// alloc_tty_struct() always uses kmalloc()
// 			 -- Andrew Morton <andrewm@uow.edu.eu> 17Mar01
/// for the benefit of tty drivers
/// .c_line = N_TTY,
#[unsafe(no_mangle)]
static mut tty_std_termios: ktermios = ktermios {
    c_iflag: (0x100i32 | 0x0400i32) as u32,
    c_oflag: (0x01i32 | 0x00004i32) as u32,
    c_cflag: (0x0000000fi32 | 0x00000030i32 | 0x00000080i32 | 0x00000400i32) as u32,
    c_lflag: (0x00001i32 | 0x00002i32 | 0x00008i32 | 0x00010i32 | 0x00020i32 | 0x00200i32
        | 0x00800i32 | 0x08000i32) as u32,
    c_cc: {
        let mut __t0: [u8; 19] = unsafe { core::mem::zeroed() };
        __t0[0] = (b'C' as i32).wrapping_sub(0x40i32) as u8;
        __t0[1] = (b'\\' as i32).wrapping_sub(0x40i32) as u8;
        __t0[2] = b'\x7f';
        __t0[3] = (b'U' as i32).wrapping_sub(0x40i32) as u8;
        __t0[4] = (b'D' as i32).wrapping_sub(0x40i32) as u8;
        __t0[6] = 1u8;
        __t0[8] = (b'Q' as i32).wrapping_sub(0x40i32) as u8;
        __t0[9] = (b'S' as i32).wrapping_sub(0x40i32) as u8;
        __t0[10] = (b'Z' as i32).wrapping_sub(0x40i32) as u8;
        __t0[12] = (b'R' as i32).wrapping_sub(0x40i32) as u8;
        __t0[13] = (b'O' as i32).wrapping_sub(0x40i32) as u8;
        __t0[14] = (b'W' as i32).wrapping_sub(0x40i32) as u8;
        __t0[15] = (b'V' as i32).wrapping_sub(0x40i32) as u8;
        __t0
    },
    c_ispeed: 38400u32,
    c_ospeed: 38400u32,
    ..ktermios::ZERO
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_std_termios_618: *mut () = core::ptr::addr_of_mut!(tty_std_termios)
    as *mut ();

// This list gets poked at by procfs and various bits of boot up code. This
// could do with some rationalisation such as pulling the tty proc function
// into this file.
/// linked list of tty drivers
#[unsafe(no_mangle)]
static mut tty_drivers: list_head = list_head {
    next: core::ptr::addr_of_mut!(tty_drivers),
    prev: core::ptr::addr_of_mut!(tty_drivers),
};

/// Mutex to protect creating and releasing a tty
#[unsafe(no_mangle)]
static mut tty_mutex: mutex = mutex {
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

/// free_tty_struct - free a disused tty
/// @tty: tty struct to free
///
/// Free the write buffers, tty queue and tty memory itself.
///
/// Locking: none. Must be called after tty is definitely unused
fn free_tty_struct(tty: *mut tty_struct) {
    unsafe { tty_ldisc_deinit(tty) };
    unsafe { put_device((*tty).dev) };
    unsafe { kvfree((*tty).write_buf as *const ()) };
    unsafe { kfree(tty as *const ()) };
}

fn file_tty(file: *mut file) -> *mut tty_struct {
    unsafe { (*((*file).private_data as *mut tty_file_private)).tty }
}

#[unsafe(no_mangle)]
extern "C" fn tty_alloc_file(file: *mut file) -> i32 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut r#priv: *mut tty_file_private = core::ptr::null_mut();
    let mut __v0: *mut tty_file_private;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<tty_file_private>() as u64,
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
    __v0 = __v1 as *mut tty_file_private;
    r#priv = __v0;
    if ::slate_support::opaque_is_null(r#priv) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*file).private_data = r#priv as *mut ();
    }
    0
}

/// Associate a new file with the tty structure
#[unsafe(no_mangle)]
extern "C" fn tty_add_file(tty: *mut tty_struct, file: *mut file) {
    let r#priv: *mut tty_file_private = unsafe {
        (*file).private_data as *mut tty_file_private
    };
    unsafe {
        (*r#priv).tty = tty;
        (*r#priv).file = file;
    }
    spin_lock(unsafe { core::ptr::addr_of_mut!((*tty).files_lock) });
    unsafe {
        list_add(
            core::ptr::addr_of_mut!((*r#priv).list),
            core::ptr::addr_of_mut!((*tty).tty_files),
        )
    };
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*tty).files_lock) });
}

/// tty_free_file - free file->private_data
/// @file: to free private_data of
///
/// This shall be used only for fail path handling when tty_add_file was not
/// called yet.
#[unsafe(no_mangle)]
extern "C" fn tty_free_file(file: *mut file) {
    let r#priv: *mut tty_file_private = unsafe {
        (*file).private_data as *mut tty_file_private
    };
    unsafe {
        (*file).private_data = core::ptr::null_mut::<()>();
    }
    unsafe { kfree(r#priv as *const ()) };
}

/// Delete file from its tty
fn tty_del_file(file: *mut file) {
    let r#priv: *mut tty_file_private = unsafe {
        (*file).private_data as *mut tty_file_private
    };
    let tty: *mut tty_struct = unsafe { (*r#priv).tty };
    spin_lock(unsafe { core::ptr::addr_of_mut!((*tty).files_lock) });
    list_del(unsafe { core::ptr::addr_of_mut!((*r#priv).list) });
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*tty).files_lock) });
    tty_free_file(file);
}

/// tty_name - return tty naming
/// @tty: tty structure
///
/// Convert a tty structure into a name. The name reflects the kernel naming
/// policy and if udev is in use may not reflect user space
///
/// Locking: none
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_name")]
extern "C" fn tty_name(tty: *const tty_struct) -> *const u8 {
    if ::slate_support::opaque_is_null(tty) {
        return c"NULL tty".as_ptr() as *const u8;
    } // Hmm.  NULL pointer.  That's fun.
    unsafe { (*tty).name.as_ptr() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_name_619: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const tty_struct) -> *const u8>, *mut ()>(
        Some(tty_name),
    )
};

#[unsafe(no_mangle)]
extern "C" fn tty_driver_name(tty: *const tty_struct) -> *const u8 {
    if ::slate_support::opaque_is_null(tty)
        || ::slate_support::opaque_is_null(unsafe { (*tty).driver }) {
        return c"".as_ptr() as *const u8;
    }
    unsafe { (*(*tty).driver).name }
}

fn tty_paranoia_check(
    tty: *mut tty_struct,
    inode: *mut inode,
    routine: *const u8,
) -> i32 {
    if ::slate_support::opaque_is_null(tty) {
        printk__5!(
            c"\x014(%d:%d): %s: NULL tty\n".as_ptr() as *mut u8,
            imajor(inode as *const inode),
            iminor(inode as *const inode),
            routine
        );
        return 1;
    }
    0
}

/// Caller must hold tty_lock
fn check_tty_count(tty: *mut tty_struct, routine: *const u8) {
    let mut p: *mut list_head = core::ptr::null_mut();
    let mut count: i32 = 0;
    let mut kopen_count: i32 = 0;
    {
        let mut scope: __SlateRecord_spinlock_h_610 = class_spinlock_constructor(
            unsafe { core::ptr::addr_of_mut!((*tty).files_lock) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_spinlock_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_621: *mut __SlateRecord_spinlock_h_610 = unsafe {
            ((core::ptr::addr_of_mut!((*tty).files_lock) as u64) as *mut ())
                as *mut __SlateRecord_spinlock_h_610
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_621)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_spinlock_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_spinlock_lock_ptr(&scope))
            || !__is_cond_ptr__10!() {
            if false {
                break;
            } else {
                p = unsafe { (*core::ptr::addr_of_mut!((*tty).tty_files)).next };
                while list_is_head(
                    p as *const list_head,
                    unsafe {
                        core::ptr::addr_of_mut!((*tty).tty_files) as *const list_head
                    },
                ) == 0 {
                    count = count.wrapping_add(1);
                    p = unsafe { (*p).next };
                }
            }
            break;
        }
    }
    if (unsafe { (*(*tty).driver).r#type }) == TTY_DRIVER_TYPE_PTY
        && (unsafe { (*(*tty).driver).subtype }) == PTY_TYPE_SLAVE
        && !::slate_support::opaque_is_null(unsafe { (*tty).link })
        && (unsafe { (*(*tty).link).count }) != 0 {
        count = count.wrapping_add(1);
    }
    if tty_port_kopened(unsafe { (*tty).port as *const tty_port }) {
        kopen_count = kopen_count.wrapping_add(1);
    }
    if (unsafe { (*tty).count }) != count.wrapping_add(kopen_count) {
        unsafe {
            printk__7!(
                c"\x014%s %s: %s: tty->count(%d) != (#fd's(%d) + #kopen's(%d))\n"
                    .as_ptr() as *mut u8,
                tty_driver_name(tty as *const tty_struct),
                tty_name(tty as *const tty_struct),
                routine,
                (*tty).count,
                count,
                kopen_count
            );
        }
    }
}

/// get_tty_driver - find device of a tty
/// @device: device identifier
/// @index: returns the index of the tty
///
/// This routine returns a tty driver structure, given a device number and also
/// passes back the index number.
///
/// Locking: caller must hold tty_mutex
fn get_tty_driver(device: u32, index: *mut i32) -> *mut tty_driver {
    let mut p: *mut tty_driver = core::ptr::null_mut();
    p = list_first_entry__3!(core::ptr::addr_of_mut!(tty_drivers));
    while list_entry_is_head!(p, core::ptr::addr_of_mut!(tty_drivers), tty_drivers)
        == 0 {
        let base: u32 = unsafe { MKDEV!((*p).major, (*p).minor_start) as u32 };
        if !(device < base || device >= base.wrapping_add(unsafe { (*p).num })) {
            unsafe {
                *index = device.wrapping_sub(base) as i32;
            }
            return tty_driver_kref_get(p);
        }
        p = list_next_entry!(p, tty_drivers);
    }
    core::ptr::null_mut::<tty_driver>()
}

/// tty_dev_name_to_number - return dev_t for device name
/// @name: user space name of device under /dev
/// @number: pointer to dev_t that this function will populate
///
/// This function converts device names like ttyS0 or ttyUSB1 into dev_t like
/// (4, 64) or (188, 1). If no corresponding driver is registered then the
/// function returns -%ENODEV.
///
/// Locking: this acquires tty_mutex to protect the tty_drivers list from
/// 	being modified while we are traversing it, and makes sure to
/// 	release it before exiting.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_dev_name_to_number")]
extern "C" fn tty_dev_name_to_number(name: *const u8, number: *mut u32) -> i32 {
    let mut p: *mut tty_driver = core::ptr::null_mut();
    let mut ret: i32 = 0;
    let mut index: i32 = 0;
    let mut prefix_length: i32 = 0;
    let mut str: *const u8 = core::ptr::null();
    str = name;
    while (unsafe { *str }) != 0 && isdigit(unsafe { *str as i32 }) == 0 {
        str = str.wrapping_offset(1 as isize);
    }
    if (unsafe { *str }) == 0 {
        return EINVAL.wrapping_neg();
    }
    ret = unsafe { kstrtoint(str, 10u32, core::ptr::addr_of_mut!(index)) };
    if ret != 0 {
        return ret;
    }
    prefix_length = unsafe { (str.offset_from(name as *const u8) as i64) as i32 };
    let mut __UNIQUE_ID_guard_622: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        core::ptr::addr_of_mut!(tty_mutex),
    );
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_622) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_623: *mut __SlateRecord_mutex_h_253 = ((core::ptr::addr_of_mut!(tty_mutex)
        as u64) as *mut ()) as *mut __SlateRecord_mutex_h_253;
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_623)
        as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_2 as *mut _),
    );
    p = list_first_entry__3!(core::ptr::addr_of_mut!(tty_drivers));
    while list_entry_is_head!(p, core::ptr::addr_of_mut!(tty_drivers), tty_drivers)
        == 0 {
        if (prefix_length as u64) == unsafe { strlen((*p).name) }
            && (unsafe { strncmp(name, (*p).name, prefix_length as u64) }) == 0 {
            if (index as u32) < unsafe { (*p).num } {
                unsafe {
                    *number = MKDEV!((*p).major, (*p).minor_start.wrapping_add(index))
                        as u32;
                }
                return 0;
            }
        }
        p = list_next_entry!(p, tty_drivers);
    }
    ENODEV.wrapping_neg()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_dev_name_to_number_624: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u8, *mut u32) -> i32>, *mut ()>(
        Some(tty_dev_name_to_number),
    )
};

#[unsafe(link_section = ".text.slate_distinct.tty_io.hung_up_tty_read")]
extern "C" fn hung_up_tty_read(iocb: *mut kiocb, to: *mut iov_iter) -> i64 {
    0
}

#[unsafe(link_section = ".text.slate_distinct.tty_io.hung_up_tty_write")]
extern "C" fn hung_up_tty_write(iocb: *mut kiocb, from: *mut iov_iter) -> i64 {
    EIO.wrapping_neg() as i64
}

/// No kernel lock held - none needed ;)
#[unsafe(link_section = ".text.slate_distinct.tty_io.hung_up_tty_poll")]
extern "C" fn hung_up_tty_poll(filp: *mut file, wait: *mut poll_table_struct) -> u32 {
    EPOLLIN | EPOLLOUT | EPOLLERR | EPOLLHUP | EPOLLRDNORM | EPOLLWRNORM
}

#[unsafe(link_section = ".text.slate_distinct.tty_io.hung_up_tty_ioctl")]
extern "C" fn hung_up_tty_ioctl(file: *mut file, cmd: u32, arg: u64) -> i64 {
    (if cmd == (TIOCSPGRP as u32) { ENOTTY.wrapping_neg() } else { EIO.wrapping_neg() })
        as i64
}

#[unsafe(link_section = ".text.slate_distinct.tty_io.hung_up_tty_compat_ioctl")]
extern "C" fn hung_up_tty_compat_ioctl(file: *mut file, cmd: u32, arg: u64) -> i64 {
    (if cmd == (TIOCSPGRP as u32) { ENOTTY.wrapping_neg() } else { EIO.wrapping_neg() })
        as i64
}

#[unsafe(link_section = ".text.slate_distinct.tty_io.hung_up_tty_fasync")]
extern "C" fn hung_up_tty_fasync(fd: i32, file: *mut file, on: i32) -> i32 {
    ENOTTY.wrapping_neg()
}

#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_show_fdinfo")]
extern "C" fn tty_show_fdinfo(m: *mut seq_file, file: *mut file) {
    let tty: *mut tty_struct = file_tty(file);
    if !::slate_support::opaque_is_null(tty)
        && !::slate_support::opaque_is_null(unsafe { (*tty).ops })
        && (unsafe { (*(*tty).ops).show_fdinfo }) != None {
        unsafe { (*(*tty).ops).show_fdinfo.unwrap()(tty, m) };
    }
}

static tty_fops: __SlateConst<file_operations> = __SlateConst(
    {
        let mut __t0: file_operations = unsafe { core::mem::zeroed() };
        __t0.read_iter = Some(tty_read);
        __t0.write_iter = Some(tty_write);
        __t0.poll = Some(tty_poll);
        __t0.unlocked_ioctl = Some(tty_ioctl);
        __t0.compat_ioctl = Some(tty_compat_ioctl);
        __t0.open = Some(tty_open);
        __t0.release = Some(tty_release);
        __t0.fasync = Some(tty_fasync);
        __t0.splice_write = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut pipe_inode_info, *mut file, *mut i64, u64, u32) -> i64>>(
                iter_file_splice_write as *const (),
            )
        };
        __t0.splice_read = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut file, *mut i64, *mut pipe_inode_info, u64, u32) -> i64>>(
                copy_splice_read as *const (),
            )
        };
        __t0.show_fdinfo = Some(tty_show_fdinfo);
        __t0
    },
);

static console_fops: __SlateConst<file_operations> = __SlateConst(
    {
        let mut __t0: file_operations = unsafe { core::mem::zeroed() };
        __t0.read_iter = Some(tty_read);
        __t0.write_iter = Some(redirected_tty_write);
        __t0.poll = Some(tty_poll);
        __t0.unlocked_ioctl = Some(tty_ioctl);
        __t0.compat_ioctl = Some(tty_compat_ioctl);
        __t0.open = Some(tty_open);
        __t0.release = Some(tty_release);
        __t0.fasync = Some(tty_fasync);
        __t0.splice_write = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut pipe_inode_info, *mut file, *mut i64, u64, u32) -> i64>>(
                iter_file_splice_write as *const (),
            )
        };
        __t0.splice_read = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut file, *mut i64, *mut pipe_inode_info, u64, u32) -> i64>>(
                copy_splice_read as *const (),
            )
        };
        __t0
    },
);

static hung_up_tty_fops: __SlateConst<file_operations> = __SlateConst(
    {
        let mut __t0: file_operations = unsafe { core::mem::zeroed() };
        __t0.read_iter = Some(hung_up_tty_read);
        __t0.write_iter = Some(hung_up_tty_write);
        __t0.poll = Some(hung_up_tty_poll);
        __t0.unlocked_ioctl = Some(hung_up_tty_ioctl);
        __t0.compat_ioctl = Some(hung_up_tty_compat_ioctl);
        __t0.release = Some(tty_release);
        __t0.fasync = Some(hung_up_tty_fasync);
        __t0
    },
);

static mut redirect_lock: spinlock = spinlock {
    __slate_anon_0: {
        let mut __t0: __SlateRecord_spinlock_types_h_18 = unsafe { core::mem::zeroed() };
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
};

static mut redirect: *mut file = unsafe { core::mem::zeroed() };

/// tty_wakeup - request more data
/// @tty: terminal
///
/// Internal and external helper for wakeups of tty. This function informs the
/// line discipline if present that the driver is ready to receive more output
/// data.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_wakeup")]
extern "C" fn tty_wakeup(tty: *mut tty_struct) {
    let mut ld: *mut tty_ldisc = core::ptr::null_mut();
    if (unsafe {
        test_bit!(TTY_DO_WRITE_WAKEUP as i32, core::ptr::addr_of_mut!((*tty).flags))
    }) != 0 {
        ld = unsafe { tty_ldisc_ref(tty) };
        if !::slate_support::opaque_is_null(ld) {
            if (unsafe { (*(*ld).ops).write_wakeup }) != None {
                unsafe { (*(*ld).ops).write_wakeup.unwrap()(tty) };
            }
            unsafe { tty_ldisc_deref(ld) };
        }
    }
    unsafe {
        wake_up_interruptible_poll!(
            core::ptr::addr_of_mut!((*tty).write_wait),
            EPOLLOUT
        );
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_wakeup_625: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct)>, *mut ()>(
        Some(tty_wakeup),
    )
};

/// tty_release_redirect - Release a redirect on a pty if present
/// @tty: tty device
///
/// This is available to the pty code so if the master closes, if the slave is a
/// redirect it can release the redirect.
fn tty_release_redirect(tty: *mut tty_struct) -> *mut file {
    let mut __UNIQUE_ID_guard_626: __SlateRecord_spinlock_h_610 = class_spinlock_constructor(
        core::ptr::addr_of_mut!(redirect_lock),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_626) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_627: *mut __SlateRecord_spinlock_h_610 = ((core::ptr::addr_of_mut!(redirect_lock)
        as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_610;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_627)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    if !::slate_support::opaque_is_null(unsafe { redirect })
        && file_tty(unsafe { redirect }) == tty {
        let f: *mut file = unsafe { redirect };
        unsafe {
            redirect = core::ptr::null_mut::<file>();
        }
        return f;
    }
    core::ptr::null_mut::<file>()
}

/// __tty_hangup - actual handler for hangup events
/// @tty: tty device
/// @exit_session: if non-zero, signal all foreground group processes
///
/// This can be called by a "kworker" kernel thread. That is process synchronous
/// but doesn't hold any locks, so we need to make sure we have the appropriate
/// locks for what we're doing.
///
/// The hangup event clears any pending redirections onto the hung up device. It
/// ensures future writes will error and it does the needed line discipline
/// hangup and signal delivery. The tty object itself remains intact.
///
/// Locking:
///  * BTM
///
///   * redirect lock for undoing redirection
///   * file list lock for manipulating list of ttys
///   * tty_ldiscs_lock from called functions
///   * termios_rwsem resetting termios data
///   * tasklist_lock to walk task list for hangup event
///
///    * ->siglock to protect ->signal/->sighand
fn __tty_hangup(tty: *mut tty_struct, exit_session: i32) {
    let mut cons_filp: *mut file = core::ptr::null_mut::<file>();
    let mut filp: *mut file = core::ptr::null_mut();
    let mut f: *mut file = core::ptr::null_mut();
    let mut r#priv: *mut tty_file_private = core::ptr::null_mut();
    let mut closecount: i32 = 0;
    let mut refs: i32 = 0;
    if ::slate_support::opaque_is_null(tty) {
        return;
    }
    f = tty_release_redirect(tty);
    unsafe { tty_lock(tty) };
    if (unsafe { test_bit!(TTY_HUPPED as i32, core::ptr::addr_of_mut!((*tty).flags)) })
        != 0 {
        unsafe { tty_unlock(tty) };
        return;
    }
    // Some console devices aren't actually hung up for technical and
    // historical reasons, which can lead to indefinite interruptible
    // sleep in n_tty_read().  The following explicitly tells
    // n_tty_read() to abort readers.
    set_bit(TTY_HUPPING as i64, unsafe { core::ptr::addr_of_mut!((*tty).flags) });
    // inuse_filps is protected by the single tty lock,
    // this really needs to change if we want to flush the
    // workqueue with the lock held.
    check_tty_count(tty, c"tty_hangup".as_ptr() as *const u8);
    spin_lock(unsafe { core::ptr::addr_of_mut!((*tty).files_lock) });
    // This breaks for file handles being sent over AF_UNIX sockets ?
    r#priv = unsafe { list_first_entry!(core::ptr::addr_of_mut!((*tty).tty_files)) };
    while (unsafe {
        list_entry_is_head!(r#priv, core::ptr::addr_of_mut!((*tty).tty_files), list)
    }) == 0 {
        filp = unsafe { (*r#priv).file };
        if (unsafe { (*(*filp).f_op).write_iter }) == Some(redirected_tty_write) {
            cons_filp = filp;
        }
        if (unsafe { (*(*filp).f_op).write_iter }) == Some(tty_write) {
            closecount = closecount.wrapping_add(1);
            __tty_fasync(-1i32, filp, 0i32); // can't block
            unsafe {
                (*filp).f_op = core::ptr::addr_of!(hung_up_tty_fops.0);
            }
        }
        r#priv = list_next_entry__3!(r#priv, list);
    }
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*tty).files_lock) });
    refs = unsafe { tty_signal_session_leader(tty, exit_session) };
    // Account for the p->signal references we killed
    loop {
        let __v4: i32 = refs;
        refs = __v4.wrapping_sub(1);
        if __v4 == 0 {
            break;
        }
        tty_kref_put(tty);
    }
    unsafe { tty_ldisc_hangup(tty, !::slate_support::opaque_is_null(cons_filp)) };
    unsafe {
        wake_up_interruptible!(core::ptr::addr_of_mut!((*tty).break_wait));
    }
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*tty).ctrl.lock) });
    clear_bit(TTY_THROTTLED as i64, unsafe { core::ptr::addr_of_mut!((*tty).flags) });
    clear_bit(
        TTY_DO_WRITE_WAKEUP as i64,
        unsafe { core::ptr::addr_of_mut!((*tty).flags) },
    );
    unsafe { put_pid((*tty).ctrl.session) };
    unsafe { put_pid((*tty).ctrl.pgrp) };
    unsafe {
        (*tty).ctrl.session = core::ptr::null_mut::<pid>();
        (*tty).ctrl.pgrp = core::ptr::null_mut::<pid>();
        (*tty).ctrl.pktstatus = 0;
    }
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*tty).ctrl.lock) });
    // If one of the devices matches a console pointer, we
    // cannot just call hangup() because that will cause
    // tty->count and state->count to go out of sync.
    // So we just call close() the right number of times.
    if !::slate_support::opaque_is_null(cons_filp) {
        if (unsafe { (*(*tty).ops).close }) != None {
            for n in 0..closecount {
                unsafe { (*(*tty).ops).close.unwrap()(tty, cons_filp) };
            }
        }
    } else {
        if (unsafe { (*(*tty).ops).hangup }) != None {
            unsafe { (*(*tty).ops).hangup.unwrap()(tty) };
        }
    }
    // We don't want to have driver/ldisc interactions beyond the ones
    // we did here. The driver layer expects no calls after ->hangup()
    // from the ldisc side, which is now guaranteed.
    set_bit(TTY_HUPPED as i64, unsafe { core::ptr::addr_of_mut!((*tty).flags) });
    clear_bit(TTY_HUPPING as i64, unsafe { core::ptr::addr_of_mut!((*tty).flags) });
    unsafe { tty_unlock(tty) };
    if !::slate_support::opaque_is_null(f) {
        unsafe { fput(f) };
    }
}

#[unsafe(link_section = ".text.slate_distinct.tty_io.do_tty_hangup")]
extern "C" fn do_tty_hangup(work: *mut work_struct) {
    let tty: *mut tty_struct = container_of__4!(work, tty_struct);
    __tty_hangup(tty, 0i32);
}

/// tty_hangup - trigger a hangup event
/// @tty: tty to hangup
///
/// A carrier loss (virtual or otherwise) has occurred on @tty. Schedule a
/// hangup sequence to run after this event.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_hangup")]
extern "C" fn tty_hangup(tty: *mut tty_struct) {
    tty_debug_hangup!();
    schedule_work(unsafe { core::ptr::addr_of_mut!((*tty).hangup_work) });
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_hangup_628: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct)>, *mut ()>(
        Some(tty_hangup),
    )
};

/// tty_vhangup - process vhangup
/// @tty: tty to hangup
///
/// The user has asked via system call for the terminal to be hung up. We do
/// this synchronously so that when the syscall returns the process is complete.
/// That guarantee is necessary for security reasons.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_vhangup")]
extern "C" fn tty_vhangup(tty: *mut tty_struct) {
    tty_debug_hangup!();
    __tty_hangup(tty, 0i32);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_vhangup_629: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct)>, *mut ()>(
        Some(tty_vhangup),
    )
};

/// tty_vhangup_self - process vhangup for own ctty
///
/// Perform a vhangup on the current controlling tty
#[unsafe(no_mangle)]
extern "C" fn tty_vhangup_self() {
    let mut tty: *mut tty_struct = core::ptr::null_mut();
    tty = unsafe { get_current_tty() };
    if !::slate_support::opaque_is_null(tty) {
        tty_vhangup(tty);
        tty_kref_put(tty);
    }
}

/// tty_vhangup_session - hangup session leader exit
/// @tty: tty to hangup
///
/// The session leader is exiting and hanging up its controlling terminal.
/// Every process in the foreground process group is signalled %SIGHUP.
///
/// We do this synchronously so that when the syscall returns the process is
/// complete. That guarantee is necessary for security reasons.
#[unsafe(no_mangle)]
extern "C" fn tty_vhangup_session(tty: *mut tty_struct) {
    tty_debug_hangup!();
    __tty_hangup(tty, 1i32);
}

/// tty_hung_up_p - was tty hung up
/// @filp: file pointer of tty
///
/// Return: true if the tty has been subject to a vhangup or a carrier loss
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_hung_up_p")]
extern "C" fn tty_hung_up_p(filp: *mut file) -> i32 {
    (!::slate_support::opaque_is_null(filp)
        && (unsafe { (*filp).f_op }) == core::ptr::addr_of!(hung_up_tty_fops.0)) as i32
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_hung_up_p_630: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut file) -> i32>, *mut ()>(
        Some(tty_hung_up_p),
    )
};

#[unsafe(no_mangle)]
extern "C" fn __stop_tty(tty: *mut tty_struct) {
    if unsafe { (*tty).flow.stopped } {
        return;
    }
    unsafe {
        (*tty).flow.stopped = true;
    }
    if (unsafe { (*(*tty).ops).stop }) != None {
        unsafe { (*(*tty).ops).stop.unwrap()(tty) };
    }
}

/// stop_tty - propagate flow control
/// @tty: tty to stop
///
/// Perform flow control to the driver. May be called on an already stopped
/// device and will not re-call the &tty_driver->stop() method.
///
/// This functionality is used by both the line disciplines for halting incoming
/// flow and by the driver. It may therefore be called from any context, may be
/// under the tty %atomic_write_lock but not always.
///
/// Locking:
/// 	flow.lock
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.stop_tty")]
extern "C" fn stop_tty(tty: *mut tty_struct) {
    let mut __UNIQUE_ID_guard_631: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        unsafe { core::ptr::addr_of_mut!((*tty).flow.lock) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_631) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_632: *mut __SlateRecord_spinlock_h_642 = unsafe {
        ((core::ptr::addr_of_mut!((*tty).flow.lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_642
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_632)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    __stop_tty(tty);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_stop_tty_633: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct)>, *mut ()>(
        Some(stop_tty),
    )
};

#[unsafe(no_mangle)]
extern "C" fn __start_tty(tty: *mut tty_struct) {
    if !unsafe { (*tty).flow.stopped } || unsafe { (*tty).flow.tco_stopped } {
        return;
    }
    unsafe {
        (*tty).flow.stopped = false;
    }
    if (unsafe { (*(*tty).ops).start }) != None {
        unsafe { (*(*tty).ops).start.unwrap()(tty) };
    }
    tty_wakeup(tty);
}

/// start_tty - propagate flow control
/// @tty: tty to start
///
/// Start a tty that has been stopped if at all possible. If @tty was previously
/// stopped and is now being started, the &tty_driver->start() method is invoked
/// and the line discipline woken.
///
/// Locking:
/// 	flow.lock
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.start_tty")]
extern "C" fn start_tty(tty: *mut tty_struct) {
    let mut __UNIQUE_ID_guard_634: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        unsafe { core::ptr::addr_of_mut!((*tty).flow.lock) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_634) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_635: *mut __SlateRecord_spinlock_h_642 = unsafe {
        ((core::ptr::addr_of_mut!((*tty).flow.lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_642
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_635)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    __start_tty(tty);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_start_tty_636: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct)>, *mut ()>(
        Some(start_tty),
    )
};

fn tty_update_time(tty: *mut tty_struct, mtime: bool) {
    let sec: i64 = unsafe { ktime_get_real_seconds() };
    let mut r#priv: *mut tty_file_private = core::ptr::null_mut();
    let mut __UNIQUE_ID_guard_637: __SlateRecord_spinlock_h_610 = class_spinlock_constructor(
        unsafe { core::ptr::addr_of_mut!((*tty).files_lock) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_637) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_638: *mut __SlateRecord_spinlock_h_610 = unsafe {
        ((core::ptr::addr_of_mut!((*tty).files_lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_610
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_638)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    r#priv = unsafe { list_first_entry!(core::ptr::addr_of_mut!((*tty).tty_files)) };
    while (unsafe {
        list_entry_is_head!(r#priv, core::ptr::addr_of_mut!((*tty).tty_files), list)
    }) == 0 {
        let inode: *mut inode = file_inode(unsafe { (*r#priv).file as *const file });
        let time: timespec64 = if mtime {
            inode_get_mtime(inode as *const inode)
        } else {
            inode_get_atime(inode as *const inode)
        };
        // We only care if the two values differ in anything other than the
        // lower three bits (i.e every 8 seconds).  If so, then we can update
        // the time of the tty device, otherwise it could be construded as a
        // security leak to let userspace know the exact timing of the tty.
        if (sec ^ time.tv_sec) & (!7i32 as i64) != 0 {
            if mtime {
                inode_set_mtime(inode, sec, 0i64);
            } else {
                inode_set_atime(inode, sec, 0i64);
            }
        }
        r#priv = list_next_entry__3!(r#priv, list);
    }
}

// Iterate on the ldisc ->read() function until we've gotten all
// the data the ldisc has for us.
//
// The "cookie" is something that the ldisc read function can fill
// in to let us know that there is more data to be had.
//
// We promise to continue to call the ldisc until it stops returning
// data or clears the cookie. The cookie may be something that the
// ldisc maintains state for and needs to free.
fn iterate_tty_read(
    ld: *mut tty_ldisc,
    tty: *mut tty_struct,
    file: *mut file,
    to: *mut iov_iter,
) -> i64 {
    let mut cookie: *mut () = core::ptr::null_mut::<()>();
    let mut offset: u64 = 0;
    let mut retval: i64 = 0;
    let mut copied: u64 = 0;
    let mut count: u64 = iov_iter_count(to as *const iov_iter);
    let mut kernel_buf: __SlateAlign16<[u8; 64]> = __SlateAlign16([0u8; 64]);
    loop {
        let mut __v0: u64;
        let __UNIQUE_ID_x__639: u64 = count;
        let __UNIQUE_ID_y__640: u64 = core::mem::size_of::<[u8; 64]>() as u64;
        if __types_ok__2!(__UNIQUE_ID_x__639, __UNIQUE_ID_y__640) == 0 {
            unsafe { __compiletime_assert_641() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__639 < __UNIQUE_ID_y__640 {
            __UNIQUE_ID_x__639
        } else {
            __UNIQUE_ID_y__640
        };
        let mut size: i64 = __v0 as i64;
        size = unsafe {
            (*(*ld).ops).read
                .unwrap()(
                tty,
                file,
                kernel_buf.0.as_mut_ptr(),
                size as u64,
                core::ptr::addr_of_mut!(cookie),
                offset,
            )
        };
        if size == 0 {
            break;
        }
        if size < 0 {
            // Did we have an earlier error (ie -EFAULT)?
            if retval == 0 {
                retval = size;
                // -EOVERFLOW means we didn't have enough space
                // for a whole packet, and we shouldn't return
                // a partial result.
                if retval == (EOVERFLOW.wrapping_neg() as i64) {
                    offset = 0;
                }
            }
            break;
        }
        copied = copy_to_iter(kernel_buf.0.as_mut_ptr() as *const (), size as u64, to);
        offset = offset.wrapping_add(copied);
        count = count.wrapping_sub(copied);
        // If the user copy failed, we still need to do another ->read()
        // call if we had a cookie to let the ldisc clear up.
        //
        // But make sure size is zeroed.
        if unlikely!(copied != (size as u64)) != 0 {
            count = 0;
            retval = EFAULT.wrapping_neg() as i64;
        }
        if ::slate_support::opaque_is_null(cookie) {
            break;
        }
    }
    // We always clear tty buffer in case they contained passwords
    memzero_explicit(
        kernel_buf.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 64]>() as u64,
    );
    (if offset != 0 { offset } else { retval as u64 }) as i64
}

/// tty_read - read method for tty device files
/// @iocb: kernel I/O control block
/// @to: destination for the data read
///
/// Perform the read system call function on this terminal device. Checks
/// for hung up devices before calling the line discipline method.
///
/// Locking:
/// 	Locks the line discipline internally while needed. Multiple read calls
/// 	may be outstanding in parallel.
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_read")]
extern "C" fn tty_read(iocb: *mut kiocb, to: *mut iov_iter) -> i64 {
    let file: *mut file = unsafe { (*iocb).ki_filp };
    let inode: *mut inode = file_inode(file as *const file);
    let tty: *mut tty_struct = file_tty(file);
    let mut ld: *mut tty_ldisc = core::ptr::null_mut();
    let mut ret: i64 = 0;
    if tty_paranoia_check(tty, inode, c"tty_read".as_ptr() as *const u8) != 0 {
        return EIO.wrapping_neg() as i64;
    }
    if ::slate_support::opaque_is_null(tty) || tty_io_error(tty) {
        return EIO.wrapping_neg() as i64;
    }
    // We want to wait for the line discipline to sort out in this
    // situation.
    ld = unsafe { tty_ldisc_ref_wait(tty) };
    if ::slate_support::opaque_is_null(ld) {
        return hung_up_tty_read(iocb, to);
    }
    ret = EIO.wrapping_neg() as i64;
    if (unsafe { (*(*ld).ops).read }) != None {
        ret = iterate_tty_read(ld, tty, file, to);
    }
    unsafe { tty_ldisc_deref(ld) };
    if ret > 0 {
        tty_update_time(tty, false);
    }
    ret
}

#[unsafe(no_mangle)]
extern "C" fn tty_write_unlock(tty: *mut tty_struct) {
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*tty).atomic_write_lock)) };
    unsafe {
        wake_up_interruptible_poll!(
            core::ptr::addr_of_mut!((*tty).write_wait),
            EPOLLOUT
        );
    }
}

#[unsafe(no_mangle)]
extern "C" fn tty_write_lock(tty: *mut tty_struct, ndelay: bool) -> i32 {
    if (unsafe { mutex_trylock(core::ptr::addr_of_mut!((*tty).atomic_write_lock)) })
        == 0 {
        if ndelay {
            return EAGAIN.wrapping_neg();
        }
        if (unsafe {
            mutex_lock_interruptible(core::ptr::addr_of_mut!((*tty).atomic_write_lock))
        }) != 0 {
            return ERESTARTSYS.wrapping_neg();
        }
    }
    0
}

// Split writes up in sane blocksizes to avoid
// denial-of-service type attacks
fn iterate_tty_write(
    ld: *mut tty_ldisc,
    tty: *mut tty_struct,
    file: *mut file,
    from: *mut iov_iter,
) -> i64 {
    let mut chunk: u64 = 0;
    let mut count: u64 = iov_iter_count(from as *const iov_iter);
    let mut ret: i64 = 0;
    let mut written: i64 = 0;
    ret = tty_write_lock(tty, (unsafe { (*file).f_flags }) & (O_NDELAY as u32) != 0)
        as i64;
    if ret < 0 {
        return ret;
    }
    // We chunk up writes into a temporary buffer. This
    // simplifies low-level drivers immensely, since they
    // don't have locking issues and user mode accesses.
    //
    // But if TTY_NO_WRITE_SPLIT is set, we should use a
    // big chunk-size..
    //
    // The default chunk-size is 2kB, because the NTTY
    // layer has problems with bigger chunks. It will
    // claim to be able to handle more characters than
    // it actually does.
    chunk = 2048;
    if (unsafe {
        test_bit!(TTY_NO_WRITE_SPLIT as i32, core::ptr::addr_of_mut!((*tty).flags))
    }) != 0 {
        chunk = 65536;
    }
    if count < chunk {
        chunk = count;
    }
    // write_buf/write_cnt is protected by the atomic_write_lock mutex
    '__slate_break_1: {
        if (unsafe { (*tty).write_cnt as u64 }) < chunk {
            let mut buf_chunk: *mut u8 = core::ptr::null_mut();
            if chunk < 1024 {
                chunk = 1024;
            }
            let mut __v2: *mut ();
            let mut __v3: *mut ();
            let mut _res: *mut () = core::ptr::null_mut();
            if mem_alloc_profiling_enabled() {
                let mut _old: *mut alloc_tag = core::ptr::null_mut();
                _old = core::ptr::null_mut::<alloc_tag>();
                _res = unsafe {
                    __kvmalloc_node_noprof(
                        chunk,
                        1u64,
                        ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                            | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_RETRY_MAYFAIL_BIT as i32)) as u32),
                        -1i32,
                    )
                };
                alloc_tag_restore!();
            } else {
                _res = unsafe {
                    __kvmalloc_node_noprof(
                        chunk,
                        1u64,
                        ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                            | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_RETRY_MAYFAIL_BIT as i32)) as u32),
                        -1i32,
                    )
                };
            }
            __v3 = _res;
            __v2 = __v3;
            buf_chunk = __v2 as *mut u8;
            if ::slate_support::opaque_is_null(buf_chunk) {
                ret = ENOMEM.wrapping_neg() as i64;
                break '__slate_break_1;
            }
            unsafe { kvfree((*tty).write_buf as *const ()) };
            unsafe {
                (*tty).write_cnt = chunk as i32;
                (*tty).write_buf = buf_chunk;
            }
        }
        // Do the write ..
        loop {
            let mut __v4: u64;
            let __UNIQUE_ID_x__642: u64 = chunk;
            let __UNIQUE_ID_y__643: u64 = count;
            if __types_ok__2!(__UNIQUE_ID_x__642, __UNIQUE_ID_y__643) == 0 {
                unsafe { __compiletime_assert_644() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v4 = if __UNIQUE_ID_x__642 < __UNIQUE_ID_y__643 {
                __UNIQUE_ID_x__642
            } else {
                __UNIQUE_ID_y__643
            };
            let size: u64 = __v4;
            ret = EFAULT.wrapping_neg() as i64;
            if copy_from_iter(unsafe { (*tty).write_buf as *mut () }, size, from)
                != size {
                break;
            }
            ret = unsafe {
                (*(*ld).ops).write
                    .unwrap()(tty, file, (*tty).write_buf as *const u8, size)
            };
            if ret <= 0 {
                break;
            }
            written = written.wrapping_add(ret);
            if (ret as u64) > size {
                break;
            }
            // FIXME! Have Al check this!
            if (ret as u64) != size {
                unsafe { iov_iter_revert(from, size.wrapping_sub(ret as u64)) };
            }
            count = count.wrapping_sub(ret as u64);
            if count == 0 {
                break;
            }
            ret = ERESTARTSYS.wrapping_neg() as i64;
            if signal_pending(get_current()) != 0 {
                break;
            }
            cond_resched!();
        }
        if written != 0 {
            tty_update_time(tty, true);
            ret = written;
        }
    }
    tty_write_unlock(tty);
    ret
}

fn file_tty_write(file: *mut file, iocb: *mut kiocb, from: *mut iov_iter) -> i64 {
    let tty: *mut tty_struct = file_tty(file);
    let mut ld: *mut tty_ldisc = core::ptr::null_mut();
    let mut ret: i64 = 0;
    if tty_paranoia_check(
        tty,
        file_inode(file as *const file),
        c"tty_write".as_ptr() as *const u8,
    ) != 0 {
        return EIO.wrapping_neg() as i64;
    }
    if ::slate_support::opaque_is_null(tty) || (unsafe { (*(*tty).ops).write }) == None
        || tty_io_error(tty) {
        return EIO.wrapping_neg() as i64;
    }
    // Short term debug to catch buggy drivers
    if (unsafe { (*(*tty).ops).write_room }) == None {
        printk__3!(
            c"\x013%s %s: missing write_room method\n".as_ptr() as *mut u8,
            tty_driver_name(tty as *const tty_struct),
            tty_name(tty as *const tty_struct)
        );
    }
    ld = unsafe { tty_ldisc_ref_wait(tty) };
    if ::slate_support::opaque_is_null(ld) {
        return hung_up_tty_write(iocb, from);
    }
    if (unsafe { (*(*ld).ops).write }) == None {
        ret = EIO.wrapping_neg() as i64;
    } else {
        ret = iterate_tty_write(ld, tty, file, from);
    }
    unsafe { tty_ldisc_deref(ld) };
    ret
}

/// tty_write - write method for tty device file
/// @iocb: kernel I/O control block
/// @from: iov_iter with data to write
///
/// Write data to a tty device via the line discipline.
///
/// Locking:
/// 	Locks the line discipline as required
/// 	Writes to the tty driver are serialized by the atomic_write_lock
/// 	and are then processed in chunks to the device. The line
/// 	discipline write method will not be invoked in parallel for
/// 	each device.
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_write")]
extern "C" fn tty_write(iocb: *mut kiocb, from: *mut iov_iter) -> i64 {
    file_tty_write(unsafe { (*iocb).ki_filp }, iocb, from)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.redirected_tty_write")]
extern "C" fn redirected_tty_write(iocb: *mut kiocb, iter: *mut iov_iter) -> i64 {
    let mut p: *mut file = core::ptr::null_mut::<file>();
    spin_lock(core::ptr::addr_of_mut!(redirect_lock));
    if !::slate_support::opaque_is_null(unsafe { redirect }) {
        p = get_file(unsafe { redirect });
    }
    spin_unlock(core::ptr::addr_of_mut!(redirect_lock));
    // We know the redirected tty is just another tty, we can
    // call file_tty_write() directly with that file pointer.
    if !::slate_support::opaque_is_null(p) {
        let mut res: i64 = 0;
        res = file_tty_write(p, iocb, iter);
        unsafe { fput(p) };
        return res;
    }
    tty_write(iocb, iter)
}

/// tty_send_xchar - send priority character
/// @tty: the tty to send to
/// @ch: xchar to send
///
/// Send a high priority character to the tty even if stopped.
///
/// Locking: none for xchar method, write ordering for write method.
#[unsafe(no_mangle)]
extern "C" fn tty_send_xchar(tty: *mut tty_struct, mut ch: u8) -> i32 {
    let was_stopped: bool = unsafe { (*tty).flow.stopped };
    if (unsafe { (*(*tty).ops).send_xchar }) != None {
        unsafe { down_read(core::ptr::addr_of_mut!((*tty).termios_rwsem)) };
        unsafe { (*(*tty).ops).send_xchar.unwrap()(tty, ch) };
        unsafe { up_read(core::ptr::addr_of_mut!((*tty).termios_rwsem)) };
        return 0;
    }
    if tty_write_lock(tty, false) < 0 {
        return ERESTARTSYS.wrapping_neg();
    }
    unsafe { down_read(core::ptr::addr_of_mut!((*tty).termios_rwsem)) };
    if was_stopped {
        start_tty(tty);
    }
    unsafe {
        (*(*tty).ops).write.unwrap()(tty, core::ptr::addr_of_mut!(ch) as *const u8, 1u64)
    };
    if was_stopped {
        stop_tty(tty);
    }
    unsafe { up_read(core::ptr::addr_of_mut!((*tty).termios_rwsem)) };
    tty_write_unlock(tty);
    0
}

/// pty_line_name - generate name for a pty
/// @driver: the tty driver in use
/// @index: the minor number
/// @p: output buffer of at least 6 bytes
///
/// Generate a name from a @driver reference and write it to the output buffer
/// @p.
///
/// Locking: None
fn pty_line_name(driver: *mut tty_driver, index: i32, p: *mut u8) {
    let i: i32 = index.wrapping_add(unsafe { (*driver).name_base });
    // ->name is initialized to "ttyp", but "tty" is expected
    unsafe {
        sprintf(
            p,
            c"%s%c%x".as_ptr() as *const u8,
            if (*driver).subtype == PTY_TYPE_SLAVE {
                c"tty".as_ptr() as *const u8
            } else {
                (*driver).name
            },
            ptychar.0[(i >> 4i32 & 0xf) as usize] as i32,
            i & 0xf,
        )
    };
}

static ptychar: __SlateAlign16<[u8; 17]> = __SlateAlign16(*b"pqrstuvwxyzabcde\0");

/// tty_line_name - generate name for a tty
/// @driver: the tty driver in use
/// @index: the minor number
/// @p: output buffer of at least 7 bytes
///
/// Generate a name from a @driver reference and write it to the output buffer
/// @p.
///
/// Locking: None
fn tty_line_name(driver: *mut tty_driver, index: i32, p: *mut u8) -> i64 {
    if (unsafe { (*driver).flags }) & (TTY_DRIVER_UNNUMBERED_NODE as u64) != 0 {
        return unsafe { sprintf(p, c"%s".as_ptr() as *const u8, (*driver).name) as i64 };
    } else {
        return unsafe {
            sprintf(
                p,
                c"%s%d".as_ptr() as *const u8,
                (*driver).name,
                index.wrapping_add((*driver).name_base),
            ) as i64
        };
    }
}

/// tty_driver_lookup_tty() - find an existing tty, if any
/// @driver: the driver for the tty
/// @file: file object
/// @idx: the minor number
///
/// Return: the tty, if found. If not found, return %NULL or ERR_PTR() if the
/// driver lookup() method returns an error.
///
/// Locking: tty_mutex must be held. If the tty is found, bump the tty kref.
fn tty_driver_lookup_tty(
    driver: *mut tty_driver,
    file: *mut file,
    idx: i32,
) -> *mut tty_struct {
    let mut tty: *mut tty_struct = core::ptr::null_mut();
    if (unsafe { (*(*driver).ops).lookup }) != None {
        if ::slate_support::opaque_is_null(file) {
            tty = ERR_PTR(EIO.wrapping_neg() as i64) as *mut tty_struct;
        } else {
            tty = unsafe { (*(*driver).ops).lookup.unwrap()(driver, file, idx) };
        }
    } else {
        if (idx as u32) >= unsafe { (*driver).num } {
            return ERR_PTR(EINVAL.wrapping_neg() as i64) as *mut tty_struct;
        }
        tty = unsafe { *(*driver).ttys.wrapping_offset(idx as isize) };
    }
    if !IS_ERR(tty as *const ()) {
        tty_kref_get(tty);
    }
    tty
}

/// tty_init_termios - helper for termios setup
/// @tty: the tty to set up
///
/// Initialise the termios structure for this tty. This runs under the
/// %tty_mutex currently so we can be relaxed about ordering.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_init_termios")]
extern "C" fn tty_init_termios(tty: *mut tty_struct) {
    let mut tp: *mut ktermios = core::ptr::null_mut();
    let idx: i32 = unsafe { (*tty).index };
    if (unsafe { (*(*tty).driver).flags }) & (TTY_DRIVER_RESET_TERMIOS as u64) != 0 {
        unsafe {
            (*tty).termios = (*(*tty).driver).init_termios;
        }
    } else {
        // Check for lazy saved data
        tp = unsafe { *(*(*tty).driver).termios.wrapping_offset(idx as isize) };
        if !::slate_support::opaque_is_null(tp) {
            unsafe {
                (*tty).termios = *tp;
                (*tty).termios.c_line = (*(*tty).driver).init_termios.c_line;
            }
        } else {
            unsafe {
                (*tty).termios = (*(*tty).driver).init_termios;
            }
        }
    }
    // Compatibility until drivers always set this
    unsafe {
        (*tty).termios.c_ispeed = tty_termios_input_baud_rate(
            core::ptr::addr_of_mut!((*tty).termios) as *const ktermios,
        );
        (*tty).termios.c_ospeed = tty_termios_baud_rate(
            core::ptr::addr_of_mut!((*tty).termios) as *const ktermios,
        );
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_init_termios_645: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct)>, *mut ()>(
        Some(tty_init_termios),
    )
};

/// tty_standard_install - usual tty->ops->install
/// @driver: the driver for the tty
/// @tty: the tty
///
/// If the @driver overrides @tty->ops->install, it still can call this function
/// to perform the standard install operations.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_standard_install")]
extern "C" fn tty_standard_install(
    driver: *mut tty_driver,
    tty: *mut tty_struct,
) -> i32 {
    tty_init_termios(tty);
    tty_driver_kref_get(driver);
    unsafe {
        (*tty).count = (*tty).count.wrapping_add(1);
        *(*driver).ttys.wrapping_offset((*tty).index as isize) = tty;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_standard_install_646: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_driver, *mut tty_struct) -> i32>, *mut ()>(
        Some(tty_standard_install),
    )
};

/// tty_driver_install_tty() - install a tty entry in the driver
/// @driver: the driver for the tty
/// @tty: the tty
///
/// Install a tty object into the driver tables. The @tty->index field will be
/// set by the time this is called. This method is responsible for ensuring any
/// need additional structures are allocated and configured.
///
/// Locking: tty_mutex for now
fn tty_driver_install_tty(driver: *mut tty_driver, tty: *mut tty_struct) -> i32 {
    if (unsafe { (*(*driver).ops).install }) != None {
        unsafe { (*(*driver).ops).install.unwrap()(driver, tty) }
    } else {
        tty_standard_install(driver, tty)
    }
}

/// tty_driver_remove_tty() - remove a tty from the driver tables
/// @driver: the driver for the tty
/// @tty: tty to remove
///
/// Remove a tty object from the driver tables. The tty->index field will be set
/// by the time this is called.
///
/// Locking: tty_mutex for now
fn tty_driver_remove_tty(driver: *mut tty_driver, tty: *mut tty_struct) {
    if (unsafe { (*(*driver).ops).remove }) != None {
        unsafe { (*(*driver).ops).remove.unwrap()(driver, tty) };
    } else {
        unsafe {
            *(*driver).ttys.wrapping_offset((*tty).index as isize) = core::ptr::null_mut::<tty_struct>();
        }
    }
}

/// tty_reopen() - fast re-open of an open tty
/// @tty: the tty to open
///
/// Re-opens on master ptys are not allowed and return -%EIO.
///
/// Locking: Caller must hold tty_lock
/// Return: 0 on success, -errno on error.
fn tty_reopen(tty: *mut tty_struct) -> i32 {
    let driver: *mut tty_driver = unsafe { (*tty).driver };
    let mut ld: *mut tty_ldisc = core::ptr::null_mut();
    let mut retval: i32 = 0;
    if (unsafe { (*driver).r#type }) == TTY_DRIVER_TYPE_PTY
        && (unsafe { (*driver).subtype }) == PTY_TYPE_MASTER {
        return EIO.wrapping_neg();
    }
    if (unsafe { (*tty).count }) == 0 {
        return EAGAIN.wrapping_neg();
    }
    let __v0: i32 = if true
        && unsafe {
            __slate_intrinsic_1cfe0293d0a2af8d(
                (core::ptr::addr_of_mut!((*tty).flags) as u64) != 0,
            )
        } && (unsafe { core::ptr::addr_of_mut!((*tty).flags) as u64 }) != 0
        && unsafe {
            __slate_intrinsic_f217c4720f04f6db(
                *(core::ptr::addr_of_mut!((*tty).flags) as *const u64),
            )
        } {
        const_test_bit(
            TTY_EXCLUSIVE as u64,
            unsafe { core::ptr::addr_of_mut!((*tty).flags) as *const u64 },
        ) as i32
    } else {
        _test_bit(
            TTY_EXCLUSIVE as u64,
            unsafe { core::ptr::addr_of_mut!((*tty).flags) as *const u64 },
        ) as i32
    };
    if __v0 != 0 && !unsafe { capable(CAP_SYS_ADMIN) } {
        return EBUSY.wrapping_neg();
    }
    ld = unsafe { tty_ldisc_ref_wait(tty) };
    if !::slate_support::opaque_is_null(ld) {
        unsafe { tty_ldisc_deref(ld) };
    } else {
        retval = unsafe { tty_ldisc_lock(tty, 5i32.wrapping_mul(HZ) as u64) };
        if retval != 0 {
            return retval;
        }
        if ::slate_support::opaque_is_null(unsafe { (*tty).ldisc }) {
            retval = unsafe { tty_ldisc_reinit(tty, (*tty).termios.c_line as i32) };
        }
        unsafe { tty_ldisc_unlock(tty) };
    }
    if retval == 0 {
        unsafe {
            (*tty).count = (*tty).count.wrapping_add(1);
        }
    }
    retval
}

/// tty_init_dev - initialise a tty device
/// @driver: tty driver we are opening a device on
/// @idx: device index
///
/// Prepare a tty device. This may not be a "new" clean device but could also be
/// an active device. The pty drivers require special handling because of this.
///
/// Locking:
/// 	The function is called under the tty_mutex, which protects us from the
/// 	tty struct or driver itself going away.
///
/// On exit the tty device has the line discipline attached and a reference
/// count of 1. If a pair was created for pty/tty use and the other was a pty
/// master then it too has a reference count of 1.
///
/// WSH 06/09/97: Rewritten to remove races and properly clean up after a failed
/// open. The new code protects the open with a mutex, so it's really quite
/// straightforward. The mutex locking can probably be relaxed for the (most
/// common) case of reopening a tty.
///
/// Return: new tty structure
#[unsafe(no_mangle)]
extern "C" fn tty_init_dev(driver: *mut tty_driver, idx: i32) -> *mut tty_struct {
    let mut tty: *mut tty_struct = core::ptr::null_mut();
    let mut retval: i32 = 0;
    // First time open is complex, especially for PTY devices.
    // This code guarantees that either everything succeeds and the
    // TTY is ready for operation, or else the table slots are vacated
    // and the allocated memory released.  (Except that the termios
    // may be retained.)
    if !unsafe { try_module_get((*driver).owner) } {
        return ERR_PTR(ENODEV.wrapping_neg() as i64) as *mut tty_struct;
    }
    tty = alloc_tty_struct(driver, idx);
    '__slate_break_0: {
        '__slate_break_1: {
            if ::slate_support::opaque_is_null(tty) {
                retval = ENOMEM.wrapping_neg();
            } else {
                unsafe { tty_lock(tty) };
                retval = tty_driver_install_tty(driver, tty);
                if retval >= 0 {
                    if ::slate_support::opaque_is_null(unsafe { (*tty).port }) {
                        unsafe {
                            (*tty).port = *(*driver).ports.wrapping_offset(idx as isize);
                        }
                    }
                    let mut __v2: i32;
                    let rtn: bool = ::slate_support::opaque_is_null(
                        unsafe { (*tty).port },
                    );
                    if ((rtn && __ratelimit__3!(core::ptr::addr_of_mut!(_rs__1389)) != 0)
                        as i64) != 0 {
                        let __ret_warn_on: i32 = rtn as i32;
                        if unlikely__2!(__ret_warn_on) != 0 {
                            let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
                                | 1i32 << 4i32;
                            unsafe {
                                __WARN_validate_printf(
                                    c"%s: %s driver does not set tty->port. This would crash the kernel. Fix the driver!\n"
                                        .as_ptr() as *const u8,
                                    c"tty_init_dev".as_ptr() as *mut u8,
                                    (*(*tty).driver).name,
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
                                    sym __slate_asm_string_tty_init_dev_5,
                                    sym __slate_asm_string_tty_init_dev_6,
                                    const 1391i32,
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
                                    c"tty_init_dev".as_ptr() as *mut u8,
                                    (*(*tty).driver).name,
                                )
                            };
                            unsafe {
                                core::arch::asm!("", options(att_syntax));
                            }
                        }
                        (__ret_warn_on != 0) as i64;
                    }
                    __v2 = rtn as i32;
                    if __v2 != 0 {
                        retval = EINVAL.wrapping_neg();
                        break '__slate_break_0;
                    }
                    retval = unsafe {
                        tty_ldisc_lock(tty, 5i32.wrapping_mul(HZ) as u64)
                    };
                    if retval != 0 {
                        break '__slate_break_0;
                    }
                    unsafe {
                        (*(*tty).port).itty = tty;
                    }
                    // Structures all installed ... call the ldisc open routines.
                    // If we fail here just call release_tty to clean up.  No need
                    // to decrement the use counts, as release_tty doesn't care.
                    retval = unsafe { tty_ldisc_setup(tty, (*tty).link) };
                    if retval != 0 {
                        break '__slate_break_1;
                    }
                    unsafe { tty_ldisc_unlock(tty) };
                    // Return the tty locked so that it cannot vanish under the caller
                    return tty;
                }
                unsafe { tty_unlock(tty) };
                free_tty_struct(tty);
            }
            unsafe { module_put((*driver).owner) };
            return ERR_PTR(retval as i64) as *mut tty_struct;
            // call the tty release_tty routine to clean out this slot
        }
        unsafe { tty_ldisc_unlock(tty) };
        if __ratelimit__3!(core::ptr::addr_of_mut!(_rs__1423)) != 0 {
            printk__4!(
                c"\x016%s %s: ldisc open failed (%d), clearing slot %d\n".as_ptr()
                    as *mut u8,
                tty_driver_name(tty as *const tty_struct),
                tty_name(tty as *const tty_struct),
                retval,
                idx
            );
        }
    }
    unsafe { tty_unlock(tty) };
    release_tty(tty, idx);
    ERR_PTR(retval as i64) as *mut tty_struct
}

static mut _rs__1389: ratelimit_state = ratelimit_state {
    lock: raw_spinlock {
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
    interval: 5i32.wrapping_mul(1000i32),
    burst: 10i32,
    flags: 0u32,
    ..ratelimit_state::ZERO
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_647: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

static mut _rs__1423: ratelimit_state = ratelimit_state {
    lock: raw_spinlock {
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
    interval: 5i32.wrapping_mul(1000i32),
    burst: 10i32,
    flags: 0u32,
    ..ratelimit_state::ZERO
};

/// tty_save_termios() - save tty termios data in driver table
/// @tty: tty whose termios data to save
///
/// Locking: Caller guarantees serialisation with tty_init_termios().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_save_termios")]
extern "C" fn tty_save_termios(tty: *mut tty_struct) {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut tp: *mut ktermios = core::ptr::null_mut();
    let idx: i32 = unsafe { (*tty).index };
    // If the port is going to reset then it has no termios to save
    if (unsafe { (*(*tty).driver).flags }) & (TTY_DRIVER_RESET_TERMIOS as u64) != 0 {
        return;
    }
    // Stash the termios data
    tp = unsafe { *(*(*tty).driver).termios.wrapping_offset(idx as isize) };
    if ::slate_support::opaque_is_null(tp) {
        let mut __v0: *mut ktermios;
        let __obj_size: u64 = size_mul(core::mem::size_of::<ktermios>() as u64, 1u64);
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
        __v0 = __v1 as *mut ktermios;
        tp = __v0;
        if ::slate_support::opaque_is_null(tp) {
            return;
        }
        unsafe {
            *(*(*tty).driver).termios.wrapping_offset(idx as isize) = tp;
        }
    }
    unsafe {
        *tp = (*tty).termios;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_save_termios_648: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct)>, *mut ()>(
        Some(tty_save_termios),
    )
};

/// tty_flush_works - flush all works of a tty/pty pair
/// @tty: tty device to flush works for (or either end of a pty pair)
///
/// Sync flush all works belonging to @tty (and the 'other' tty).
fn tty_flush_works(tty: *mut tty_struct) {
    unsafe { flush_work(core::ptr::addr_of_mut!((*tty).SAK_work)) };
    unsafe { flush_work(core::ptr::addr_of_mut!((*tty).hangup_work)) };
    if !::slate_support::opaque_is_null(unsafe { (*tty).link }) {
        unsafe { flush_work(core::ptr::addr_of_mut!((*(*tty).link).SAK_work)) };
        unsafe { flush_work(core::ptr::addr_of_mut!((*(*tty).link).hangup_work)) };
    }
}

/// release_one_tty - release tty structure memory
/// @work: work of tty we are obliterating
///
/// Releases memory associated with a tty structure, and clears out the
/// driver table slots. This function is called when a device is no longer
/// in use. It also gets called when setup of a device fails.
///
/// Locking:
/// 	takes the file list lock internally when working on the list of ttys
/// 	that the driver keeps.
///
/// This method gets called from a work queue so that the driver private
/// cleanup ops can sleep (needed for USB at least)
#[unsafe(link_section = ".text.slate_distinct.tty_io.release_one_tty")]
extern "C" fn release_one_tty(work: *mut work_struct) {
    let tty: *mut tty_struct = container_of__4!(work, tty_struct);
    let driver: *mut tty_driver = unsafe { (*tty).driver };
    let owner: *mut module = unsafe { (*driver).owner };
    if (unsafe { (*(*tty).ops).cleanup }) != None {
        unsafe { (*(*tty).ops).cleanup.unwrap()(tty) };
    }
    tty_driver_kref_put(driver);
    unsafe { module_put(owner) };
    spin_lock(unsafe { core::ptr::addr_of_mut!((*tty).files_lock) });
    list_del_init(unsafe { core::ptr::addr_of_mut!((*tty).tty_files) });
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*tty).files_lock) });
    unsafe { put_pid((*tty).ctrl.pgrp) };
    unsafe { put_pid((*tty).ctrl.session) };
    free_tty_struct(tty);
}

#[unsafe(link_section = ".text.slate_distinct.tty_io.queue_release_one_tty")]
extern "C" fn queue_release_one_tty(kref: *mut kref) {
    let mut __slate_compound_1: __SlateRecord_types_h_195 = unsafe {
        core::mem::zeroed()
    };
    let tty: *mut tty_struct = container_of__6!(kref, tty_struct);
    // The hangup queue is now free so we can reuse it rather than
    // waste a chunk of memory for each port.
    __init_work(unsafe { core::ptr::addr_of_mut!((*tty).hangup_work) }, 0i32);
    unsafe {
        (*core::ptr::addr_of_mut!((*tty).hangup_work)).data = *{
            __slate_compound_1 = __SlateRecord_types_h_195 {
                counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32)).wrapping_sub(1)
                    << (WORK_OFFQ_POOL_SHIFT as i32)) as i64,
            };
            core::ptr::addr_of_mut!(__slate_compound_1)
        };
    }
    INIT_LIST_HEAD(
        unsafe {
            core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*tty).hangup_work)).entry)
        },
    );
    unsafe {
        (*core::ptr::addr_of_mut!((*tty).hangup_work)).func = Some(release_one_tty);
    }
    schedule_work(unsafe { core::ptr::addr_of_mut!((*tty).hangup_work) });
}

static mut __key__1518: lock_class_key = lock_class_key::ZERO;

/// tty_kref_put - release a tty kref
/// @tty: tty device
///
/// Release a reference to the @tty device and if need be let the kref layer
/// destruct the object for us.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_kref_put")]
extern "C" fn tty_kref_put(tty: *mut tty_struct) {
    if !::slate_support::opaque_is_null(tty) {
        kref_put(
            unsafe { core::ptr::addr_of_mut!((*tty).kref) },
            Some(queue_release_one_tty),
        );
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_kref_put_649: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct)>, *mut ()>(
        Some(tty_kref_put),
    )
};

/// release_tty - release tty structure memory
/// @tty: tty device release
/// @idx: index of the tty device release
///
/// Release both @tty and a possible linked partner (think pty pair),
/// and decrement the refcount of the backing module.
///
/// Locking:
/// 	tty_mutex
/// 	takes the file list lock internally when working on the list of ttys
/// 	that the driver keeps.
fn release_tty(tty: *mut tty_struct, idx: i32) {
    // This should always be true but check for the moment
    let __ret_warn_on: i32 = ((unsafe { (*tty).index }) != idx) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "650: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 650b - ., 3; .popsection\n# {0}",
                const 650i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_release_tty_0,
                sym __slate_asm_string_release_tty_1,
                const 1552i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "651: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 651b - ., 4; .popsection\n# {0}",
                const 651i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let __ret_warn_on: i32 = !unsafe {
        mutex_is_locked(core::ptr::addr_of_mut!(tty_mutex))
    } as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "652: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 652b - ., 3; .popsection\n# {0}",
                const 652i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_release_tty_2,
                sym __slate_asm_string_release_tty_3,
                const 1553i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "653: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 653b - ., 4; .popsection\n# {0}",
                const 653i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if (unsafe { (*(*tty).ops).shutdown }) != None {
        unsafe { (*(*tty).ops).shutdown.unwrap()(tty) };
    }
    tty_save_termios(tty);
    tty_driver_remove_tty(unsafe { (*tty).driver }, tty);
    if !::slate_support::opaque_is_null(unsafe { (*tty).port }) {
        unsafe {
            (*(*tty).port).itty = core::ptr::null_mut::<tty_struct>();
        }
    }
    if !::slate_support::opaque_is_null(unsafe { (*tty).link }) {
        unsafe {
            (*(*(*tty).link).port).itty = core::ptr::null_mut::<tty_struct>();
        }
    }
    if !::slate_support::opaque_is_null(unsafe { (*tty).port }) {
        unsafe { tty_buffer_cancel_work((*tty).port) };
    }
    if !::slate_support::opaque_is_null(unsafe { (*tty).link }) {
        unsafe { tty_buffer_cancel_work((*(*tty).link).port) };
    }
    tty_kref_put(unsafe { (*tty).link });
    tty_kref_put(tty);
}

/// tty_release_checks - check a tty before real release
/// @tty: tty to check
/// @idx: index of the tty
///
/// Performs some paranoid checking before true release of the @tty. This is a
/// no-op unless %TTY_PARANOIA_CHECK is defined.
fn tty_release_checks(tty: *mut tty_struct, idx: i32) -> i32 {
    if idx < 0 || (idx as u32) >= unsafe { (*(*tty).driver).num } {
        no_printk!(
            c"\x017%s %s: bad idx %d\n".as_ptr() as *mut u8,
            tty_driver_name(tty as *const tty_struct),
            tty_name(tty as *const tty_struct),
            idx
        );
        return -1;
    }
    // not much to check for devpts
    if (unsafe { (*(*tty).driver).flags }) & (TTY_DRIVER_DEVPTS_MEM as u64) != 0 {
        return 0;
    }
    if tty != unsafe { *(*(*tty).driver).ttys.wrapping_offset(idx as isize) } {
        unsafe {
            no_printk!(
                c"\x017%s %s: bad driver table[%d] = %p\n".as_ptr() as *mut u8,
                tty_driver_name(tty as *const tty_struct),
                tty_name(tty as *const tty_struct),
                idx,
                *(*(*tty).driver).ttys.wrapping_offset(idx as isize)
            );
        }
        return -1;
    }
    if !::slate_support::opaque_is_null(unsafe { (*(*tty).driver).other }) {
        let o_tty: *mut tty_struct = unsafe { (*tty).link };
        if o_tty
            != unsafe { *(*(*(*tty).driver).other).ttys.wrapping_offset(idx as isize) } {
            unsafe {
                no_printk!(
                    c"\x017%s %s: bad other table[%d] = %p\n".as_ptr() as *mut u8,
                    tty_driver_name(tty as *const tty_struct),
                    tty_name(tty as *const tty_struct),
                    idx,
                    *(*(*(*tty).driver).other).ttys.wrapping_offset(idx as isize)
                );
            }
            return -1;
        }
        if (unsafe { (*o_tty).link }) != tty {
            unsafe {
                no_printk!(
                    c"\x017%s %s: bad link = %p\n".as_ptr() as *mut u8,
                    tty_driver_name(tty as *const tty_struct),
                    tty_name(tty as *const tty_struct),
                    (*o_tty).link
                );
            }
            return -1;
        }
    }
    0
}

/// tty_kclose - closes tty opened by tty_kopen
/// @tty: tty device
///
/// Performs the final steps to release and free a tty device. It is the same as
/// tty_release_struct() except that it also resets %TTY_PORT_KOPENED flag on
/// @tty->port.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_kclose")]
extern "C" fn tty_kclose(tty: *mut tty_struct) {
    // Ask the line discipline code to release its structures
    unsafe { tty_ldisc_release(tty) };
    // Wait for pending work before tty destruction commences
    tty_flush_works(tty);
    tty_debug_hangup!();
    // The release_tty function takes care of the details of clearing
    // the slots and preserving the termios structure.
    unsafe { mutex_lock(core::ptr::addr_of_mut!(tty_mutex)) };
    tty_port_set_kopened(unsafe { (*tty).port }, false);
    release_tty(tty, unsafe { (*tty).index });
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(tty_mutex)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_kclose_654: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct)>, *mut ()>(
        Some(tty_kclose),
    )
};

/// tty_release_struct - release a tty struct
/// @tty: tty device
/// @idx: index of the tty
///
/// Performs the final steps to release and free a tty device. It is roughly the
/// reverse of tty_init_dev().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_release_struct")]
extern "C" fn tty_release_struct(tty: *mut tty_struct, idx: i32) {
    // Ask the line discipline code to release its structures
    unsafe { tty_ldisc_release(tty) };
    // Wait for pending work before tty destruction commmences
    tty_flush_works(tty);
    tty_debug_hangup!();
    // The release_tty function takes care of the details of clearing
    // the slots and preserving the termios structure.
    unsafe { mutex_lock(core::ptr::addr_of_mut!(tty_mutex)) };
    release_tty(tty, idx);
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(tty_mutex)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_release_struct_655: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct, i32)>, *mut ()>(
        Some(tty_release_struct),
    )
};

/// tty_release - vfs callback for close
/// @inode: inode of tty
/// @filp: file pointer for handle to tty
///
/// Called the last time each file handle is closed that references this tty.
/// There may however be several such references.
///
/// Locking:
/// 	Takes BKL. See tty_release_dev().
///
/// Even releasing the tty structures is a tricky business. We have to be very
/// careful that the structures are all released at the same time, as interrupts
/// might otherwise get the wrong pointers.
///
/// WSH 09/09/97: rewritten to avoid some nasty race conditions that could
/// lead to double frees or releasing memory still in use.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_release")]
extern "C" fn tty_release(inode: *mut inode, filp: *mut file) -> i32 {
    let tty: *mut tty_struct = file_tty(filp);
    let mut o_tty: *mut tty_struct = core::ptr::null_mut::<tty_struct>();
    let mut do_sleep: i32 = 0;
    let mut r#final: bool = false;
    let mut idx: i32 = 0;
    let mut timeout: i64 = 0;
    let mut once: bool = true;
    if tty_paranoia_check(tty, inode, c"tty_release".as_ptr() as *const u8) != 0 {
        return 0;
    }
    unsafe { tty_lock(tty) };
    check_tty_count(tty, c"tty_release".as_ptr() as *const u8);
    __tty_fasync(-1i32, filp, 0i32);
    idx = unsafe { (*tty).index };
    if (unsafe { (*(*tty).driver).r#type }) == TTY_DRIVER_TYPE_PTY
        && (unsafe { (*(*tty).driver).subtype }) == PTY_TYPE_MASTER {
        o_tty = unsafe { (*tty).link };
    }
    if tty_release_checks(tty, idx) != 0 {
        unsafe { tty_unlock(tty) };
        return 0;
    }
    tty_debug_hangup!();
    if (unsafe { (*(*tty).ops).close }) != None {
        unsafe { (*(*tty).ops).close.unwrap()(tty, filp) };
    }
    // If tty is pty master, lock the slave pty (stable lock order)
    unsafe { tty_lock_slave(o_tty) };
    // Sanity check: if tty->count is going to zero, there shouldn't be
    // any waiters on tty->read_wait or tty->write_wait.  We test the
    // wait queues and kick everyone out _before_ actually starting to
    // close.  This ensures that we won't block while releasing the tty
    // structure.
    //
    // The test for the o_tty closing is necessary, since the master and
    // slave sides may close in any order.  If the slave side closes out
    // first, its count will be one, since the master side holds an open.
    // Thus this test wouldn't be triggered at the time the slave closed,
    // so we do it now.
    loop {
        do_sleep = 0;
        if (unsafe { (*tty).count }) <= 1 {
            if waitqueue_active(unsafe { core::ptr::addr_of_mut!((*tty).read_wait) })
                != 0 {
                unsafe {
                    wake_up_poll!(core::ptr::addr_of_mut!((*tty).read_wait), EPOLLIN);
                }
                do_sleep = do_sleep.wrapping_add(1);
            }
            if waitqueue_active(unsafe { core::ptr::addr_of_mut!((*tty).write_wait) })
                != 0 {
                unsafe {
                    wake_up_poll!(core::ptr::addr_of_mut!((*tty).write_wait), EPOLLOUT);
                }
                do_sleep = do_sleep.wrapping_add(1);
            }
        }
        if !::slate_support::opaque_is_null(o_tty) && (unsafe { (*o_tty).count }) <= 1 {
            if waitqueue_active(unsafe { core::ptr::addr_of_mut!((*o_tty).read_wait) })
                != 0 {
                unsafe {
                    wake_up_poll!(core::ptr::addr_of_mut!((*o_tty).read_wait), EPOLLIN);
                }
                do_sleep = do_sleep.wrapping_add(1);
            }
            if waitqueue_active(unsafe { core::ptr::addr_of_mut!((*o_tty).write_wait) })
                != 0 {
                unsafe {
                    wake_up_poll!(
                        core::ptr::addr_of_mut!((*o_tty).write_wait),
                        EPOLLOUT
                    );
                }
                do_sleep = do_sleep.wrapping_add(1);
            }
        }
        if do_sleep == 0 {
            break;
        }
        if once {
            once = false;
            printk__3!(
                c"\x014%s %s: read/write wait queue active!\n".as_ptr() as *mut u8,
                tty_driver_name(tty as *const tty_struct),
                tty_name(tty as *const tty_struct)
            );
        }
        unsafe { schedule_timeout_killable(timeout) };
        if timeout < (120i32.wrapping_mul(HZ) as i64) {
            timeout = 2i64.wrapping_mul(timeout).wrapping_add(1);
        } else {
            timeout = MAX_SCHEDULE_TIMEOUT;
        }
    }
    if !::slate_support::opaque_is_null(o_tty) {
        let __v2: i32 = unsafe { (*o_tty).count.wrapping_sub(1) };
        unsafe {
            (*o_tty).count = __v2;
        }
        if __v2 < 0 {
            unsafe {
                printk__5!(
                    c"\x014%s %s: bad slave count (%d)\n".as_ptr() as *mut u8,
                    tty_driver_name(tty as *const tty_struct),
                    tty_name(tty as *const tty_struct),
                    (*o_tty).count
                );
                (*o_tty).count = 0;
            }
        }
    }
    let __v4: i32 = unsafe { (*tty).count.wrapping_sub(1) };
    unsafe {
        (*tty).count = __v4;
    }
    if __v4 < 0 {
        unsafe {
            printk__5!(
                c"\x014%s %s: bad tty->count (%d)\n".as_ptr() as *mut u8,
                tty_driver_name(tty as *const tty_struct),
                tty_name(tty as *const tty_struct),
                (*tty).count
            );
            (*tty).count = 0;
        }
    }
    // We've decremented tty->count, so we need to remove this file
    // descriptor off the tty->tty_files list; this serves two
    // purposes:
    //  - check_tty_count sees the correct number of file descriptors
    //    associated with this tty.
    //  - do_tty_hangup no longer sees this file descriptor as
    //    something that needs to be handled for hangups.
    tty_del_file(filp);
    // Perform some housekeeping before deciding whether to return.
    //
    // If _either_ side is closing, make sure there aren't any
    // processes that still think tty or o_tty is their controlling
    // tty.
    if (unsafe { (*tty).count }) == 0 {
        read_lock!(core::ptr::addr_of_mut!(tasklist_lock));
        unsafe { session_clear_tty((*tty).ctrl.session) };
        if !::slate_support::opaque_is_null(o_tty) {
            unsafe { session_clear_tty((*o_tty).ctrl.session) };
        }
        read_unlock!(core::ptr::addr_of_mut!(tasklist_lock));
    }
    // check whether both sides are closing ...
    r#final = (unsafe { (*tty).count }) == 0
        && !(!::slate_support::opaque_is_null(o_tty)
            && (unsafe { (*o_tty).count }) != 0);
    unsafe { tty_unlock_slave(o_tty) };
    unsafe { tty_unlock(tty) };
    // At this point, the tty->count == 0 should ensure a dead tty
    // cannot be re-opened by a racing opener.
    if !r#final {
        return 0;
    }
    tty_debug_hangup!();
    tty_release_struct(tty, idx);
    0
}

/// tty_open_current_tty - get locked tty of current task
/// @device: device number
/// @filp: file pointer to tty
/// @return: locked tty of the current task iff @device is /dev/tty
///
/// Performs a re-open of the current task's controlling tty.
///
/// We cannot return driver and index like for the other nodes because devpts
/// will not work then. It expects inodes to be from devpts FS.
fn tty_open_current_tty(device: u32, filp: *mut file) -> *mut tty_struct {
    let mut tty: *mut tty_struct = core::ptr::null_mut();
    let mut retval: i32 = 0;
    if device != (MKDEV!(TTYAUX_MAJOR, 0i32) as u32) {
        return core::ptr::null_mut::<tty_struct>();
    }
    tty = unsafe { get_current_tty() };
    if ::slate_support::opaque_is_null(tty) {
        return ERR_PTR(ENXIO.wrapping_neg() as i64) as *mut tty_struct;
    }
    unsafe {
        (*filp).f_flags |= O_NONBLOCK as u32;
    } // Don't let /dev/tty block
    // noctty = 1;
    unsafe { tty_lock(tty) };
    tty_kref_put(tty); // safe to drop the kref now
    retval = tty_reopen(tty);
    if retval < 0 {
        unsafe { tty_unlock(tty) };
        tty = ERR_PTR(retval as i64) as *mut tty_struct;
    }
    tty
}

/// tty_lookup_driver - lookup a tty driver for a given device file
/// @device: device number
/// @filp: file pointer to tty
/// @index: index for the device in the @return driver
///
/// If returned value is not erroneous, the caller is responsible to decrement
/// the refcount by tty_driver_kref_put().
///
/// Locking: %tty_mutex protects get_tty_driver()
///
/// Return: driver for this inode (with increased refcount)
fn tty_lookup_driver(device: u32, filp: *mut file, index: *mut i32) -> *mut tty_driver {
    let mut driver: *mut tty_driver = core::ptr::null_mut::<tty_driver>();
    '__slate_break_0: {
        match device {
            4194304 => {
                driver = tty_driver_kref_get(unsafe { console_driver });
                unsafe {
                    *index = fg_console;
                }
            }
            5242881 => {
                let console_driver__0: *mut tty_driver = unsafe {
                    console_device(index)
                };
                if !::slate_support::opaque_is_null(console_driver__0) {
                    driver = tty_driver_kref_get(console_driver__0);
                    if !::slate_support::opaque_is_null(driver)
                        && !::slate_support::opaque_is_null(filp) {
                        // Don't let /dev/console block
                        unsafe {
                            (*filp).f_flags |= O_NONBLOCK as u32;
                        }
                        break '__slate_break_0;
                    }
                }
                if !::slate_support::opaque_is_null(driver) {
                    tty_driver_kref_put(driver);
                }
                return ERR_PTR(ENODEV.wrapping_neg() as i64) as *mut tty_driver;
            }
            _ => {
                driver = get_tty_driver(device, index);
                if ::slate_support::opaque_is_null(driver) {
                    return ERR_PTR(ENODEV.wrapping_neg() as i64) as *mut tty_driver;
                }
            }
        }
    }
    driver
}

fn tty_kopen(device: u32, shared: i32) -> *mut tty_struct {
    let mut tty: *mut tty_struct = core::ptr::null_mut();
    let mut driver: *mut tty_driver = core::ptr::null_mut();
    let mut index: i32 = -1;
    unsafe { mutex_lock(core::ptr::addr_of_mut!(tty_mutex)) };
    driver = tty_lookup_driver(
        device,
        core::ptr::null_mut::<file>(),
        core::ptr::addr_of_mut!(index),
    );
    if IS_ERR(driver as *const ()) {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!(tty_mutex)) };
        return ERR_CAST(driver as *const ()) as *mut tty_struct;
    }
    // check whether we're reopening an existing tty
    tty = tty_driver_lookup_tty(driver, core::ptr::null_mut::<file>(), index);
    if !(IS_ERR(tty as *const ()) || shared != 0) {
        if !::slate_support::opaque_is_null(tty) {
            // drop kref from tty_driver_lookup_tty()
            tty_kref_put(tty);
            tty = ERR_PTR(EBUSY.wrapping_neg() as i64) as *mut tty_struct;
        } else {
            // tty_init_dev returns tty with the tty_lock held
            tty = tty_init_dev(driver, index);
            if !IS_ERR(tty as *const ()) {
                tty_port_set_kopened(unsafe { (*tty).port }, true);
            }
        }
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(tty_mutex)) };
    tty_driver_kref_put(driver);
    tty
}

/// tty_kopen_exclusive - open a tty device for kernel
/// @device: dev_t of device to open
///
/// Opens tty exclusively for kernel. Performs the driver lookup, makes sure
/// it's not already opened and performs the first-time tty initialization.
///
/// Claims the global %tty_mutex to serialize:
///  * concurrent first-time tty initialization
///  * concurrent tty driver removal w/ lookup
///  * concurrent tty removal from driver table
///
/// Return: the locked initialized &tty_struct
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_kopen_exclusive")]
extern "C" fn tty_kopen_exclusive(device: u32) -> *mut tty_struct {
    tty_kopen(device, 0i32)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_kopen_exclusive_656: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32) -> *mut tty_struct>, *mut ()>(
        Some(tty_kopen_exclusive),
    )
};

/// tty_kopen_shared - open a tty device for shared in-kernel use
/// @device: dev_t of device to open
///
/// Opens an already existing tty for in-kernel use. Compared to
/// tty_kopen_exclusive() above it doesn't ensure to be the only user.
///
/// Locking: identical to tty_kopen() above.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_kopen_shared")]
extern "C" fn tty_kopen_shared(device: u32) -> *mut tty_struct {
    tty_kopen(device, 1i32)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_kopen_shared_657: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32) -> *mut tty_struct>, *mut ()>(
        Some(tty_kopen_shared),
    )
};

/// tty_open_by_driver - open a tty device
/// @device: dev_t of device to open
/// @filp: file pointer to tty
///
/// Performs the driver lookup, checks for a reopen, or otherwise performs the
/// first-time tty initialization.
///
///
/// Claims the global tty_mutex to serialize:
///  * concurrent first-time tty initialization
///  * concurrent tty driver removal w/ lookup
///  * concurrent tty removal from driver table
///
/// Return: the locked initialized or re-opened &tty_struct
fn tty_open_by_driver(device: u32, filp: *mut file) -> *mut tty_struct {
    let mut tty: *mut tty_struct = core::ptr::null_mut();
    let mut driver: *mut tty_driver = core::ptr::null_mut::<tty_driver>();
    let mut index: i32 = -1;
    let mut retval: i32 = 0;
    unsafe { mutex_lock(core::ptr::addr_of_mut!(tty_mutex)) };
    driver = tty_lookup_driver(device, filp, core::ptr::addr_of_mut!(index));
    if IS_ERR(driver as *const ()) {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!(tty_mutex)) };
        return ERR_CAST(driver as *const ()) as *mut tty_struct;
    }
    // check whether we're reopening an existing tty
    tty = tty_driver_lookup_tty(driver, filp, index);
    if IS_ERR(tty as *const ()) {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!(tty_mutex)) };
    } else {
        if !::slate_support::opaque_is_null(tty) {
            if tty_port_kopened(unsafe { (*tty).port as *const tty_port }) {
                tty_kref_put(tty);
                unsafe { mutex_unlock(core::ptr::addr_of_mut!(tty_mutex)) };
                tty = ERR_PTR(EBUSY.wrapping_neg() as i64) as *mut tty_struct;
            } else {
                unsafe { mutex_unlock(core::ptr::addr_of_mut!(tty_mutex)) };
                retval = unsafe { tty_lock_interruptible(tty) };
                tty_kref_put(tty); // drop kref from tty_driver_lookup_tty()
                if retval != 0 {
                    if retval == EINTR.wrapping_neg() {
                        retval = ERESTARTSYS.wrapping_neg();
                    }
                    tty = ERR_PTR(retval as i64) as *mut tty_struct;
                } else {
                    retval = tty_reopen(tty);
                    if retval < 0 {
                        unsafe { tty_unlock(tty) };
                        tty = ERR_PTR(retval as i64) as *mut tty_struct;
                    }
                }
            }
        } else {
            // Returns with the tty_lock held for now
            tty = tty_init_dev(driver, index);
            unsafe { mutex_unlock(core::ptr::addr_of_mut!(tty_mutex)) };
        }
    }
    tty_driver_kref_put(driver);
    tty
}

/// tty_open - open a tty device
/// @inode: inode of device file
/// @filp: file pointer to tty
///
/// tty_open() and tty_release() keep up the tty count that contains the number
/// of opens done on a tty. We cannot use the inode-count, as different inodes
/// might point to the same tty.
///
/// Open-counting is needed for pty masters, as well as for keeping track of
/// serial lines: DTR is dropped when the last close happens.
/// (This is not done solely through tty->count, now.  - Ted 1/27/92)
///
/// The termios state of a pty is reset on the first open so that settings don't
/// persist across reuse.
///
/// Locking:
///  * %tty_mutex protects tty, tty_lookup_driver() and tty_init_dev().
///  * @tty->count should protect the rest.
///  * ->siglock protects ->signal/->sighand
///
/// Note: the tty_unlock/lock cases without a ref are only safe due to %tty_mutex
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_open")]
extern "C" fn tty_open(inode: *mut inode, filp: *mut file) -> i32 {
    let mut tty: *mut tty_struct = core::ptr::null_mut();
    let mut noctty: bool = false;
    let mut retval: i32 = 0;
    let device: u32 = unsafe { (*inode).i_rdev };
    let saved_flags: u32 = unsafe { (*filp).f_flags };
    unsafe { nonseekable_open(inode, filp) };
    loop {
        retval = tty_alloc_file(filp);
        if retval != 0 {
            return ENOMEM.wrapping_neg();
        }
        tty = tty_open_current_tty(device, filp);
        if ::slate_support::opaque_is_null(tty) {
            tty = tty_open_by_driver(device, filp);
        }
        if IS_ERR(tty as *const ()) {
            tty_free_file(filp);
            retval = PTR_ERR(tty as *const ()) as i32;
            if retval != EAGAIN.wrapping_neg() || signal_pending(get_current()) != 0 {
                return retval;
            }
            unsafe { schedule() };
            continue;
        }
        tty_add_file(tty, filp);
        check_tty_count(tty, c"tty_open".as_ptr() as *const u8);
        tty_debug_hangup!();
        if (unsafe { (*(*tty).ops).open }) != None {
            retval = unsafe { (*(*tty).ops).open.unwrap()(tty, filp) };
        } else {
            retval = ENODEV.wrapping_neg();
        }
        unsafe {
            (*filp).f_flags = saved_flags;
        }
        if retval != 0 {
            tty_debug_hangup!();
            unsafe { tty_unlock(tty) }; // need to call tty_release without BTM
            tty_release(inode, filp);
            if retval != ERESTARTSYS.wrapping_neg() {
                return retval;
            }
            if signal_pending(get_current()) != 0 {
                return retval;
            }
            unsafe { schedule() };
            // Need to reset f_op in case a hangup happened.
            if tty_hung_up_p(filp) != 0 {
                unsafe {
                    (*filp).f_op = core::ptr::addr_of!(tty_fops.0);
                }
            }
            continue;
        }
        break;
    }
    clear_bit(TTY_HUPPED as i64, unsafe { core::ptr::addr_of_mut!((*tty).flags) });
    noctty = (unsafe { (*filp).f_flags }) & (O_NOCTTY as u32) != 0
        || IS_ENABLED__2!() != 0 && device == (MKDEV!(TTY_MAJOR, 0i32) as u32)
        || device == (MKDEV!(TTYAUX_MAJOR, 1i32) as u32)
        || (unsafe { (*(*tty).driver).r#type }) == TTY_DRIVER_TYPE_PTY
            && (unsafe { (*(*tty).driver).subtype }) == PTY_TYPE_MASTER;
    if !noctty {
        unsafe { tty_open_proc_set_tty(filp, tty) };
    }
    unsafe { tty_unlock(tty) };
    0
}

/// tty_poll - check tty status
/// @filp: file being polled
/// @wait: poll wait structures to update
///
/// Call the line discipline polling method to obtain the poll status of the
/// device.
///
/// Locking: locks called line discipline but ldisc poll method may be
/// re-entered freely by other callers.
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_poll")]
extern "C" fn tty_poll(filp: *mut file, wait: *mut poll_table_struct) -> u32 {
    let tty: *mut tty_struct = file_tty(filp);
    let mut ld: *mut tty_ldisc = core::ptr::null_mut();
    let mut ret: u32 = 0;
    if tty_paranoia_check(
        tty,
        file_inode(filp as *const file),
        c"tty_poll".as_ptr() as *const u8,
    ) != 0 {
        return 0;
    }
    ld = unsafe { tty_ldisc_ref_wait(tty) };
    if ::slate_support::opaque_is_null(ld) {
        return hung_up_tty_poll(filp, wait);
    }
    if (unsafe { (*(*ld).ops).poll }) != None {
        ret = unsafe { (*(*ld).ops).poll.unwrap()(tty, filp, wait) };
    }
    unsafe { tty_ldisc_deref(ld) };
    ret
}

fn __tty_fasync(fd: i32, filp: *mut file, on: i32) -> i32 {
    let tty: *mut tty_struct = file_tty(filp);
    let mut flags: u64 = 0;
    let mut retval: i32 = 0;
    '__slate_break_0: {
        if tty_paranoia_check(
            tty,
            file_inode(filp as *const file),
            c"tty_fasync".as_ptr() as *const u8,
        ) == 0 {
            if on != 0 {
                retval = unsafe { file_f_owner_allocate(filp) };
                if retval != 0 {
                    break '__slate_break_0;
                }
            }
            retval = unsafe {
                fasync_helper(fd, filp, on, core::ptr::addr_of_mut!((*tty).fasync))
            };
            if retval > 0 {
                if on != 0 {
                    let mut r#type: u32 = 0;
                    let mut pid: *mut pid = core::ptr::null_mut();
                    unsafe {
                        spin_lock_irqsave!(
                            core::ptr::addr_of_mut!((*tty).ctrl.lock),
                            flags
                        );
                    }
                    if !::slate_support::opaque_is_null(unsafe { (*tty).ctrl.pgrp }) {
                        pid = unsafe { (*tty).ctrl.pgrp };
                        r#type = PIDTYPE_PGID;
                    } else {
                        pid = task_pid(get_current());
                        r#type = PIDTYPE_TGID;
                    }
                    get_pid(pid);
                    spin_unlock_irqrestore(
                        unsafe { core::ptr::addr_of_mut!((*tty).ctrl.lock) },
                        flags,
                    );
                    unsafe { __f_setown(filp, pid, r#type, 0i32) };
                    unsafe { put_pid(pid) };
                    retval = 0;
                }
            }
        }
    }
    retval
}

#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_fasync")]
extern "C" fn tty_fasync(fd: i32, filp: *mut file, on: i32) -> i32 {
    let tty: *mut tty_struct = file_tty(filp);
    let mut retval: i32 = ENOTTY.wrapping_neg();
    unsafe { tty_lock(tty) };
    if tty_hung_up_p(filp) == 0 {
        retval = __tty_fasync(fd, filp, on);
    }
    unsafe { tty_unlock(tty) };
    retval
}

#[unsafe(link_section = ".data..read_mostly")]
static mut tty_legacy_tiocsti: bool = true;

/// tiocsti - fake input character
/// @tty: tty to fake input into
/// @p: pointer to character
///
/// Fake input to a tty device. Does the necessary locking and input management.
///
/// FIXME: does not honour flow control ??
///
/// Locking:
///  * Called functions take tty_ldiscs_lock
///  * current->signal->tty check is safe without locks
fn tiocsti(tty: *mut tty_struct, p: *mut u8) -> i32 {
    let mut ld: *mut tty_ldisc = core::ptr::null_mut();
    let mut ch: u8 = 0;
    if !unsafe { tty_legacy_tiocsti } && !unsafe { capable(CAP_SYS_ADMIN) } {
        return EIO.wrapping_neg();
    }
    if (unsafe { (*(*get_current()).signal).tty }) != tty
        && !unsafe { capable(CAP_SYS_ADMIN) } {
        return EPERM.wrapping_neg();
    }
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u8 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        let __t1: u32;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 1u64,
                inlateout("ax") p as u64 => __t0,
                lateout("dx") __t1,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
        __val_gu = __t1 as u8;
    }
    instrument_get_user__2!(__val_gu);
    ch = __val_gu as u8;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    unsafe { tty_audit_tiocsti(tty as *const tty_struct, ch) };
    ld = unsafe { tty_ldisc_ref_wait(tty) };
    if ::slate_support::opaque_is_null(ld) {
        return EIO.wrapping_neg();
    }
    unsafe { tty_buffer_lock_exclusive((*tty).port) };
    if (unsafe { (*(*ld).ops).receive_buf }) != None {
        unsafe {
            (*(*ld).ops).receive_buf
                .unwrap()(
                tty,
                core::ptr::addr_of_mut!(ch) as *const u8,
                core::ptr::null::<u8>(),
                1u64,
            )
        };
    }
    unsafe { tty_buffer_unlock_exclusive((*tty).port) };
    unsafe { tty_ldisc_deref(ld) };
    0
}

/// tiocgwinsz - implement window query ioctl
/// @tty: tty
/// @arg: user buffer for result
///
/// Copies the kernel idea of the window size into the user buffer.
///
/// Locking: @tty->winsize_mutex is taken to ensure the winsize data is
/// consistent.
fn tiocgwinsz(tty: *mut tty_struct, arg: *mut winsize) -> i32 {
    let mut __UNIQUE_ID_guard_658: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*tty).winsize_mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_658) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_659: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*tty).winsize_mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_659)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    if copy_to_user(
        arg as *mut (),
        unsafe { core::ptr::addr_of_mut!((*tty).winsize) as *const () },
        core::mem::size_of::<winsize>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

/// tty_do_resize - resize event
/// @tty: tty being resized
/// @ws: new dimensions
///
/// Update the termios variables and send the necessary signals to peform a
/// terminal resize correctly.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_do_resize")]
extern "C" fn tty_do_resize(tty: *mut tty_struct, ws: *mut winsize) -> i32 {
    let mut pgrp: *mut pid = core::ptr::null_mut();
    let mut __UNIQUE_ID_guard_660: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*tty).winsize_mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_660) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_661: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*tty).winsize_mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_661)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    if (unsafe {
        memcmp(
            ws as *const (),
            core::ptr::addr_of_mut!((*tty).winsize) as *const (),
            core::mem::size_of::<winsize>() as u64,
        )
    }) == 0 {
        return 0;
    }
    // Signal the foreground process group
    pgrp = unsafe { tty_get_pgrp(tty) };
    if !::slate_support::opaque_is_null(pgrp) {
        unsafe { kill_pgrp(pgrp, SIGWINCH, 1i32) };
    }
    unsafe { put_pid(pgrp) };
    unsafe {
        (*tty).winsize = *ws;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_do_resize_662: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct, *mut winsize) -> i32>, *mut ()>(
        Some(tty_do_resize),
    )
};

/// tiocswinsz - implement window size set ioctl
/// @tty: tty side of tty
/// @arg: user buffer for result
///
/// Copies the user idea of the window size to the kernel. Traditionally this is
/// just advisory information but for the Linux console it actually has driver
/// level meaning and triggers a VC resize.
///
/// Locking:
/// 	Driver dependent. The default do_resize method takes the tty termios
/// 	mutex and ctrl.lock. The console takes its own lock then calls into the
/// 	default method.
fn tiocswinsz(tty: *mut tty_struct, arg: *mut winsize) -> i32 {
    let mut tmp_ws: winsize = winsize::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp_ws) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize) };
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(tmp_ws) as *mut (),
        arg as *const (),
        core::mem::size_of::<winsize>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    if (unsafe { (*(*tty).ops).resize }) != None {
        return unsafe {
            (*(*tty).ops).resize.unwrap()(tty, core::ptr::addr_of_mut!(tmp_ws))
        };
    } else {
        return tty_do_resize(tty, core::ptr::addr_of_mut!(tmp_ws));
    }
}

/// tioccons - allow admin to move logical console
/// @file: the file to become console
///
/// Allow the administrator to move the redirected console device.
///
/// Locking: uses redirect_lock to guard the redirect information
fn tioccons(file: *mut file) -> i32 {
    if !unsafe { capable(CAP_SYS_ADMIN) } {
        return EPERM.wrapping_neg();
    }
    if (unsafe { (*(*file).f_op).write_iter }) == Some(redirected_tty_write) {
        let mut f: *mut file = core::ptr::null_mut();
        spin_lock(core::ptr::addr_of_mut!(redirect_lock));
        f = unsafe { redirect };
        unsafe {
            redirect = core::ptr::null_mut::<file>();
        }
        spin_unlock(core::ptr::addr_of_mut!(redirect_lock));
        if !::slate_support::opaque_is_null(f) {
            unsafe { fput(f) };
        }
        return 0;
    }
    if (unsafe { (*(*file).f_op).write_iter }) != Some(tty_write) {
        return ENOTTY.wrapping_neg();
    }
    if (unsafe { (*file).f_mode }) & FMODE_WRITE == 0 {
        return EBADF.wrapping_neg();
    }
    if (unsafe { (*file).f_mode }) & FMODE_CAN_WRITE == 0 {
        return EINVAL.wrapping_neg();
    }
    let mut __UNIQUE_ID_guard_663: __SlateRecord_spinlock_h_610 = class_spinlock_constructor(
        core::ptr::addr_of_mut!(redirect_lock),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_663) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_664: *mut __SlateRecord_spinlock_h_610 = ((core::ptr::addr_of_mut!(redirect_lock)
        as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_610;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_664)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    if !::slate_support::opaque_is_null(unsafe { redirect }) {
        return EBUSY.wrapping_neg();
    }
    unsafe {
        redirect = get_file(file);
    }
    0
}

/// tiocsetd - set line discipline
/// @tty: tty device
/// @p: pointer to user data
///
/// Set the line discipline according to user request.
///
/// Locking: see tty_set_ldisc(), this function is just a helper
fn tiocsetd(tty: *mut tty_struct, p: *mut i32) -> i32 {
    let mut disc: i32 = 0;
    let mut ret: i32 = 0;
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
                inlateout("ax") p as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user!(__val_gu);
    disc = __val_gu as i32;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    ret = unsafe { tty_set_ldisc(tty, disc) };
    ret
}

/// tiocgetd - get line discipline
/// @tty: tty device
/// @p: pointer to user data
///
/// Retrieves the line discipline id directly from the ldisc.
///
/// Locking: waits for ldisc reference (in case the line discipline is changing
/// or the @tty is being hungup)
fn tiocgetd(tty: *mut tty_struct, p: *mut i32) -> i32 {
    let mut ld: *mut tty_ldisc = core::ptr::null_mut();
    let mut ret: i32 = 0;
    ld = unsafe { tty_ldisc_ref_wait(tty) };
    if ::slate_support::opaque_is_null(ld) {
        return EIO.wrapping_neg();
    }
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: i32 = 0;
    let mut __x: i32 = unsafe { (*(*ld).ops).num };
    let __ptr: *mut i32 = p;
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
    ret = __v0 as i32;
    unsafe { tty_ldisc_deref(ld) };
    ret
}

/// send_break - performed time break
/// @tty: device to break on
/// @duration: timeout in mS
/// @file: file object
///
/// Perform a timed break on hardware that lacks its own driver level timed
/// break functionality.
///
/// Locking:
/// 	@tty->atomic_write_lock serializes
fn send_break(file: *mut file, tty: *mut tty_struct, duration: u32) -> i32 {
    let mut timeout: i64 = 0;
    let mut retval: i32 = 0;
    if (unsafe { (*(*tty).ops).break_ctl }) == None {
        return 0;
    }
    if (unsafe { (*(*tty).driver).flags }) & (TTY_DRIVER_HARDWARE_BREAK as u64) != 0 {
        return unsafe { (*(*tty).ops).break_ctl.unwrap()(tty, duration as i32) };
    }
    // Do the work ourselves
    if tty_write_lock(tty, false) < 0 {
        return EINTR.wrapping_neg();
    }
    retval = unsafe { (*(*tty).ops).break_ctl.unwrap()(tty, -1i32) };
    if retval != 0 {
        if retval == EOPNOTSUPP.wrapping_neg() {
            // some drivers can tell only dynamically
            retval = 0;
        }
    } else {
        timeout = msecs_to_jiffies(duration) as i64;
        let mut __v0: i64;
        let mut __ret: i64 = timeout;
        might_sleep!();
        if !___wait_cond_timeout!(tty_hung_up_p(file) != 0, __ret) {
            let mut __v2: i64;
            {
                let mut __wq_entry: wait_queue_entry = wait_queue_entry::ZERO;
                {
                    let __slate_auto_bytes = (core::ptr::addr_of_mut!(__wq_entry)
                        as *mut _) as *mut u8;
                    unsafe {
                        core::ptr::write_bytes(
                            __slate_auto_bytes.add(0usize),
                            0u8,
                            40usize,
                        )
                    };
                }
                let mut __ret: i64 = timeout;
                unsafe {
                    init_wait_entry(core::ptr::addr_of_mut!(__wq_entry), false as i32)
                };
                '__slate_break_3: {
                    loop {
                        let __int: i64 = unsafe {
                            prepare_to_wait_event(
                                core::ptr::addr_of_mut!((*tty).break_wait),
                                core::ptr::addr_of_mut!(__wq_entry),
                                0x00000001i32,
                            )
                        };
                        let mut __v4: bool;
                        let __cond: bool = tty_hung_up_p(file) != 0;
                        if __cond && __ret == 0 {
                            __ret = 1;
                        }
                        __v4 = __cond || __ret == 0;
                        if __v4 {
                            break;
                        }
                        if ___wait_is_interruptible!(0x00000001i32) && __int != 0 {
                            __ret = __int;
                            break '__slate_break_3;
                        }
                        __ret = unsafe { schedule_timeout(__ret) };
                        let mut __v6: bool;
                        let __cond: bool = tty_hung_up_p(file) != 0;
                        if __cond && __ret == 0 {
                            __ret = 1;
                        }
                        __v6 = __cond || __ret == 0;
                        if __v6 {
                            break;
                        }
                    }
                    unsafe {
                        finish_wait(
                            core::ptr::addr_of_mut!((*tty).break_wait),
                            core::ptr::addr_of_mut!(__wq_entry),
                        )
                    };
                }
                __v2 = __ret;
            }
            __ret = __v2;
        }
        __v0 = __ret;
        timeout = __v0;
        // return early on hangup only
        if timeout > 0 {
            retval = EIO.wrapping_neg();
        } else {
            retval = unsafe { (*(*tty).ops).break_ctl.unwrap()(tty, 0i32) };
        }
    }
    tty_write_unlock(tty);
    if signal_pending(get_current()) != 0 {
        retval = EINTR.wrapping_neg();
    }
    retval
}

/// tty_get_tiocm - get tiocm status register
/// @tty: tty device
///
/// Obtain the modem status bits from the tty driver if the feature
/// is supported.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_get_tiocm")]
extern "C" fn tty_get_tiocm(tty: *mut tty_struct) -> i32 {
    let mut retval: i32 = ENOTTY.wrapping_neg();
    if (unsafe { (*(*tty).ops).tiocmget }) != None {
        retval = unsafe { (*(*tty).ops).tiocmget.unwrap()(tty) };
    }
    retval
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_get_tiocm_665: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct) -> i32>, *mut ()>(
        Some(tty_get_tiocm),
    )
};

/// tty_tiocmget - get modem status
/// @tty: tty device
/// @p: pointer to result
///
/// Obtain the modem status bits from the tty driver if the feature is
/// supported. Return -%ENOTTY if it is not available.
///
/// Locking: none (up to the driver)
fn tty_tiocmget(tty: *mut tty_struct, p: *mut i32) -> i32 {
    let mut retval: i32 = 0;
    retval = tty_get_tiocm(tty);
    if retval >= 0 {
        let mut __v0: i64;
        might_fault();
        let mut __v1: i64;
        let mut __ret_pu: i32 = 0;
        let mut __ptr_pu: *mut () = core::ptr::null_mut();
        let mut __val_pu: i32 = 0;
        let mut __x: i32 = retval;
        let __ptr: *mut i32 = p;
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
        retval = __v0 as i32;
    }
    retval
}

/// tty_tiocmset - set modem status
/// @tty: tty device
/// @cmd: command - clear bits, set bits or set all
/// @p: pointer to desired bits
///
/// Set the modem status bits from the tty driver if the feature
/// is supported. Return -%ENOTTY if it is not available.
///
/// Locking: none (up to the driver)
fn tty_tiocmset(tty: *mut tty_struct, cmd: u32, p: *mut u32) -> i32 {
    let mut retval: i32 = 0;
    let mut set: u32 = 0;
    let mut clear: u32 = 0;
    let mut val: u32 = 0;
    if (unsafe { (*(*tty).ops).tiocmset }) == None {
        return ENOTTY.wrapping_neg();
    }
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
                inlateout("ax") p as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user!(__val_gu);
    val = __val_gu as u32;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    retval = __v0 as i32;
    if retval != 0 {
        return retval;
    }
    clear = 0;
    set = 0;
    match cmd {
        0x5416 => {
            set = val;
        }
        0x5417 => {
            clear = val;
        }
        0x5418 => {
            set = val;
            clear = !val;
        }
        _ => {}
    }
    set &= (TIOCM_DTR | TIOCM_RTS | TIOCM_OUT1 | TIOCM_OUT2 | TIOCM_LOOP) as u32;
    clear &= (TIOCM_DTR | TIOCM_RTS | TIOCM_OUT1 | TIOCM_OUT2 | TIOCM_LOOP) as u32;
    unsafe { (*(*tty).ops).tiocmset.unwrap()(tty, set, clear) }
}

/// tty_get_icount - get tty statistics
/// @tty: tty device
/// @icount: output parameter
///
/// Gets a copy of the @tty's icount statistics.
///
/// Locking: none (up to the driver)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_get_icount")]
extern "C" fn tty_get_icount(
    tty: *mut tty_struct,
    icount: *mut serial_icounter_struct,
) -> i32 {
    unsafe {
        memset(
            icount as *mut (),
            0i32,
            core::mem::size_of::<serial_icounter_struct>() as u64,
        )
    };
    if (unsafe { (*(*tty).ops).get_icount }) != None {
        return unsafe { (*(*tty).ops).get_icount.unwrap()(tty, icount) };
    } else {
        return ENOTTY.wrapping_neg();
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_get_icount_666: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct, *mut serial_icounter_struct) -> i32>, *mut ()>(
        Some(tty_get_icount),
    )
};

fn tty_tiocgicount(tty: *mut tty_struct, arg: *mut ()) -> i32 {
    let mut icount: serial_icounter_struct = serial_icounter_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(icount) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 80usize) };
    }
    let mut retval: i32 = 0;
    retval = tty_get_icount(tty, core::ptr::addr_of_mut!(icount));
    if retval != 0 {
        return retval;
    }
    if copy_to_user(
        arg,
        core::ptr::addr_of_mut!(icount) as *const (),
        core::mem::size_of::<serial_icounter_struct>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn tty_set_serial(tty: *mut tty_struct, ss: *mut serial_struct) -> i32 {
    let mut flags: i32 = 0;
    flags = ((unsafe { (*ss).flags as u32 }) & ASYNC_DEPRECATED) as i32;
    if flags != 0 {
        if __ratelimit__6!(core::ptr::addr_of_mut!(_rs__2610)) != 0 {
            unsafe {
                printk__5!(
                    c"\x014%s: '%s' is using deprecated serial flags (with no effect): %.8x\n"
                        .as_ptr() as *mut u8,
                    c"tty_set_serial".as_ptr() as *mut u8,
                    (*get_current()).comm.as_mut_ptr(),
                    flags
                );
            }
        }
    }
    if (unsafe { (*(*tty).ops).set_serial }) == None {
        return ENOTTY.wrapping_neg();
    }
    unsafe { (*(*tty).ops).set_serial.unwrap()(tty, ss) }
}

static mut _rs__2610: ratelimit_state = ratelimit_state {
    lock: raw_spinlock {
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
    interval: 5i32.wrapping_mul(1000i32),
    burst: 10i32,
    flags: 0u32,
    ..ratelimit_state::ZERO
};

fn tty_tiocsserial(tty: *mut tty_struct, ss: *mut serial_struct) -> i32 {
    let mut v: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(v) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(v) as *mut (),
        ss as *const (),
        core::mem::size_of::<serial_struct>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    tty_set_serial(tty, core::ptr::addr_of_mut!(v))
}

fn tty_tiocgserial(tty: *mut tty_struct, ss: *mut serial_struct) -> i32 {
    let mut v: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(v) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let mut err: i32 = 0;
    unsafe {
        memset(
            core::ptr::addr_of_mut!(v) as *mut (),
            0i32,
            core::mem::size_of::<serial_struct>() as u64,
        )
    };
    if (unsafe { (*(*tty).ops).get_serial }) == None {
        return ENOTTY.wrapping_neg();
    }
    err = unsafe { (*(*tty).ops).get_serial.unwrap()(tty, core::ptr::addr_of_mut!(v)) };
    if err == 0
        && copy_to_user(
            ss as *mut (),
            core::ptr::addr_of_mut!(v) as *const (),
            core::mem::size_of::<serial_struct>() as u64,
        ) != 0 {
        err = EFAULT.wrapping_neg();
    }
    err
}

/// if pty, return the slave side (real_tty)
/// otherwise, return self
fn tty_pair_get_tty(mut tty: *mut tty_struct) -> *mut tty_struct {
    if (unsafe { (*(*tty).driver).r#type }) == TTY_DRIVER_TYPE_PTY
        && (unsafe { (*(*tty).driver).subtype }) == PTY_TYPE_MASTER {
        tty = unsafe { (*tty).link };
    }
    tty
}

/// Split this up, as gcc can choke on it otherwise..
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_ioctl")]
extern "C" fn tty_ioctl(file: *mut file, cmd: u32, arg: u64) -> i64 {
    let tty: *mut tty_struct = file_tty(file);
    let mut real_tty: *mut tty_struct = core::ptr::null_mut();
    let p: *mut () = arg as *mut ();
    let mut retval: i32 = 0;
    let mut ld: *mut tty_ldisc = core::ptr::null_mut();
    if tty_paranoia_check(
        tty,
        file_inode(file as *const file),
        c"tty_ioctl".as_ptr() as *const u8,
    ) != 0 {
        return EINVAL.wrapping_neg() as i64;
    }
    real_tty = tty_pair_get_tty(tty);
    // Factor out some common prep work
    match cmd {
        0x5409 | 0x5423 | 0x5425 | 0x5427 | 0x5428 => {
            retval = unsafe { tty_check_change(tty) };
            if retval != 0 {
                return retval as i64;
            }
            if cmd != (TIOCCBRK as u32) {
                unsafe { tty_wait_until_sent(tty, 0i64) };
                if signal_pending(get_current()) != 0 {
                    return EINTR.wrapping_neg() as i64;
                }
            }
        }
        _ => {}
    }
    // Now do the stuff.
    match cmd {
        0x5412 => {
            return tiocsti(tty, p as *mut u8) as i64;
        }
        0x5413 => {
            return tiocgwinsz(real_tty, p as *mut winsize) as i64;
        }
        0x5414 => {
            return tiocswinsz(real_tty, p as *mut winsize) as i64;
        }
        0x541d => {
            let __v1: i32 = if real_tty != tty {
                EINVAL.wrapping_neg()
            } else {
                tioccons(file)
            };
            return __v1 as i64;
        }
        0x540c => {
            set_bit(
                TTY_EXCLUSIVE as i64,
                unsafe { core::ptr::addr_of_mut!((*tty).flags) },
            );
            return 0;
        }
        0x540d => {
            clear_bit(
                TTY_EXCLUSIVE as i64,
                unsafe { core::ptr::addr_of_mut!((*tty).flags) },
            );
            return 0;
        }
        2147767360 => {
            let excl: i32 = unsafe {
                test_bit!(TTY_EXCLUSIVE as i32, core::ptr::addr_of_mut!((*tty).flags))
            };
            let mut __v3: i64;
            might_fault();
            let mut __v4: i64;
            let mut __ret_pu: i32 = 0;
            let mut __ptr_pu: *mut () = core::ptr::null_mut();
            let mut __val_pu: i32 = 0;
            let mut __x: i32 = excl;
            let __ptr: *mut i32 = p as *mut i32;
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
            __v4 = __ret_pu as i64;
            __v3 = __v4;
            return __v3;
        }
        0x5424 => {
            return tiocgetd(tty, p as *mut i32) as i64;
        }
        0x5423 => {
            return tiocsetd(tty, p as *mut i32) as i64;
        }
        0x5437 => {
            if !unsafe { capable(CAP_SYS_ADMIN) } {
                return EPERM.wrapping_neg() as i64;
            }
            tty_vhangup(tty);
            return 0;
        }
        2147767346 => {
            let ret: u32 = new_encode_dev(tty_devnum(real_tty));
            let mut __v5: i64;
            might_fault();
            let mut __v6: i64;
            let mut __ret_pu: i32 = 0;
            let mut __ptr_pu: *mut () = core::ptr::null_mut();
            let mut __val_pu: u32 = 0;
            let mut __x: u32 = ret;
            let __ptr: *mut u32 = p as *mut u32;
            __chk_user_ptr!();
            __ptr_pu = __ptr as *mut ();
            __val_pu = __x;
            {
                let __t1: u64;
                unsafe {
                    core::arch::asm!(
                        "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                        const 4u64,
                        out(reg) _,
                        inlateout("cx") __ptr_pu as u64 => __t1,
                        in("ax") __val_pu,
                        options(att_syntax),
                    );
                }
                __ret_pu = __t1 as i32;
            }
            instrument_put_user__2!(__x, __ptr);
            __v6 = __ret_pu as i64;
            __v5 = __v6;
            return __v5;
            // Break handling
        }
        0x5427 => {
            if (unsafe { (*(*tty).ops).break_ctl }) != None {
                return unsafe { (*(*tty).ops).break_ctl.unwrap()(tty, -1i32) as i64 };
            } // Turn break on, unconditionally
            return 0;
        }
        0x5428 => {
            if (unsafe { (*(*tty).ops).break_ctl }) != None {
                return unsafe { (*(*tty).ops).break_ctl.unwrap()(tty, 0i32) as i64 };
            } // Turn break off, unconditionally
            return 0;
        }
        0x5409 => {
            if arg == 0 {
                return send_break(file, tty, 250u32) as i64;
            } // SVID version: non-zero arg --> no break
            // non-zero arg means wait for all output data
            // to be sent (performed above) but don't send break.
            // This is used by the tcdrain() termios function.
            return 0;
        }
        0x5425 => {
            return send_break(
                file,
                tty,
                (if arg != 0 { arg.wrapping_mul(100) } else { 250u64 }) as u32,
            ) as i64; // support for POSIX tcsendbreak()
        }
        0x5415 => {
            return tty_tiocmget(tty, p as *mut i32) as i64;
        }
        0x5416..=0x5418 => {
            return tty_tiocmset(tty, cmd, p as *mut u32) as i64;
        }
        0x545d => {
            return tty_tiocgicount(tty, p) as i64;
        }
        0x540b => {
            match arg {
                0 | 2 => {
                    unsafe {
                        tty_buffer_flush(tty, core::ptr::null_mut::<tty_ldisc>())
                    }; // flush tty buffer and allow ldisc to process ioctl
                }
                _ => {}
            }
        }
        0x541f => {
            return tty_tiocsserial(tty, p as *mut serial_struct) as i64;
        }
        0x541e => {
            return tty_tiocgserial(tty, p as *mut serial_struct) as i64;
        }
        21569 => {
            return unsafe {
                ptm_open_peer(file, tty, arg as i32) as i64
            }; // Special because the struct file is needed
        }
        _ => {
            retval = unsafe { tty_jobctrl_ioctl(tty, real_tty, file, cmd, arg) as i32 };
            if retval != ENOIOCTLCMD.wrapping_neg() {
                return retval as i64;
            }
        }
    }
    if (unsafe { (*(*tty).ops).ioctl }) != None {
        retval = unsafe { (*(*tty).ops).ioctl.unwrap()(tty, cmd, arg) };
        if retval != ENOIOCTLCMD.wrapping_neg() {
            return retval as i64;
        }
    }
    ld = unsafe { tty_ldisc_ref_wait(tty) };
    if ::slate_support::opaque_is_null(ld) {
        return hung_up_tty_ioctl(file, cmd, arg);
    }
    retval = EINVAL.wrapping_neg();
    if (unsafe { (*(*ld).ops).ioctl }) != None {
        retval = unsafe { (*(*ld).ops).ioctl.unwrap()(tty, cmd, arg) };
        if retval == ENOIOCTLCMD.wrapping_neg() {
            retval = ENOTTY.wrapping_neg();
        }
    }
    unsafe { tty_ldisc_deref(ld) };
    retval as i64
}

#[repr(C)]
#[derive(Clone, Copy)]
struct serial_struct32 {
    r#type: i32,
    line: i32,
    port: u32,
    irq: i32,
    flags: i32,
    xmit_fifo_size: i32,
    custom_divisor: i32,
    baud_base: i32,
    close_delay: u16,
    io_type: u8,
    reserved_char: u8,
    hub6: i32,
    /// time to wait before closing
    closing_wait: u16,
    /// no longer used...
    closing_wait2: u16,
    iomem_base: u32,
    iomem_reg_shift: u16,
    port_high: u32,
    /// compat_ulong_t  iomap_base FIXME
    reserved: i32,
}

impl serial_struct32 {
    const ZERO: Self = Self {
        r#type: 0i32,
        line: 0i32,
        port: 0u32,
        irq: 0i32,
        flags: 0i32,
        xmit_fifo_size: 0i32,
        custom_divisor: 0i32,
        baud_base: 0i32,
        close_delay: 0u16,
        io_type: 0u8,
        reserved_char: 0u8,
        hub6: 0i32,
        closing_wait: 0u16,
        closing_wait2: 0u16,
        iomem_base: 0u32,
        iomem_reg_shift: 0u16,
        port_high: 0u32,
        reserved: 0i32,
    };
}

fn compat_tty_tiocsserial(tty: *mut tty_struct, ss: *mut serial_struct32) -> i32 {
    let mut v32: serial_struct32 = serial_struct32::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(v32) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 60usize) };
    }
    let mut v: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(v) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(v32) as *mut (),
        ss as *const (),
        core::mem::size_of::<serial_struct32>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    unsafe {
        memcpy(
            core::ptr::addr_of_mut!(v) as *mut (),
            core::ptr::addr_of_mut!(v32) as *const (),
            offsetof__6!(serial_struct32),
        )
    };
    v.iomem_base = compat_ptr(v32.iomem_base) as *mut u8;
    v.iomem_reg_shift = v32.iomem_reg_shift;
    v.port_high = v32.port_high;
    v.iomap_base = 0;
    tty_set_serial(tty, core::ptr::addr_of_mut!(v))
}

fn compat_tty_tiocgserial(tty: *mut tty_struct, ss: *mut serial_struct32) -> i32 {
    let mut v32: serial_struct32 = serial_struct32::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(v32) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 60usize) };
    }
    let mut v: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(v) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let mut err: i32 = 0;
    unsafe {
        memset(
            core::ptr::addr_of_mut!(v) as *mut (),
            0i32,
            core::mem::size_of::<serial_struct>() as u64,
        )
    };
    unsafe {
        memset(
            core::ptr::addr_of_mut!(v32) as *mut (),
            0i32,
            core::mem::size_of::<serial_struct32>() as u64,
        )
    };
    if (unsafe { (*(*tty).ops).get_serial }) == None {
        return ENOTTY.wrapping_neg();
    }
    err = unsafe { (*(*tty).ops).get_serial.unwrap()(tty, core::ptr::addr_of_mut!(v)) };
    if err == 0 {
        unsafe {
            memcpy(
                core::ptr::addr_of_mut!(v32) as *mut (),
                core::ptr::addr_of_mut!(v) as *const (),
                offsetof__6!(serial_struct32),
            )
        };
        v32.iomem_base = if (v.iomem_base as u64) >> 32i32 != 0 {
            0xfffffff
        } else {
            ptr_to_compat(v.iomem_base as *mut ())
        };
        v32.iomem_reg_shift = v.iomem_reg_shift;
        v32.port_high = v.port_high;
        if copy_to_user(
            ss as *mut (),
            core::ptr::addr_of_mut!(v32) as *const (),
            core::mem::size_of::<serial_struct32>() as u64,
        ) != 0 {
            err = EFAULT.wrapping_neg();
        }
    }
    err
}

#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_compat_ioctl")]
extern "C" fn tty_compat_ioctl(file: *mut file, cmd: u32, arg: u64) -> i64 {
    let tty: *mut tty_struct = file_tty(file);
    let mut ld: *mut tty_ldisc = core::ptr::null_mut();
    let mut retval: i32 = ENOIOCTLCMD.wrapping_neg();
    match cmd {
        0x5401..=0x5408 | 0x540f..=0x541a | 0x5423 | 0x5424 | 0x5429 | 0x542e | 0x542f
            | 0x5432..=0x5435 | 0x5456 | 0x5457 | 0x5459 | 0x545d
            | 1076646955..=1076646957 | 2147767346 | 2147767360 | 2147775543 | 2147775574
            | 2150388778 => {
            return tty_ioctl(file, cmd, compat_ptr(arg as u32) as u64);
        }
        0x5409..=0x540e | 0x541d | 0x5422 | 0x5425 | 0x5427 | 0x5428 | 0x5437 | 21569
            | 0x5453 | 0x545c => {
            return tty_ioctl(file, cmd, arg);
        }
        _ => {}
    }
    if tty_paranoia_check(
        tty,
        file_inode(file as *const file),
        c"tty_ioctl".as_ptr() as *const u8,
    ) != 0 {
        return EINVAL.wrapping_neg() as i64;
    }
    match cmd {
        0x541f => {
            return compat_tty_tiocsserial(
                tty,
                compat_ptr(arg as u32) as *mut serial_struct32,
            ) as i64;
        }
        0x541e => {
            return compat_tty_tiocgserial(
                tty,
                compat_ptr(arg as u32) as *mut serial_struct32,
            ) as i64;
        }
        _ => {}
    }
    if (unsafe { (*(*tty).ops).compat_ioctl }) != None {
        retval = unsafe { (*(*tty).ops).compat_ioctl.unwrap()(tty, cmd, arg) as i32 };
        if retval != ENOIOCTLCMD.wrapping_neg() {
            return retval as i64;
        }
    }
    ld = unsafe { tty_ldisc_ref_wait(tty) };
    if ::slate_support::opaque_is_null(ld) {
        return hung_up_tty_compat_ioctl(file, cmd, arg);
    }
    if (unsafe { (*(*ld).ops).compat_ioctl }) != None {
        retval = unsafe { (*(*ld).ops).compat_ioctl.unwrap()(tty, cmd, arg) };
    }
    if retval == ENOIOCTLCMD.wrapping_neg() && (unsafe { (*(*ld).ops).ioctl }) != None {
        retval = unsafe {
            (*(*ld).ops).ioctl.unwrap()(tty, (compat_ptr(cmd) as u64) as u32, arg)
        };
    }
    unsafe { tty_ldisc_deref(ld) };
    retval as i64
}

#[unsafe(link_section = ".text.slate_distinct.tty_io.this_tty")]
extern "C" fn this_tty(t: *const (), file: *mut file, fd: u32) -> i32 {
    if likely!((unsafe { (*(*file).f_op).read_iter }) != Some(tty_read)) != 0 {
        return 0;
    }
    (if file_tty(file) != (t as *mut tty_struct) { 0u32 } else { fd.wrapping_add(1) })
        as i32
}

// This implements the "Secure Attention Key" ---  the idea is to
// prevent trojan horses by killing all processes associated with this
// tty when the user hits the "Secure Attention Key".  Required for
// super-paranoid applications --- see the Orange Book for more details.
//
// This code could be nicer; ideally it should send a HUP, wait a few
// seconds, then send a INT, and then a KILL signal.  But you then
// have to coordinate with the init process, since all processes associated
// with the current tty must be dead before the new getty is allowed
// to spawn.
//
// Now, if it would be correct ;-/ The current code has a nasty hole -
// it doesn't catch files in flight. We may send the descriptor to ourselves
// via AF_UNIX socket, close it and later fetch from socket. FIXME.
//
// Nasty bug: do_SAK is being called in interrupt context.  This can
// deadlock.  We punt it up to process context.  AKPM - 16Mar2001
#[unsafe(link_section = ".text.slate_distinct.tty_io.do_SAK_work")]
extern "C" fn do_SAK_work(work: *mut work_struct) {
    let tty: *mut tty_struct = container_of__5!(work, tty_struct);
    __do_SAK(tty);
}

/// The tq handling here is a little racy - tty->SAK_work may already be queued.
/// Fortunately we don't need to worry, because if ->SAK_work is already queued,
/// the values which we write to it will be identical to the values which it
/// already has. --akpm
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.do_SAK")]
extern "C" fn do_SAK(tty: *mut tty_struct) {
    if ::slate_support::opaque_is_null(tty) {
        return;
    }
    schedule_work(unsafe { core::ptr::addr_of_mut!((*tty).SAK_work) });
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_do_SAK_678: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct)>, *mut ()>(
        Some(do_SAK),
    )
};

/// Must put_device() after it's unused!
fn tty_get_device(tty: *mut tty_struct) -> *mut device {
    let devt: u32 = tty_devnum(tty);
    class_find_device_by_devt(core::ptr::addr_of!(tty_class.0), devt)
}

/// alloc_tty_struct - allocate a new tty
/// @driver: driver which will handle the returned tty
/// @idx: minor of the tty
///
/// This subroutine allocates and initializes a tty structure.
///
/// Locking: none - @tty in question is not exposed at this point
#[unsafe(no_mangle)]
extern "C" fn alloc_tty_struct(driver: *mut tty_driver, idx: i32) -> *mut tty_struct {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_types_h_195 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_6: spinlock = unsafe { core::mem::zeroed() };
    let mut __slate_compound_7: spinlock = unsafe { core::mem::zeroed() };
    let mut __slate_compound_8: spinlock = unsafe { core::mem::zeroed() };
    let mut __slate_compound_9: __SlateRecord_types_h_195 = unsafe {
        core::mem::zeroed()
    };
    let mut tty: *mut tty_struct = core::ptr::null_mut();
    let mut __v0: *mut tty_struct;
    let __obj_size: u64 = size_mul(core::mem::size_of::<tty_struct>() as u64, 1u64);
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
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                | ((1u64 << (___GFP_ACCOUNT_BIT as i32)) as u32),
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
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                | ((1u64 << (___GFP_ACCOUNT_BIT as i32)) as u32),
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
    __v0 = __v1 as *mut tty_struct;
    tty = __v0;
    if ::slate_support::opaque_is_null(tty) {
        return core::ptr::null_mut::<tty_struct>();
    }
    kref_init(unsafe { core::ptr::addr_of_mut!((*tty).kref) });
    if (unsafe { tty_ldisc_init(tty) }) != 0 {
        unsafe { kfree(tty as *const ()) };
        return core::ptr::null_mut::<tty_struct>();
    }
    unsafe {
        (*tty).ctrl.session = core::ptr::null_mut::<pid>();
        (*tty).ctrl.pgrp = core::ptr::null_mut::<pid>();
    }
    __mutex_init(
        unsafe { core::ptr::addr_of_mut!((*tty).legacy_mutex) },
        c"&tty->legacy_mutex".as_ptr() as *const u8,
        core::ptr::addr_of_mut!(__key__3103),
    );
    __mutex_init(
        unsafe { core::ptr::addr_of_mut!((*tty).throttle_mutex) },
        c"&tty->throttle_mutex".as_ptr() as *const u8,
        core::ptr::addr_of_mut!(__key__3104),
    );
    unsafe {
        __init_rwsem(
            core::ptr::addr_of_mut!((*tty).termios_rwsem),
            c"&tty->termios_rwsem".as_ptr() as *const u8,
            core::ptr::addr_of_mut!(__key__3105),
        )
    };
    __mutex_init(
        unsafe { core::ptr::addr_of_mut!((*tty).winsize_mutex) },
        c"&tty->winsize_mutex".as_ptr() as *const u8,
        core::ptr::addr_of_mut!(__key__3106),
    );
    unsafe {
        __init_ldsem(
            core::ptr::addr_of_mut!((*tty).ldisc_sem),
            c"&tty->ldisc_sem".as_ptr() as *const u8,
            core::ptr::addr_of_mut!(__key__3107),
        )
    };
    unsafe {
        __init_waitqueue_head(
            core::ptr::addr_of_mut!((*tty).write_wait),
            c"&tty->write_wait".as_ptr() as *const u8,
            core::ptr::addr_of_mut!(__key__3108),
        )
    };
    unsafe {
        __init_waitqueue_head(
            core::ptr::addr_of_mut!((*tty).read_wait),
            c"&tty->read_wait".as_ptr() as *const u8,
            core::ptr::addr_of_mut!(__key__3109),
        )
    };
    unsafe {
        __init_waitqueue_head(
            core::ptr::addr_of_mut!((*tty).break_wait),
            c"&tty->break_wait".as_ptr() as *const u8,
            core::ptr::addr_of_mut!(__key__3110),
        )
    };
    __init_work(unsafe { core::ptr::addr_of_mut!((*tty).hangup_work) }, 0i32);
    unsafe {
        (*core::ptr::addr_of_mut!((*tty).hangup_work)).data = *{
            __slate_compound_5 = __SlateRecord_types_h_195 {
                counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32)).wrapping_sub(1)
                    << (WORK_OFFQ_POOL_SHIFT as i32)) as i64,
            };
            core::ptr::addr_of_mut!(__slate_compound_5)
        };
    }
    INIT_LIST_HEAD(
        unsafe {
            core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*tty).hangup_work)).entry)
        },
    );
    unsafe {
        (*core::ptr::addr_of_mut!((*tty).hangup_work)).func = Some(do_tty_hangup);
    }
    __mutex_init(
        unsafe { core::ptr::addr_of_mut!((*tty).atomic_write_lock) },
        c"&tty->atomic_write_lock".as_ptr() as *const u8,
        core::ptr::addr_of_mut!(__key__3112),
    );
    spinlock_check(unsafe { core::ptr::addr_of_mut!((*tty).ctrl.lock) });
    unsafe {
        *core::ptr::addr_of_mut!((*tty).ctrl.lock) = *{
            __slate_compound_6 = spinlock {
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
            core::ptr::addr_of_mut!(__slate_compound_6)
        };
    }
    spinlock_check(unsafe { core::ptr::addr_of_mut!((*tty).flow.lock) });
    unsafe {
        *core::ptr::addr_of_mut!((*tty).flow.lock) = *{
            __slate_compound_7 = spinlock {
                __slate_anon_0: {
                    let mut __t2: __SlateRecord_spinlock_types_h_18 = core::mem::zeroed();
                    __t2.rlock = raw_spinlock {
                        raw_lock: qspinlock {
                            __slate_anon_0: {
                                let mut __t3: __SlateRecord_qspinlock_types_h_15 = core::mem::zeroed();
                                __t3.val = __SlateRecord_types_h_188 {
                                    counter: 0,
                                };
                                __t3
                            },
                        },
                    };
                    __t2
                },
            };
            core::ptr::addr_of_mut!(__slate_compound_7)
        };
    }
    spinlock_check(unsafe { core::ptr::addr_of_mut!((*tty).files_lock) });
    unsafe {
        *core::ptr::addr_of_mut!((*tty).files_lock) = *{
            __slate_compound_8 = spinlock {
                __slate_anon_0: {
                    let mut __t4: __SlateRecord_spinlock_types_h_18 = core::mem::zeroed();
                    __t4.rlock = raw_spinlock {
                        raw_lock: qspinlock {
                            __slate_anon_0: {
                                let mut __t5: __SlateRecord_qspinlock_types_h_15 = core::mem::zeroed();
                                __t5.val = __SlateRecord_types_h_188 {
                                    counter: 0,
                                };
                                __t5
                            },
                        },
                    };
                    __t4
                },
            };
            core::ptr::addr_of_mut!(__slate_compound_8)
        };
    }
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*tty).tty_files) });
    __init_work(unsafe { core::ptr::addr_of_mut!((*tty).SAK_work) }, 0i32);
    unsafe {
        (*core::ptr::addr_of_mut!((*tty).SAK_work)).data = *{
            __slate_compound_9 = __SlateRecord_types_h_195 {
                counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32)).wrapping_sub(1)
                    << (WORK_OFFQ_POOL_SHIFT as i32)) as i64,
            };
            core::ptr::addr_of_mut!(__slate_compound_9)
        };
    }
    INIT_LIST_HEAD(
        unsafe {
            core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*tty).SAK_work)).entry)
        },
    );
    unsafe {
        (*core::ptr::addr_of_mut!((*tty).SAK_work)).func = Some(do_SAK_work);
        (*tty).driver = driver;
        (*tty).ops = (*driver).ops;
        (*tty).index = idx;
    }
    tty_line_name(driver, idx, unsafe { (*tty).name.as_mut_ptr() });
    unsafe {
        (*tty).dev = tty_get_device(tty);
    }
    tty
}

static mut __key__3103: lock_class_key = lock_class_key::ZERO;

static mut __key__3104: lock_class_key = lock_class_key::ZERO;

static mut __key__3105: lock_class_key = unsafe { core::mem::zeroed() };

static mut __key__3106: lock_class_key = lock_class_key::ZERO;

static mut __key__3107: lock_class_key = lock_class_key::ZERO;

static mut __key__3108: lock_class_key = unsafe { core::mem::zeroed() };

static mut __key__3109: lock_class_key = unsafe { core::mem::zeroed() };

static mut __key__3110: lock_class_key = unsafe { core::mem::zeroed() };

static mut __key__3111: lock_class_key = lock_class_key::ZERO;

static mut __key__3112: lock_class_key = lock_class_key::ZERO;

static mut __key__3117: lock_class_key = lock_class_key::ZERO;

/// tty_put_char - write one character to a tty
/// @tty: tty
/// @ch: character to write
///
/// Write one byte to the @tty using the provided @tty->ops->put_char() method
/// if present.
///
/// Note: the specific put_char operation in the driver layer may go
/// away soon. Don't call it directly, use this method
///
/// Return: the number of characters successfully output.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_put_char")]
extern "C" fn tty_put_char(tty: *mut tty_struct, mut ch: u8) -> i32 {
    if (unsafe { (*(*tty).ops).put_char }) != None {
        return unsafe { (*(*tty).ops).put_char.unwrap()(tty, ch) };
    }
    unsafe {
        (*(*tty).ops).write.unwrap()(tty, core::ptr::addr_of_mut!(ch) as *const u8, 1u64)
            as i32
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_put_char_679: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct, u8) -> i32>, *mut ()>(
        Some(tty_put_char),
    )
};

fn tty_cdev_add(driver: *mut tty_driver, dev: u32, index: u32, count: u32) -> i32 {
    let mut err: i32 = 0;
    // init here, since reused cdevs cause crashes
    unsafe {
        *(*driver).cdevs.wrapping_offset(index as isize) = cdev_alloc();
    }
    if ::slate_support::opaque_is_null(
        unsafe { *(*driver).cdevs.wrapping_offset(index as isize) },
    ) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*(*(*driver).cdevs.wrapping_offset(index as isize))).ops = core::ptr::addr_of!(tty_fops.0);
        (*(*(*driver).cdevs.wrapping_offset(index as isize))).owner = (*driver).owner;
    }
    err = unsafe {
        cdev_add(*(*driver).cdevs.wrapping_offset(index as isize), dev, count)
    };
    if err != 0 {
        unsafe {
            kobject_put(
                core::ptr::addr_of_mut!((*(*(*driver).cdevs
                    .wrapping_offset(index as isize))).kobj),
            )
        };
        unsafe {
            *(*driver).cdevs.wrapping_offset(index as isize) = core::ptr::null_mut::<cdev>();
        }
    }
    err
}

/// tty_register_device - register a tty device
/// @driver: the tty driver that describes the tty device
/// @index: the index in the tty driver for this tty device
/// @device: a struct device that is associated with this tty device.
/// 	This field is optional, if there is no known struct device
/// 	for this tty device it can be set to NULL safely.
///
/// This call is required to be made to register an individual tty device
/// if the tty driver's flags have the %TTY_DRIVER_DYNAMIC_DEV bit set.  If
/// that bit is not set, this function should not be called by a tty
/// driver.
///
/// Locking: ??
///
/// Return: A pointer to the struct device for this tty device (or
/// ERR_PTR(-EFOO) on error).
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_register_device")]
extern "C" fn tty_register_device(
    driver: *mut tty_driver,
    index: u32,
    device: *mut device,
) -> *mut device {
    tty_register_device_attr(
        driver,
        index,
        device,
        core::ptr::null_mut::<()>(),
        core::ptr::null_mut::<*const attribute_group>(),
    )
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_register_device_680: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_driver, u32, *mut device) -> *mut device>, *mut ()>(
        Some(tty_register_device),
    )
};

#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_device_create_release")]
extern "C" fn tty_device_create_release(dev: *mut device) {
    dev_dbg__2!(dev, c"releasing...\n".as_ptr() as *mut u8);
    unsafe { kfree(dev as *const ()) };
}

/// tty_register_device_attr - register a tty device
/// @driver: the tty driver that describes the tty device
/// @index: the index in the tty driver for this tty device
/// @device: a struct device that is associated with this tty device.
/// 	This field is optional, if there is no known struct device
/// 	for this tty device it can be set to %NULL safely.
/// @drvdata: Driver data to be set to device.
/// @attr_grp: Attribute group to be set on device.
///
/// This call is required to be made to register an individual tty device if the
/// tty driver's flags have the %TTY_DRIVER_DYNAMIC_DEV bit set. If that bit is
/// not set, this function should not be called by a tty driver.
///
/// Locking: ??
///
/// Return: A pointer to the struct device for this tty device (or
/// ERR_PTR(-EFOO) on error).
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_register_device_attr")]
extern "C" fn tty_register_device_attr(
    driver: *mut tty_driver,
    index: u32,
    device: *mut device,
    drvdata: *mut (),
    attr_grp: *mut *const attribute_group,
) -> *mut device {
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut name: __SlateAlign16<[u8; 64]> = __SlateAlign16([0u8; 64]);
    let devt: u32 = unsafe {
        (MKDEV!((*driver).major, (*driver).minor_start) as u32).wrapping_add(index)
    };
    let mut tp: *mut ktermios = core::ptr::null_mut();
    let mut dev: *mut device = core::ptr::null_mut();
    let mut retval: i32 = 0;
    if index >= unsafe { (*driver).num } {
        unsafe {
            printk__3!(
                c"\x013%s: Attempt to register invalid tty line number (%d)\n".as_ptr()
                    as *mut u8,
                (*driver).name,
                index
            );
        }
        return ERR_PTR(EINVAL.wrapping_neg() as i64) as *mut device;
    }
    if (unsafe { (*driver).r#type }) == TTY_DRIVER_TYPE_PTY {
        pty_line_name(driver, index as i32, name.0.as_mut_ptr());
    } else {
        tty_line_name(driver, index as i32, name.0.as_mut_ptr());
    }
    let mut __v1: *mut device;
    let __obj_size: u64 = size_mul(core::mem::size_of::<device>() as u64, 1u64);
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
    __v1 = __v2 as *mut device;
    dev = __v1;
    if ::slate_support::opaque_is_null(dev) {
        return ERR_PTR(ENOMEM.wrapping_neg() as i64) as *mut device;
    }
    unsafe {
        (*dev).devt = devt;
        (*dev).class = core::ptr::addr_of!(tty_class.0);
        (*dev).parent = device;
        (*dev).release = Some(tty_device_create_release);
    }
    unsafe { dev_set_name(dev, c"%s".as_ptr() as *const u8, name.0.as_mut_ptr()) };
    unsafe {
        (*dev).groups = attr_grp;
    }
    dev_set_drvdata(dev, drvdata);
    dev_set_uevent_suppress(dev, 1i32);
    retval = unsafe { device_register(dev) };
    if retval == 0 {
        '__slate_break_6: {
            if (unsafe { (*driver).flags }) & (TTY_DRIVER_DYNAMIC_ALLOC as u64) == 0 {
                if (unsafe { (*driver).flags }) & (TTY_DRIVER_RESET_SAVED_TERMIOS as u64)
                    != 0 {
                    // Free any saved termios data so that the termios
                    // state is reset when reusing a minor number.
                    tp = unsafe { *(*driver).termios.wrapping_offset(index as isize) };
                    if !::slate_support::opaque_is_null(tp) {
                        unsafe {
                            *(*driver).termios.wrapping_offset(index as isize) = core::ptr::null_mut::<ktermios>();
                        }
                        unsafe { kfree(tp as *const ()) };
                    }
                }
                retval = tty_cdev_add(driver, devt, index, 1u32);
                if retval != 0 {
                    break '__slate_break_6;
                }
            }
            dev_set_uevent_suppress(dev, 0i32);
            unsafe { kobject_uevent(core::ptr::addr_of_mut!((*dev).kobj), KOBJ_ADD) };
            return dev;
        }
        unsafe { device_del(dev) };
    }
    unsafe { put_device(dev) };
    ERR_PTR(retval as i64) as *mut device
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_register_device_attr_681: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_driver, u32, *mut device, *mut (), *mut *const attribute_group) -> *mut device>, *mut ()>(
        Some(tty_register_device_attr),
    )
};

/// tty_unregister_device - unregister a tty device
/// @driver: the tty driver that describes the tty device
/// @index: the index in the tty driver for this tty device
///
/// If a tty device is registered with a call to tty_register_device() then
/// this function must be called when the tty device is gone.
///
/// Locking: ??
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_unregister_device")]
extern "C" fn tty_unregister_device(driver: *mut tty_driver, index: u32) {
    unsafe {
        device_destroy(
            core::ptr::addr_of!(tty_class.0),
            (MKDEV!((*driver).major, (*driver).minor_start) as u32).wrapping_add(index),
        )
    };
    if (unsafe { (*driver).flags }) & (TTY_DRIVER_DYNAMIC_ALLOC as u64) == 0
        && !::slate_support::opaque_is_null(
            unsafe { *(*driver).cdevs.wrapping_offset(index as isize) },
        ) {
        unsafe { cdev_del(*(*driver).cdevs.wrapping_offset(index as isize)) };
        unsafe {
            *(*driver).cdevs.wrapping_offset(index as isize) = core::ptr::null_mut::<cdev>();
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_unregister_device_682: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_driver, u32)>, *mut ()>(
        Some(tty_unregister_device),
    )
};

/// __tty_alloc_driver - allocate tty driver
/// @lines: count of lines this driver can handle at most
/// @owner: module which is responsible for this driver
/// @flags: some of enum tty_driver_flag, will be set in driver->flags
///
/// This should not be called directly, tty_alloc_driver() should be used
/// instead.
///
/// Returns: struct tty_driver or a PTR-encoded error (use IS_ERR() and friends).
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.__tty_alloc_driver")]
extern "C" fn __tty_alloc_driver(
    lines: u32,
    owner: *mut module,
    flags: u64,
) -> *mut tty_driver {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_9: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_10: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_14: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_15: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_19: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_20: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_24: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_25: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut driver: *mut tty_driver = core::ptr::null_mut();
    let mut cdevs: u32 = 1;
    let mut err: i32 = 0;
    if lines == 0 || flags & (TTY_DRIVER_UNNUMBERED_NODE as u64) != 0 && lines > 1 {
        return ERR_PTR(EINVAL.wrapping_neg() as i64) as *mut tty_driver;
    }
    let mut __v0: *mut tty_driver;
    let __obj_size: u64 = size_mul(core::mem::size_of::<tty_driver>() as u64, 1u64);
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
    __v0 = __v1 as *mut tty_driver;
    driver = __v0;
    if ::slate_support::opaque_is_null(driver) {
        return ERR_PTR(ENOMEM.wrapping_neg() as i64) as *mut tty_driver;
    }
    kref_init(unsafe { core::ptr::addr_of_mut!((*driver).kref) });
    unsafe {
        (*driver).num = lines;
        (*driver).owner = owner;
        (*driver).flags = flags;
    }
    '__slate_break_5: {
        if flags & (TTY_DRIVER_DEVPTS_MEM as u64) == 0 {
            let mut __v6: *mut *mut tty_struct;
            let __obj_size: u64 = size_mul(
                core::mem::size_of::<*mut tty_struct>() as u64,
                lines as u64,
            );
            let mut __v7: *mut ();
            let mut __v8: *mut ();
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
                            __slate_compound_9 = __SlateRecord_slab_h_532 {};
                            core::ptr::addr_of_mut!(__slate_compound_9)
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
                            __slate_compound_10 = __SlateRecord_slab_h_532 {};
                            core::ptr::addr_of_mut!(__slate_compound_10)
                        }
                    },
                );
            }
            __v8 = _res;
            __v7 = __v8;
            __v6 = __v7 as *mut *mut tty_struct;
            unsafe {
                (*driver).ttys = __v6;
            }
            let mut __v11: *mut *mut ktermios;
            let __obj_size: u64 = size_mul(
                core::mem::size_of::<*mut ktermios>() as u64,
                lines as u64,
            );
            let mut __v12: *mut ();
            let mut __v13: *mut ();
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
                            __slate_compound_14 = __SlateRecord_slab_h_532 {};
                            core::ptr::addr_of_mut!(__slate_compound_14)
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
                            __slate_compound_15 = __SlateRecord_slab_h_532 {};
                            core::ptr::addr_of_mut!(__slate_compound_15)
                        }
                    },
                );
            }
            __v13 = _res;
            __v12 = __v13;
            __v11 = __v12 as *mut *mut ktermios;
            unsafe {
                (*driver).termios = __v11;
            }
            if ::slate_support::opaque_is_null(unsafe { (*driver).ttys })
                || ::slate_support::opaque_is_null(unsafe { (*driver).termios }) {
                err = ENOMEM.wrapping_neg();
                break '__slate_break_5;
            }
        }
        if flags & (TTY_DRIVER_DYNAMIC_ALLOC as u64) == 0 {
            let mut __v16: *mut *mut tty_port;
            let __obj_size: u64 = size_mul(
                core::mem::size_of::<*mut tty_port>() as u64,
                lines as u64,
            );
            let mut __v17: *mut ();
            let mut __v18: *mut ();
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
                            __slate_compound_19 = __SlateRecord_slab_h_532 {};
                            core::ptr::addr_of_mut!(__slate_compound_19)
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
                            __slate_compound_20 = __SlateRecord_slab_h_532 {};
                            core::ptr::addr_of_mut!(__slate_compound_20)
                        }
                    },
                );
            }
            __v18 = _res;
            __v17 = __v18;
            __v16 = __v17 as *mut *mut tty_port;
            unsafe {
                (*driver).ports = __v16;
            }
            if ::slate_support::opaque_is_null(unsafe { (*driver).ports }) {
                err = ENOMEM.wrapping_neg();
                break '__slate_break_5;
            }
            cdevs = lines;
        }
        let mut __v21: *mut *mut cdev;
        let __obj_size: u64 = size_mul(
            core::mem::size_of::<*mut cdev>() as u64,
            cdevs as u64,
        );
        let mut __v22: *mut ();
        let mut __v23: *mut ();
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
                        __slate_compound_24 = __SlateRecord_slab_h_532 {};
                        core::ptr::addr_of_mut!(__slate_compound_24)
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
                        __slate_compound_25 = __SlateRecord_slab_h_532 {};
                        core::ptr::addr_of_mut!(__slate_compound_25)
                    }
                },
            );
        }
        __v23 = _res;
        __v22 = __v23;
        __v21 = __v22 as *mut *mut cdev;
        unsafe {
            (*driver).cdevs = __v21;
        }
        if ::slate_support::opaque_is_null(unsafe { (*driver).cdevs }) {
            err = ENOMEM.wrapping_neg();
        } else {
            return driver;
        }
    }
    unsafe { kfree((*driver).ports as *const ()) };
    unsafe { kfree((*driver).ttys as *const ()) };
    unsafe { kfree((*driver).termios as *const ()) };
    unsafe { kfree((*driver).cdevs as *const ()) };
    unsafe { kfree(driver as *const ()) };
    ERR_PTR(err as i64) as *mut tty_driver
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___tty_alloc_driver_683: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32, *mut module, u64) -> *mut tty_driver>, *mut ()>(
        Some(__tty_alloc_driver),
    )
};

#[unsafe(link_section = ".text.slate_distinct.tty_io.destruct_tty_driver")]
extern "C" fn destruct_tty_driver(kref: *mut kref) {
    let driver: *mut tty_driver = container_of__6!(kref, tty_driver);
    let mut i: i32 = 0;
    let mut tp: *mut ktermios = core::ptr::null_mut();
    if (unsafe { (*driver).flags }) & (TTY_DRIVER_INSTALLED as u64) != 0 {
        i = 0;
        while (i as u32) < unsafe { (*driver).num } {
            tp = unsafe { *(*driver).termios.wrapping_offset(i as isize) };
            if !::slate_support::opaque_is_null(tp) {
                unsafe {
                    *(*driver).termios.wrapping_offset(i as isize) = core::ptr::null_mut::<ktermios>();
                }
                unsafe { kfree(tp as *const ()) };
            }
            if (unsafe { (*driver).flags }) & (TTY_DRIVER_DYNAMIC_DEV as u64) == 0 {
                tty_unregister_device(driver, i as u32);
            }
            i = i.wrapping_add(1);
        }
        unsafe { proc_tty_unregister_driver(driver) };
        if (unsafe { (*driver).flags }) & (TTY_DRIVER_DYNAMIC_ALLOC as u64) != 0 {
            unsafe { cdev_del(*(*driver).cdevs.wrapping_offset(0 as isize)) };
        }
    }
    unsafe { kfree((*driver).cdevs as *const ()) };
    unsafe { kfree((*driver).ports as *const ()) };
    unsafe { kfree((*driver).termios as *const ()) };
    unsafe { kfree((*driver).ttys as *const ()) };
    unsafe { kfree(driver as *const ()) };
}

/// tty_driver_kref_put - drop a reference to a tty driver
/// @driver: driver of which to drop the reference
///
/// The final put will destroy and free up the driver.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_driver_kref_put")]
extern "C" fn tty_driver_kref_put(driver: *mut tty_driver) {
    kref_put(
        unsafe { core::ptr::addr_of_mut!((*driver).kref) },
        Some(destruct_tty_driver),
    );
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_driver_kref_put_684: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_driver)>, *mut ()>(
        Some(tty_driver_kref_put),
    )
};

/// tty_register_driver - register a tty driver
/// @driver: driver to register
///
/// Called by a tty driver to register itself.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_register_driver")]
extern "C" fn tty_register_driver(driver: *mut tty_driver) -> i32 {
    let mut error: i32 = 0;
    let mut i: i32 = 0;
    let mut dev: u32 = 0;
    let mut d: *mut device = core::ptr::null_mut();
    if (unsafe { (*driver).major }) == 0 {
        error = unsafe {
            alloc_chrdev_region(
                core::ptr::addr_of_mut!(dev),
                (*driver).minor_start as u32,
                (*driver).num,
                (*driver).name,
            )
        };
        if error == 0 {
            unsafe {
                (*driver).major = MAJOR!(dev) as i32;
                (*driver).minor_start = MINOR!(dev) as i32;
            }
        }
    } else {
        dev = unsafe { MKDEV!((*driver).major, (*driver).minor_start) as u32 };
        error = unsafe { register_chrdev_region(dev, (*driver).num, (*driver).name) };
    }
    if error >= 0 {
        // Drivers that do not define driver_name are potentially in-memory devices
        // like vty, which generally do not require special workqueue settings.
        '__slate_break_0: {
            if (unsafe { (*driver).flags }) & (TTY_DRIVER_NO_WORKQUEUE as u64) == 0
                && !::slate_support::opaque_is_null(unsafe { (*driver).driver_name }) {
                let mut __v1: *mut workqueue_struct;
                let mut __v2: *mut workqueue_struct;
                let mut _res: *mut workqueue_struct = core::ptr::null_mut();
                if mem_alloc_profiling_enabled() {
                    let mut _old: *mut alloc_tag = core::ptr::null_mut();
                    _old = core::ptr::null_mut::<alloc_tag>();
                    _res = unsafe {
                        alloc_workqueue_noprof(
                            c"%s-%s".as_ptr() as *const u8,
                            ((WQ_UNBOUND as i32) | (WQ_SYSFS as i32)) as u32,
                            0i32,
                            (*driver).name,
                            (*driver).driver_name,
                        )
                    };
                    alloc_tag_restore!();
                } else {
                    _res = unsafe {
                        alloc_workqueue_noprof(
                            c"%s-%s".as_ptr() as *const u8,
                            ((WQ_UNBOUND as i32) | (WQ_SYSFS as i32)) as u32,
                            0i32,
                            (*driver).name,
                            (*driver).driver_name,
                        )
                    };
                }
                __v2 = _res;
                __v1 = __v2;
                unsafe {
                    (*driver).flip_wq = __v1;
                }
                if ::slate_support::opaque_is_null(unsafe { (*driver).flip_wq }) {
                    error = ENOMEM.wrapping_neg();
                    break '__slate_break_0;
                }
                i = 0;
                while (i as u32) < unsafe { (*driver).num } {
                    if !::slate_support::opaque_is_null(
                        unsafe { *(*driver).ports.wrapping_offset(i as isize) },
                    ) {
                        tty_port_link_driver_wq(
                            unsafe { *(*driver).ports.wrapping_offset(i as isize) },
                            driver,
                        );
                    }
                    i = i.wrapping_add(1);
                }
            }
            '__slate_break_4: {
                if (unsafe { (*driver).flags }) & (TTY_DRIVER_DYNAMIC_ALLOC as u64)
                    != 0 {
                    error = tty_cdev_add(driver, dev, 0u32, unsafe { (*driver).num });
                    if error != 0 {
                        break '__slate_break_4;
                    }
                }
                {
                    let mut scope: __SlateRecord_mutex_h_253 = class_mutex_constructor(
                        core::ptr::addr_of_mut!(tty_mutex),
                    );
                    let __slate_cleanup_ptr_5 = core::ptr::addr_of_mut!(scope) as *mut _;
                    let __slate_cleanup_5 = ::slate_support::Guard(
                        &mut || class_mutex_destructor(__slate_cleanup_ptr_5 as *mut _),
                    );
                    let mut __UNIQUE_ID_unlock_686: *mut __SlateRecord_mutex_h_253 = ((core::ptr::addr_of_mut!(tty_mutex)
                        as u64) as *mut ()) as *mut __SlateRecord_mutex_h_253;
                    let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_686)
                        as *mut _;
                    let __slate_cleanup_6 = ::slate_support::Guard(
                        &mut || __class_mutex_cleanup_ctx(
                            __slate_cleanup_ptr_6 as *mut _,
                        ),
                    );
                    while !::slate_support::opaque_is_null(class_mutex_lock_ptr(&scope))
                        || !__is_cond_ptr__3!() {
                        if false {
                            break;
                        } else {
                            list_add(
                                unsafe { core::ptr::addr_of_mut!((*driver).tty_drivers) },
                                core::ptr::addr_of_mut!(tty_drivers),
                            );
                        }
                        break;
                    }
                }
                if (unsafe { (*driver).flags }) & (TTY_DRIVER_DYNAMIC_DEV as u64) == 0 {
                    i = 0;
                    while (i as u32) < unsafe { (*driver).num } {
                        d = tty_register_device(
                            driver,
                            i as u32,
                            core::ptr::null_mut::<device>(),
                        );
                        if IS_ERR(d as *const ()) {
                            error = PTR_ERR(d as *const ()) as i32;
                            i = i.wrapping_sub(1);
                            while i >= 0 {
                                tty_unregister_device(driver, i as u32);
                                i = i.wrapping_sub(1);
                            }
                            {
                                let mut scope: __SlateRecord_mutex_h_253 = class_mutex_constructor(
                                    core::ptr::addr_of_mut!(tty_mutex),
                                );
                                let __slate_cleanup_ptr_9 = core::ptr::addr_of_mut!(scope)
                                    as *mut _;
                                let __slate_cleanup_9 = ::slate_support::Guard(
                                    &mut || class_mutex_destructor(
                                        __slate_cleanup_ptr_9 as *mut _,
                                    ),
                                );
                                let mut __UNIQUE_ID_unlock_688: *mut __SlateRecord_mutex_h_253 = ((core::ptr::addr_of_mut!(tty_mutex)
                                    as u64) as *mut ()) as *mut __SlateRecord_mutex_h_253;
                                let __slate_cleanup_ptr_10 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_688)
                                    as *mut _;
                                let __slate_cleanup_10 = ::slate_support::Guard(
                                    &mut || __class_mutex_cleanup_ctx(
                                        __slate_cleanup_ptr_10 as *mut _,
                                    ),
                                );
                                while !::slate_support::opaque_is_null(
                                    class_mutex_lock_ptr(&scope),
                                ) || !__is_cond_ptr__3!() {
                                    if false {
                                        break;
                                    } else {
                                        list_del(
                                            unsafe { core::ptr::addr_of_mut!((*driver).tty_drivers) },
                                        );
                                    }
                                    break;
                                }
                            }
                            break '__slate_break_4;
                        }
                        i = i.wrapping_add(1);
                    }
                }
                unsafe { proc_tty_register_driver(driver) };
                unsafe {
                    (*driver).flags |= TTY_DRIVER_INSTALLED as u64;
                }
                return 0;
            }
            if !::slate_support::opaque_is_null(unsafe { (*driver).flip_wq }) {
                unsafe { destroy_workqueue((*driver).flip_wq) };
            }
        }
        unsafe { unregister_chrdev_region(dev, (*driver).num) };
    }
    error
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_register_driver_689: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_driver) -> i32>, *mut ()>(
        Some(tty_register_driver),
    )
};

/// tty_unregister_driver - unregister a tty driver
/// @driver: driver to unregister
///
/// Called by a tty driver to unregister itself.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_unregister_driver")]
extern "C" fn tty_unregister_driver(driver: *mut tty_driver) {
    unsafe {
        unregister_chrdev_region(
            MKDEV!((*driver).major, (*driver).minor_start) as u32,
            (*driver).num,
        )
    };
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_constructor(
            core::ptr::addr_of_mut!(tty_mutex),
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_691: *mut __SlateRecord_mutex_h_253 = ((core::ptr::addr_of_mut!(tty_mutex)
            as u64) as *mut ()) as *mut __SlateRecord_mutex_h_253;
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_691)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_mutex_lock_ptr(&scope))
            || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                list_del(unsafe { core::ptr::addr_of_mut!((*driver).tty_drivers) });
            }
            break;
        }
    }
    if !::slate_support::opaque_is_null(unsafe { (*driver).flip_wq }) {
        unsafe { destroy_workqueue((*driver).flip_wq) };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_unregister_driver_692: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_driver)>, *mut ()>(
        Some(tty_unregister_driver),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_devnum")]
extern "C" fn tty_devnum(tty: *mut tty_struct) -> u32 {
    unsafe {
        MKDEV!((*(*tty).driver).major, (*(*tty).driver).minor_start)
            .wrapping_add((*tty).index) as u32
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_devnum_693: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut tty_struct) -> u32>, *mut ()>(
        Some(tty_devnum),
    )
};

#[unsafe(no_mangle)]
extern "C" fn tty_default_fops(fops: *mut file_operations) {
    unsafe {
        *fops = tty_fops.0;
    }
}

#[unsafe(link_section = ".text.slate_distinct.tty_io.tty_devnode")]
extern "C" fn tty_devnode(dev: *const device, mode: *mut u16) -> *mut u8 {
    if ::slate_support::opaque_is_null(mode) {
        return core::ptr::null_mut::<u8>();
    }
    if (unsafe { (*dev).devt }) == (MKDEV!(TTYAUX_MAJOR, 0i32) as u32)
        || (unsafe { (*dev).devt }) == (MKDEV!(TTYAUX_MAJOR, 2i32) as u32) {
        unsafe {
            *mode = 0o666;
        }
    }
    core::ptr::null_mut::<u8>()
}

#[unsafe(link_section = ".init.text")]
extern "C" fn tty_class_init() -> i32 {
    unsafe { class_register(core::ptr::addr_of!(tty_class.0)) }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_tty_class_init_695: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(tty_class_init),
    )
};

/// 3/2004 jmc: why do these devices exist?
static mut tty_cdev: cdev = unsafe { core::mem::zeroed() };

static mut console_cdev: cdev = unsafe { core::mem::zeroed() };

#[unsafe(link_section = ".text.slate_distinct.tty_io.show_cons_active")]
extern "C" fn show_cons_active(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut cs: __SlateAlign16<[*mut console; 16]> = __SlateAlign16(
        [0 as *mut console; 16],
    );
    let mut i: i32 = 0;
    let mut c: *mut console = core::ptr::null_mut();
    let mut count: i64 = 0;
    // Hold the console_list_lock to guarantee that no consoles are
    // unregistered until all console processing is complete.
    // This also allows safe traversal of the console list and
    // race-free reading of @flags.
    unsafe { console_list_lock() };
    lockdep_assert_console_list_lock_held();
    c = unsafe { hlist_entry_safe__3!((*core::ptr::addr_of_mut!(console_list)).first) };
    while !::slate_support::opaque_is_null(c) {
        if (unsafe { (*c).device }) != None {
            if !((unsafe { (*c).flags as i32 }) & (CON_NBCON as i32) == 0
                && (unsafe { (*c).write }) == None) {
                if (unsafe { (*c).flags as i32 }) & (CON_ENABLED as i32) != 0 {
                    let __v4: i32 = i;
                    i = __v4.wrapping_add(1);
                    cs.0[__v4 as usize] = c;
                    if (i as u64) >= ARRAY_SIZE!() {
                        break;
                    }
                }
            }
        }
        c = unsafe { hlist_entry_safe__3!((*c).node.next) };
    }
    // Take console_lock to serialize device() callback with
    // other console operations. For example, fg_console is
    // modified under console_lock when switching vt.
    unsafe { console_lock() };
    loop {
        let __v8: i32 = i;
        i = __v8.wrapping_sub(1);
        if __v8 == 0 {
            break;
        }
        let mut index: i32 = unsafe { (*cs.0[i as usize]).index as i32 };
        let drv: *mut tty_driver = unsafe {
            (*cs.0[i as usize]).device
                .unwrap()(cs.0[i as usize], core::ptr::addr_of_mut!(index))
        };
        // don't resolve tty0 as some programs depend on it
        if !::slate_support::opaque_is_null(drv)
            && ((unsafe { (*cs.0[i as usize]).index as i32 }) > 0
                || (unsafe { (*drv).major }) != TTY_MAJOR) {
            count = count
                .wrapping_add(
                    tty_line_name(drv, index, buf.wrapping_offset(count as isize)),
                );
        } else {
            count = count
                .wrapping_add(
                    unsafe {
                        sprintf(
                            buf.wrapping_offset(count as isize),
                            c"%s%d".as_ptr() as *const u8,
                            (*cs.0[i as usize]).name.as_mut_ptr(),
                            (*cs.0[i as usize]).index as i32,
                        ) as i64
                    },
                );
        }
        count = count
            .wrapping_add(
                unsafe {
                    sprintf(
                        buf.wrapping_offset(count as isize),
                        c"%c".as_ptr() as *const u8,
                        if i != 0 { b' ' as i32 } else { b'\n' as i32 },
                    ) as i64
                },
            );
    }
    unsafe { console_unlock() };
    unsafe { console_list_unlock() };
    count
}

static mut dev_attr_active: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"active".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_tty_io_c_3604>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_tty_io_c_3604_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_tty_io_c_3604_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_tty_io_c_3604_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_tty_io_c_3604_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_tty_io_c_3604_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_cons_active),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut cons_dev_attrs: __SlateAlign16<[*mut attribute; 2]> = __SlateAlign16(
    [
        unsafe { core::ptr::addr_of_mut!(dev_attr_active.attr) },
        core::ptr::null_mut::<attribute>(),
    ],
);

static cons_dev_group: __SlateConst<attribute_group> = __SlateConst(
    {
        let mut __t0: attribute_group = unsafe { core::mem::zeroed() };
        __t0.__slate_anon_4 = __SlateRecord_sysfs_h_118 {
            attrs: unsafe {
                core::ptr::addr_of_mut!(cons_dev_attrs.0) as *mut *mut attribute
            },
        };
        __t0
    },
);

static mut cons_dev_groups: __SlateAlign16<[*const attribute_group; 2]> = __SlateAlign16(
    [core::ptr::addr_of!(cons_dev_group.0), core::ptr::null::<attribute_group>()],
);

static mut consdev: *mut device = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
extern "C" fn console_sysfs_notify() {
    if !::slate_support::opaque_is_null(unsafe { consdev }) {
        unsafe {
            sysfs_notify(
                core::ptr::addr_of_mut!((*consdev).kobj),
                core::ptr::null::<u8>(),
                c"active".as_ptr() as *const u8,
            )
        };
    }
}

static tty_table: __SlateAlign16<[ctl_table; 2]> = __SlateAlign16(
    [
        {
            let mut __t0: ctl_table = unsafe { core::mem::zeroed() };
            __t0.procname = c"legacy_tiocsti".as_ptr() as *const u8;
            __t0.data = core::ptr::addr_of_mut!(tty_legacy_tiocsti) as *mut ();
            __t0.maxlen = core::mem::size_of::<bool>() as i32;
            __t0.mode = 0o644u16;
            __t0.proc_handler = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*const ctl_table, i32, *mut (), *mut u64, *mut i64) -> i32>>(
                    proc_dobool as *const (),
                )
            };
            __t0
        },
        {
            let mut __t1: ctl_table = unsafe { core::mem::zeroed() };
            __t1.procname = c"ldisc_autoload".as_ptr() as *const u8;
            __t1.data = core::ptr::addr_of_mut!(tty_ldisc_autoload) as *mut ();
            __t1.maxlen = core::mem::size_of::<i32>() as i32;
            __t1.mode = 0o644u16;
            __t1.proc_handler = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*const ctl_table, i32, *mut (), *mut u64, *mut i64) -> i32>>(
                    proc_dointvec_minmax as *const (),
                )
            };
            __t1.extra1 = (core::ptr::addr_of!(sysctl_vals) as *const i32)
                .wrapping_offset(0 as isize) as *mut ();
            __t1.extra2 = (core::ptr::addr_of!(sysctl_vals) as *const i32)
                .wrapping_offset(1 as isize) as *mut ();
            __t1
        },
    ],
);

/// Ok, now we can initialize the rest of the tty devices and can count
/// on memory allocations, interrupts etc..
#[unsafe(no_mangle)]
#[unsafe(link_section = ".init.text")]
extern "C" fn tty_init() -> i32 {
    register_sysctl_init!(
        c"dev/tty".as_ptr() as *mut u8,
        core::ptr::addr_of!(tty_table.0) as *const ctl_table
    );
    unsafe {
        cdev_init(core::ptr::addr_of_mut!(tty_cdev), core::ptr::addr_of!(tty_fops.0))
    };
    if (unsafe {
        cdev_add(
            core::ptr::addr_of_mut!(tty_cdev),
            MKDEV!(TTYAUX_MAJOR, 0i32) as u32,
            1u32,
        )
    }) != 0
        || (unsafe {
            register_chrdev_region(
                MKDEV!(TTYAUX_MAJOR, 0i32) as u32,
                1u32,
                c"/dev/tty".as_ptr() as *const u8,
            )
        }) < 0 {
        unsafe { panic(c"Couldn't register /dev/tty driver\n".as_ptr() as *const u8) };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        device_create(
            core::ptr::addr_of!(tty_class.0),
            core::ptr::null_mut::<device>(),
            MKDEV!(TTYAUX_MAJOR, 0i32) as u32,
            core::ptr::null_mut::<()>(),
            c"tty".as_ptr() as *const u8,
        )
    };
    unsafe {
        cdev_init(
            core::ptr::addr_of_mut!(console_cdev),
            core::ptr::addr_of!(console_fops.0),
        )
    };
    if (unsafe {
        cdev_add(
            core::ptr::addr_of_mut!(console_cdev),
            MKDEV!(TTYAUX_MAJOR, 1i32) as u32,
            1u32,
        )
    }) != 0
        || (unsafe {
            register_chrdev_region(
                MKDEV!(TTYAUX_MAJOR, 1i32) as u32,
                1u32,
                c"/dev/console".as_ptr() as *const u8,
            )
        }) < 0 {
        unsafe {
            panic(c"Couldn't register /dev/console driver\n".as_ptr() as *const u8)
        };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        consdev = device_create_with_groups(
            core::ptr::addr_of!(tty_class.0),
            core::ptr::null_mut::<device>(),
            MKDEV!(TTYAUX_MAJOR, 1i32) as u32,
            core::ptr::null_mut::<()>(),
            core::ptr::addr_of_mut!(cons_dev_groups.0) as *mut *const attribute_group,
            c"console".as_ptr() as *const u8,
        );
    }
    if IS_ERR(unsafe { consdev as *const () }) {
        unsafe {
            consdev = core::ptr::null_mut::<device>();
        }
    }
    unsafe { vty_init(core::ptr::addr_of!(console_fops.0)) };
    0
}

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_check_copy_size_1: [u8; 1] = *b"\0";

static __slate_asm_string_check_copy_size_2: [u8; 55] = *b"/home/takashi/c-corpus/linux/include/linux/ucopysize.h\0";

static __slate_asm_string_file_ref_inc_2: [u8; 44] = *b"file_ref_inc() on a released file reference\0";

static __slate_asm_string_file_ref_inc_3: [u8; 54] = *b"/home/takashi/c-corpus/linux/include/linux/file_ref.h\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_release_tty_0: [u8; 1] = *b"\0";

static __slate_asm_string_release_tty_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/drivers/tty/tty_io.c\0";

static __slate_asm_string_release_tty_2: [u8; 1] = *b"\0";

static __slate_asm_string_release_tty_3: [u8; 50] = *b"/home/takashi/c-corpus/linux/drivers/tty/tty_io.c\0";

static __slate_asm_string_tty_init_dev_5: [u8; 84] = *b"%s: %s driver does not set tty->port. This would crash the kernel. Fix the driver!\n\0";

static __slate_asm_string_tty_init_dev_6: [u8; 50] = *b"/home/takashi/c-corpus/linux/drivers/tty/tty_io.c\0";
