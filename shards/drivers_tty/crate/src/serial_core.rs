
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
//! SPDX-License-Identifier: GPL-2.0+
//!
//! Driver core for serial ports
//!
//! Based on drivers/char/serial.c, by Linus Torvalds, Theodore Ts'o.
//!
//! Copyright 1999 ARM Limited
//! Copyright (C) 2000-2001 Deep Blue Solutions Ltd.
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
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! issue num suppressed message on exit
//! strlen("ratelimit") + 1
//! label
//! Prevent speculative execution past this barrier.
//! list_entry - get the struct for this entry
//! @ptr:	the &struct list_head pointer.
//! @type:	the type of the struct this is embedded in.
//! @member:	the name of the list_head within the struct.
//! This looks more complex than it should be. But we need to
//! get the type for the ~ right in round_down (it needs to be
//! as wide as the result!), and we want to evaluate the macro
//! arguments just once each.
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
//! u64_to_user_ptr - cast a pointer passed as u64 from user space to void __user *
//! @x: The u64 value from user space, usually via IOCTL
//!
//! u64_to_user_ptr() simply casts a pointer passed as u64 from user space to void
//! __user * correctly. Using this lets us get rid of all the tiresome casts.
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
//! This function is needed by all SMP systems. It must _always_ be valid
//! from the initial startup.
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
//! Remapping spinlock architecture specific functions to the corresponding
//! queued spinlock functions.
//! A writer holds the lock
//! Define the various spin_lock methods.  Note we define these
//! regardless of whether CONFIG_SMP or CONFIG_PREEMPTION are set. The
//! various methods are defined as nops in the case they are not
//! required.
//! Used in tsk->__state:
//! Instruction opcode for WRMSRNS supported in binutils >= 2.40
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
//! number of env pointers
//! Generic info of form tag = "info"
//! Get line status register
//! Generate SD flag indexes
//! Resource type
//! Out: Interrupt Enable Register
//! FIFO and shifting register empty
//! The microseconds/nanosecond delay multiplicators are used to convert a
//! constant microseconds/nanoseconds value to a value which can be used by the
//! architectures specific implementation to transform it into loops.
//! This is a list of *what* is being read, not *how* nor *where*.
//! Must be a compile-time constant, so implement it as a macro
//! Bits set in the VMA until the stack is in its final location
//! ld/ldx fields
//! Define a list of socket types which can be the argument for
//! skc_to_*_sock() helpers. All these sockets should have
//! sock_common as the first argument in its memory layout.
//! BTF_KIND_INT is followed by a u32 and the following
//! is the 32 bits arrangement:
//! Currently, the max observed size in the kernel code is
//! JUMP_LABEL_NOP_SIZE/RELATIVEJUMP_SIZE, which are 5.
//! Raise it if needed.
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
//! modes for vm.memfd_noexec sysctl
//! These values are stored in task->ptrace_message
//! by ptrace_stop to describe the current syscall-stop.
//! SEIZE used, enable new behavior
//! Choose 31 as it makes rqspinlock_held cacheline-aligned.
//! bpf_type_flag contains a set of flags that are applicable to the values of
//! arg_type, ret_type and reg_type. For example, a pointer value may be null,
//! or a memory is read-only. We classify types into two categories: base types
//! and extended types. Extended types are base types combined with a type flag.
//!
//! Currently there are no more than 32 base types in arg_type, ret_type and
//! reg_types.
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
// Don't. Just don't. See commit 771c035372a0 ("deprecate the '__deprecated'
// attribute warnings entirely and for good") for more information.
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-deprecated-function-attribute
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-deprecated-type-attribute
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-deprecated-variable-attribute
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Enumerator-Attributes.html#index-deprecated-enumerator-attribute
// clang: https://clang.llvm.org/docs/AttributeReference.html#deprecated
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
// Argument list too long
// Try again
// Permission denied
// Text file busy
// No space left on device
// Math result not representable
// Invalid system call number
// Value too large for defined data type
// Operation not supported on transport endpoint
// Memory page has hardware error
// restart by calling sys_restart_syscall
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
// swap - swap values of @a and @b
// @a: first value
// @b: second value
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
// Same as rb_first(), but O(1)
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
// Resource extended types
// No address assigned yet
// Enable Transmitter holding register int.
// Out: Modem Control Register
// Enable loopback test mode
// Out2 complement
// Out1 complement
// RTS complement
// DTR complement
// In:  Line Status Register
// Data Carrier Detect
// Ring Indicator
// Data Set Ready
// Clear to Send
// I/O: Scratch Register
// Index Control Register
// The 16950 ICR registers
// Additional Control Register
// ICR Read enable
// The maximum constant udelay/ndelay value picked out of thin air to prevent
// too long constant udelays/ndelays.
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// double word (64-bit)
// 1 << 13
// insn[0].src_reg:  BPF_PSEUDO_FUNC
// insn[0].imm:      insn offset to the func
// insn[1].imm:      0
// insn[0].off:      0
// insn[1].off:      0
// ldimm64 rewrite:  address of the function
// verifier type:    PTR_TO_FUNC.
// The description below is an attempt at providing documentation to eBPF
// developers about the multiple available eBPF helper functions. It can be
// parsed and used to produce a manual page. The workflow is the following,
// and requires the rst2man utility:
//
//     $ ./scripts/bpf_doc.py  *             --filename include/uapi/linux/bpf.h > /tmp/bpf-helpers.rst
//     $ rst2man /tmp/bpf-helpers.rst > /tmp/bpf-helpers.7
//     $ man /tmp/bpf-helpers.7
//
// Note that in order to produce this external documentation, some RST
// formatting is used in the descriptions to get "bold" and "italics" in
// manual pages. Also note that the few trailing white spaces are
// intentional, removing them would break paragraphs for rst2man.
//
// Start of BPF helper function descriptions:
//
// void *bpf_map_lookup_elem(struct bpf_map *map, const void *key)
// 	Description
// 		Perform a lookup in *map* for an entry associated to *key*.
// 	Return
// 		Map value associated to *key*, or **NULL** if no entry was
// 		found.
//
// long bpf_map_update_elem(struct bpf_map *map, const void *key, const void *value, u64 flags)
// 	Description
// 		Add or update the value of the entry associated to *key* in
// 		*map* with *value*. *flags* is one of:
//
// 		**BPF_NOEXIST**
// 			The entry for *key* must not exist in the map.
// 		**BPF_EXIST**
// 			The entry for *key* must already exist in the map.
// 		**BPF_ANY**
// 			No condition on the existence of the entry for *key*.
//
// 		Flag value **BPF_NOEXIST** cannot be used for maps of types
// 		**BPF_MAP_TYPE_ARRAY** or **BPF_MAP_TYPE_PERCPU_ARRAY**  (all
// 		elements always exist), the helper would return an error.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_map_delete_elem(struct bpf_map *map, const void *key)
// 	Description
// 		Delete entry with *key* from *map*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_probe_read(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		For tracing programs, safely attempt to read *size* bytes from
// 		kernel space address *unsafe_ptr* and store the data in *dst*.
//
// 		Generally, use **bpf_probe_read_user**\ () or
// 		**bpf_probe_read_kernel**\ () instead.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u64 bpf_ktime_get_ns(void)
// 	Description
// 		Return the time elapsed since system boot, in nanoseconds.
// 		Does not include time the system was suspended.
// 		See: **clock_gettime**\ (**CLOCK_MONOTONIC**)
// 	Return
// 		Current *ktime*.
//
// long bpf_trace_printk(const char *fmt, u32 fmt_size, ...)
// 	Description
// 		This helper is a "printk()-like" facility for debugging. It
// 		prints a message defined by format *fmt* (of size *fmt_size*)
// 		to file *\/sys/kernel/tracing/trace* from TraceFS, if
// 		available. It can take up to three additional **u64**
// 		arguments (as an eBPF helpers, the total number of arguments is
// 		limited to five).
//
// 		Each time the helper is called, it appends a line to the trace.
// 		Lines are discarded while *\/sys/kernel/tracing/trace* is
// 		open, use *\/sys/kernel/tracing/trace_pipe* to avoid this.
// 		The format of the trace is customizable, and the exact output
// 		one will get depends on the options set in
// 		*\/sys/kernel/tracing/trace_options* (see also the
// 		*README* file under the same directory). However, it usually
// 		defaults to something like:
//
// 		::
//
// 			telnet-470   [001] .N.. 419421.045894: 0x00000001: <formatted msg>
//
// 		In the above:
//
// 			* ``telnet`` is the name of the current task.
// 			* ``470`` is the PID of the current task.
// 			* ``001`` is the CPU number on which the task is
// 			  running.
// 			* In ``.N..``, each character refers to a set of
// 			  options (whether irqs are enabled, scheduling
// 			  options, whether hard/softirqs are running, level of
// 			  preempt_disabled respectively). **N** means that
// 			  **TIF_NEED_RESCHED** and **PREEMPT_NEED_RESCHED**
// 			  are set.
// 			* ``419421.045894`` is a timestamp.
// 			* ``0x00000001`` is a fake value used by BPF for the
// 			  instruction pointer register.
// 			* ``<formatted msg>`` is the message formatted with
// 			  *fmt*.
//
// 		The conversion specifiers supported by *fmt* are similar, but
// 		more limited than for printk(). They are **%d**, **%i**,
// 		**%u**, **%x**, **%ld**, **%li**, **%lu**, **%lx**, **%lld**,
// 		**%lli**, **%llu**, **%llx**, **%p**, **%s**. No modifier (size
// 		of field, padding with zeroes, etc.) is available, and the
// 		helper will return **-EINVAL** (but print nothing) if it
// 		encounters an unknown specifier.
//
// 		Also, note that **bpf_trace_printk**\ () is slow, and should
// 		only be used for debugging purposes. For this reason, a notice
// 		block (spanning several lines) is printed to kernel logs and
// 		states that the helper should not be used "for production use"
// 		the first time this helper is used (or more precisely, when
// 		**trace_printk**\ () buffers are allocated). For passing values
// 		to user space, perf events should be preferred.
// 	Return
// 		The number of bytes written to the buffer, or a negative error
// 		in case of failure.
//
// u32 bpf_get_prandom_u32(void)
// 	Description
// 		Get a pseudo-random number.
//
// 		From a security point of view, this helper uses its own
// 		pseudo-random internal state, and cannot be used to infer the
// 		seed of other random functions in the kernel. However, it is
// 		essential to note that the generator used by the helper is not
// 		cryptographically secure.
// 	Return
// 		A random 32-bit unsigned value.
//
// u32 bpf_get_smp_processor_id(void)
// 	Description
// 		Get the SMP (symmetric multiprocessing) processor id. Note that
// 		all programs run with migration disabled, which means that the
// 		SMP processor id is stable during all the execution of the
// 		program.
// 	Return
// 		The SMP id of the processor running the program.
// 	Attributes
// 		__bpf_fastcall
//
// long bpf_skb_store_bytes(struct sk_buff *skb, u32 offset, const void *from, u32 len, u64 flags)
// 	Description
// 		Store *len* bytes from address *from* into the packet
// 		associated to *skb*, at *offset*. The *flags* are a combination
// 		of the following values:
//
// 		**BPF_F_RECOMPUTE_CSUM**
// 			Automatically update *skb*\ **->csum** after storing the
// 			bytes.
// 		**BPF_F_INVALIDATE_HASH**
// 			Set *skb*\ **->hash**, *skb*\ **->swhash** and *skb* * 			**->l4hash** to 0.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_l3_csum_replace(struct sk_buff *skb, u32 offset, u64 from, u64 to, u64 size)
// 	Description
// 		Recompute the layer 3 (e.g. IP) checksum for the packet
// 		associated to *skb*. Computation is incremental, so the helper
// 		must know the former value of the header field that was
// 		modified (*from*), the new value of this field (*to*), and the
// 		number of bytes (2 or 4) for this field, stored in *size*.
// 		Alternatively, it is possible to store the difference between
// 		the previous and the new values of the header field in *to*, by
// 		setting *from* and *size* to 0. For both methods, *offset*
// 		indicates the location of the IP checksum within the packet.
//
// 		This helper works in combination with **bpf_csum_diff**\ (),
// 		which does not update the checksum in-place, but offers more
// 		flexibility and can handle sizes larger than 2 or 4 for the
// 		checksum to update.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_l4_csum_replace(struct sk_buff *skb, u32 offset, u64 from, u64 to, u64 flags)
// 	Description
// 		Recompute the layer 4 (e.g. TCP, UDP or ICMP) checksum for the
// 		packet associated to *skb*. Computation is incremental, so the
// 		helper must know the former value of the header field that was
// 		modified (*from*), the new value of this field (*to*), and the
// 		number of bytes (2 or 4) for this field, stored on the lowest
// 		four bits of *flags*. Alternatively, it is possible to store
// 		the difference between the previous and the new values of the
// 		header field in *to*, by setting *from* and the four lowest
// 		bits of *flags* to 0. For both methods, *offset* indicates the
// 		location of the IP checksum within the packet. In addition to
// 		the size of the field, *flags* can be added (bitwise OR) actual
// 		flags. With **BPF_F_MARK_MANGLED_0**, a null checksum is left
// 		untouched (unless **BPF_F_MARK_ENFORCE** is added as well), and
// 		for updates resulting in a null checksum the value is set to
// 		**CSUM_MANGLED_0** instead. Flag **BPF_F_PSEUDO_HDR** indicates
// 		that the modified header field is part of the pseudo-header.
// 		Flag **BPF_F_IPV6** should be set for IPv6 packets.
//
// 		This helper works in combination with **bpf_csum_diff**\ (),
// 		which does not update the checksum in-place, but offers more
// 		flexibility and can handle sizes larger than 2 or 4 for the
// 		checksum to update.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_tail_call(void *ctx, struct bpf_map *prog_array_map, u32 index)
// 	Description
// 		This special helper is used to trigger a "tail call", or in
// 		other words, to jump into another eBPF program. The same stack
// 		frame is used (but values on stack and in registers for the
// 		caller are not accessible to the callee). This mechanism allows
// 		for program chaining, either for raising the maximum number of
// 		available eBPF instructions, or to execute given programs in
// 		conditional blocks. For security reasons, there is an upper
// 		limit to the number of successive tail calls that can be
// 		performed.
//
// 		Upon call of this helper, the program attempts to jump into a
// 		program referenced at index *index* in *prog_array_map*, a
// 		special map of type **BPF_MAP_TYPE_PROG_ARRAY**, and passes
// 		*ctx*, a pointer to the context.
//
// 		If the call succeeds, the kernel immediately runs the first
// 		instruction of the new program. This is not a function call,
// 		and it never returns to the previous program. If the call
// 		fails, then the helper has no effect, and the caller continues
// 		to run its subsequent instructions. A call can fail if the
// 		destination program for the jump does not exist (i.e. *index*
// 		is superior to the number of entries in *prog_array_map*), or
// 		if the maximum number of tail calls has been reached for this
// 		chain of programs. This limit is defined in the kernel by the
// 		macro **MAX_TAIL_CALL_CNT** (not accessible to user space),
// 		which is currently set to 33.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_clone_redirect(struct sk_buff *skb, u32 ifindex, u64 flags)
// 	Description
// 		Clone and redirect the packet associated to *skb* to another
// 		net device of index *ifindex*. Both ingress and egress
// 		interfaces can be used for redirection. The **BPF_F_INGRESS**
// 		value in *flags* is used to make the distinction (ingress path
// 		is selected if the flag is present, egress path otherwise).
// 		This is the only flag supported for now.
//
// 		In comparison with **bpf_redirect**\ () helper,
// 		**bpf_clone_redirect**\ () has the associated cost of
// 		duplicating the packet buffer, but this can be executed out of
// 		the eBPF program. Conversely, **bpf_redirect**\ () is more
// 		efficient, but it is handled through an action code where the
// 		redirection happens only after the eBPF program has returned.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure. Positive
// 		error indicates a potential drop or congestion in the target
// 		device. The particular positive error codes are not defined.
//
// u64 bpf_get_current_pid_tgid(void)
// 	Description
// 		Get the current pid and tgid.
// 	Return
// 		A 64-bit integer containing the current tgid and pid, and
// 		created as such:
// 		*current_task*\ **->tgid << 32 \|**
// 		*current_task*\ **->pid**.
//
// u64 bpf_get_current_uid_gid(void)
// 	Description
// 		Get the current uid and gid.
// 	Return
// 		A 64-bit integer containing the current GID and UID, and
// 		created as such: *current_gid* **<< 32 \|** *current_uid*.
//
// long bpf_get_current_comm(void *buf, u32 size_of_buf)
// 	Description
// 		Copy the **comm** attribute of the current task into *buf* of
// 		*size_of_buf*. The **comm** attribute contains the name of
// 		the executable (excluding the path) for the current task. The
// 		*size_of_buf* must be strictly positive. On success, the
// 		helper makes sure that the *buf* is NUL-terminated. On failure,
// 		it is filled with zeroes.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u32 bpf_get_cgroup_classid(struct sk_buff *skb)
// 	Description
// 		Retrieve the classid for the current task, i.e. for the net_cls
// 		cgroup to which *skb* belongs.
//
// 		This helper can be used on TC egress path, but not on ingress.
//
// 		The net_cls cgroup provides an interface to tag network packets
// 		based on a user-provided identifier for all traffic coming from
// 		the tasks belonging to the related cgroup. See also the related
// 		kernel documentation, available from the Linux sources in file
// 		*Documentation/admin-guide/cgroup-v1/net_cls.rst*.
//
// 		The Linux kernel has two versions for cgroups: there are
// 		cgroups v1 and cgroups v2. Both are available to users, who can
// 		use a mixture of them, but note that the net_cls cgroup is for
// 		cgroup v1 only. This makes it incompatible with BPF programs
// 		run on cgroups, which is a cgroup-v2-only feature (a socket can
// 		only hold data for one version of cgroups at a time).
//
// 		This helper is only available is the kernel was compiled with
// 		the **CONFIG_CGROUP_NET_CLASSID** configuration option set to
// 		"**y**" or to "**m**".
// 	Return
// 		The classid, or 0 for the default unconfigured classid.
//
// long bpf_skb_vlan_push(struct sk_buff *skb, __be16 vlan_proto, u16 vlan_tci)
// 	Description
// 		Push a *vlan_tci* (VLAN tag control information) of protocol
// 		*vlan_proto* to the packet associated to *skb*, then update
// 		the checksum. Note that if *vlan_proto* is different from
// 		**ETH_P_8021Q** and **ETH_P_8021AD**, it is considered to
// 		be **ETH_P_8021Q**.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_vlan_pop(struct sk_buff *skb)
// 	Description
// 		Pop a VLAN header from the packet associated to *skb*.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_get_tunnel_key(struct sk_buff *skb, struct bpf_tunnel_key *key, u32 size, u64 flags)
// 	Description
// 		Get tunnel metadata. This helper takes a pointer *key* to an
// 		empty **struct bpf_tunnel_key** of **size**, that will be
// 		filled with tunnel metadata for the packet associated to *skb*.
// 		The *flags* can be set to **BPF_F_TUNINFO_IPV6**, which
// 		indicates that the tunnel is based on IPv6 protocol instead of
// 		IPv4.
//
// 		The **struct bpf_tunnel_key** is an object that generalizes the
// 		principal parameters used by various tunneling protocols into a
// 		single struct. This way, it can be used to easily make a
// 		decision based on the contents of the encapsulation header,
// 		"summarized" in this struct. In particular, it holds the IP
// 		address of the remote end (IPv4 or IPv6, depending on the case)
// 		in *key*\ **->remote_ipv4** or *key*\ **->remote_ipv6**. Also,
// 		this struct exposes the *key*\ **->tunnel_id**, which is
// 		generally mapped to a VNI (Virtual Network Identifier), making
// 		it programmable together with the **bpf_skb_set_tunnel_key** * 		() helper.
//
// 		Let's imagine that the following code is part of a program
// 		attached to the TC ingress interface, on one end of a GRE
// 		tunnel, and is supposed to filter out all messages coming from
// 		remote ends with IPv4 address other than 10.0.0.1:
//
// 		::
//
// 			int ret;
// 			struct bpf_tunnel_key key = {};
//
// 			ret = bpf_skb_get_tunnel_key(skb, &key, sizeof(key), 0);
// 			if (ret < 0)
// 				return TC_ACT_SHOT;	// drop packet
//
// 			if (key.remote_ipv4 != 0x0a000001)
// 				return TC_ACT_SHOT;	// drop packet
//
// 			return TC_ACT_OK;		// accept packet
//
// 		This interface can also be used with all encapsulation devices
// 		that can operate in "collect metadata" mode: instead of having
// 		one network device per specific configuration, the "collect
// 		metadata" mode only requires a single device where the
// 		configuration can be extracted from this helper.
//
// 		This can be used together with various tunnels such as VXLan,
// 		Geneve, GRE or IP in IP (IPIP).
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_set_tunnel_key(struct sk_buff *skb, struct bpf_tunnel_key *key, u32 size, u64 flags)
// 	Description
// 		Populate tunnel metadata for packet associated to *skb.* The
// 		tunnel metadata is set to the contents of *key*, of *size*. The
// 		*flags* can be set to a combination of the following values:
//
// 		**BPF_F_TUNINFO_IPV6**
// 			Indicate that the tunnel is based on IPv6 protocol
// 			instead of IPv4.
// 		**BPF_F_ZERO_CSUM_TX**
// 			For IPv4 packets, add a flag to tunnel metadata
// 			indicating that checksum computation should be skipped
// 			and checksum set to zeroes.
// 		**BPF_F_DONT_FRAGMENT**
// 			Add a flag to tunnel metadata indicating that the
// 			packet should not be fragmented.
// 		**BPF_F_SEQ_NUMBER**
// 			Add a flag to tunnel metadata indicating that a
// 			sequence number should be added to tunnel header before
// 			sending the packet. This flag was added for GRE
// 			encapsulation, but might be used with other protocols
// 			as well in the future.
// 		**BPF_F_NO_TUNNEL_KEY**
// 			Add a flag to tunnel metadata indicating that no tunnel
// 			key should be set in the resulting tunnel header.
//
// 		Here is a typical usage on the transmit path:
//
// 		::
//
// 			struct bpf_tunnel_key key;
// 			     populate key ...
// 			bpf_skb_set_tunnel_key(skb, &key, sizeof(key), 0);
// 			bpf_clone_redirect(skb, vxlan_dev_ifindex, 0);
//
// 		See also the description of the **bpf_skb_get_tunnel_key**\ ()
// 		helper for additional information.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u64 bpf_perf_event_read(struct bpf_map *map, u64 flags)
// 	Description
// 		Read the value of a perf event counter. This helper relies on a
// 		*map* of type **BPF_MAP_TYPE_PERF_EVENT_ARRAY**. The nature of
// 		the perf event counter is selected when *map* is updated with
// 		perf event file descriptors. The *map* is an array whose size
// 		is the number of available CPUs, and each cell contains a value
// 		relative to one CPU. The value to retrieve is indicated by
// 		*flags*, that contains the index of the CPU to look up, masked
// 		with **BPF_F_INDEX_MASK**. Alternatively, *flags* can be set to
// 		**BPF_F_CURRENT_CPU** to indicate that the value for the
// 		current CPU should be retrieved.
//
// 		Note that before Linux 4.13, only hardware perf event can be
// 		retrieved.
//
// 		Also, be aware that the newer helper
// 		**bpf_perf_event_read_value**\ () is recommended over
// 		**bpf_perf_event_read**\ () in general. The latter has some ABI
// 		quirks where error and counter value are used as a return code
// 		(which is wrong to do since ranges may overlap). This issue is
// 		fixed with **bpf_perf_event_read_value**\ (), which at the same
// 		time provides more features over the **bpf_perf_event_read** * 		() interface. Please refer to the description of
// 		**bpf_perf_event_read_value**\ () for details.
// 	Return
// 		The value of the perf event counter read from the map, or a
// 		negative error code in case of failure.
//
// long bpf_redirect(u32 ifindex, u64 flags)
// 	Description
// 		Redirect the packet to another net device of index *ifindex*.
// 		This helper is somewhat similar to **bpf_clone_redirect** * 		(), except that the packet is not cloned, which provides
// 		increased performance.
//
// 		Except for XDP, both ingress and egress interfaces can be used
// 		for redirection. The **BPF_F_INGRESS** value in *flags* is used
// 		to make the distinction (ingress path is selected if the flag
// 		is present, egress path otherwise). Currently, XDP only
// 		supports redirection to the egress interface, and accepts no
// 		flag at all.
//
// 		The same effect can also be attained with the more generic
// 		**bpf_redirect_map**\ (), which uses a BPF map to store the
// 		redirect target instead of providing it directly to the helper.
// 	Return
// 		For XDP, the helper returns **XDP_REDIRECT** on success or
// 		**XDP_ABORTED** on error. For other program types, the values
// 		are **TC_ACT_REDIRECT** on success or **TC_ACT_SHOT** on
// 		error.
//
// u32 bpf_get_route_realm(struct sk_buff *skb)
// 	Description
// 		Retrieve the realm or the route, that is to say the
// 		**tclassid** field of the destination for the *skb*. The
// 		identifier retrieved is a user-provided tag, similar to the
// 		one used with the net_cls cgroup (see description for
// 		**bpf_get_cgroup_classid**\ () helper), but here this tag is
// 		held by a route (a destination entry), not by a task.
//
// 		Retrieving this identifier works with the clsact TC egress hook
// 		(see also **tc-bpf(8)**), or alternatively on conventional
// 		classful egress qdiscs, but not on TC ingress path. In case of
// 		clsact TC egress hook, this has the advantage that, internally,
// 		the destination entry has not been dropped yet in the transmit
// 		path. Therefore, the destination entry does not need to be
// 		artificially held via **netif_keep_dst**\ () for a classful
// 		qdisc until the *skb* is freed.
//
// 		This helper is available only if the kernel was compiled with
// 		**CONFIG_IP_ROUTE_CLASSID** configuration option.
// 	Return
// 		The realm of the route for the packet associated to *skb*, or 0
// 		if none was found.
//
// long bpf_perf_event_output(void *ctx, struct bpf_map *map, u64 flags, void *data, u64 size)
// 	Description
// 		Write raw *data* blob into a special BPF perf event held by
// 		*map* of type **BPF_MAP_TYPE_PERF_EVENT_ARRAY**. This perf
// 		event must have the following attributes: **PERF_SAMPLE_RAW**
// 		as **sample_type**, **PERF_TYPE_SOFTWARE** as **type**, and
// 		**PERF_COUNT_SW_BPF_OUTPUT** as **config**.
//
// 		The *flags* are used to indicate the index in *map* for which
// 		the value must be put, masked with **BPF_F_INDEX_MASK**.
// 		Alternatively, *flags* can be set to **BPF_F_CURRENT_CPU**
// 		to indicate that the index of the current CPU core should be
// 		used.
//
// 		The value to write, of *size*, is passed through eBPF stack and
// 		pointed by *data*.
//
// 		The context of the program *ctx* needs also be passed to the
// 		helper.
//
// 		On user space, a program willing to read the values needs to
// 		call **perf_event_open**\ () on the perf event (either for
// 		one or for all CPUs) and to store the file descriptor into the
// 		*map*. This must be done before the eBPF program can send data
// 		into it. An example is available in file
// 		*samples/bpf/trace_output_user.c* in the Linux kernel source
// 		tree (the eBPF program counterpart is in
// 		*samples/bpf/trace_output.bpf.c*).
//
// 		**bpf_perf_event_output**\ () achieves better performance
// 		than **bpf_trace_printk**\ () for sharing data with user
// 		space, and is much better suitable for streaming data from eBPF
// 		programs.
//
// 		Note that this helper is not restricted to tracing use cases
// 		and can be used with programs attached to TC or XDP as well,
// 		where it allows for passing data to user space listeners. Data
// 		can be:
//
// 		* Only custom structs,
// 		* Only the packet payload, or
// 		* A combination of both.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_load_bytes(const void *skb, u32 offset, void *to, u32 len)
// 	Description
// 		This helper was provided as an easy way to load data from a
// 		packet. It can be used to load *len* bytes from *offset* from
// 		the packet associated to *skb*, into the buffer pointed by
// 		*to*.
//
// 		Since Linux 4.7, usage of this helper has mostly been replaced
// 		by "direct packet access", enabling packet data to be
// 		manipulated with *skb*\ **->data** and *skb*\ **->data_end**
// 		pointing respectively to the first byte of packet data and to
// 		the byte after the last byte of packet data. However, it
// 		remains useful if one wishes to read large quantities of data
// 		at once from a packet into the eBPF stack.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_get_stackid(void *ctx, struct bpf_map *map, u64 flags)
// 	Description
// 		Walk a user or a kernel stack and return its id. To achieve
// 		this, the helper needs *ctx*, which is a pointer to the context
// 		on which the tracing program is executed, and a pointer to a
// 		*map* of type **BPF_MAP_TYPE_STACK_TRACE**.
//
// 		The last argument, *flags*, holds the number of stack frames to
// 		skip (from 0 to 255), masked with
// 		**BPF_F_SKIP_FIELD_MASK**. The next bits can be used to set
// 		a combination of the following flags:
//
// 		**BPF_F_USER_STACK**
// 			Collect a user space stack instead of a kernel stack.
// 		**BPF_F_FAST_STACK_CMP**
// 			Compare stacks by hash only.
// 		**BPF_F_REUSE_STACKID**
// 			If two different stacks hash into the same *stackid*,
// 			discard the old one.
//
// 		The stack id retrieved is a 32 bit long integer handle which
// 		can be further combined with other data (including other stack
// 		ids) and used as a key into maps. This can be useful for
// 		generating a variety of graphs (such as flame graphs or off-cpu
// 		graphs).
//
// 		For walking a stack, this helper is an improvement over
// 		**bpf_probe_read**\ (), which can be used with unrolled loops
// 		but is not efficient and consumes a lot of eBPF instructions.
// 		Instead, **bpf_get_stackid**\ () can collect up to
// 		**PERF_MAX_STACK_DEPTH** both kernel and user frames. Note that
// 		this limit can be controlled with the **sysctl** program, and
// 		that it should be manually increased in order to profile long
// 		user stacks (such as stacks for Java programs). To do so, use:
//
// 		::
//
// 			# sysctl kernel.perf_event_max_stack=<new value>
// 	Return
// 		The positive or null stack id on success, or a negative error
// 		in case of failure.
//
// s64 bpf_csum_diff(__be32 *from, u32 from_size, __be32 *to, u32 to_size, __wsum seed)
// 	Description
// 		Compute a checksum difference, from the raw buffer pointed by
// 		*from*, of length *from_size* (that must be a multiple of 4),
// 		towards the raw buffer pointed by *to*, of size *to_size*
// 		(same remark). An optional *seed* can be added to the value
// 		(this can be cascaded, the seed may come from a previous call
// 		to the helper).
//
// 		This is flexible enough to be used in several ways:
//
// 		* With *from_size* == 0, *to_size* > 0 and *seed* set to
// 		  checksum, it can be used when pushing new data.
// 		* With *from_size* > 0, *to_size* == 0 and *seed* set to
// 		  checksum, it can be used when removing data from a packet.
// 		* With *from_size* > 0, *to_size* > 0 and *seed* set to 0, it
// 		  can be used to compute a diff. Note that *from_size* and
// 		  *to_size* do not need to be equal.
//
// 		This helper can be used in combination with
// 		**bpf_l3_csum_replace**\ () and **bpf_l4_csum_replace**\ (), to
// 		which one can feed in the difference computed with
// 		**bpf_csum_diff**\ ().
// 	Return
// 		The checksum result, or a negative error code in case of
// 		failure.
//
// long bpf_skb_get_tunnel_opt(struct sk_buff *skb, void *opt, u32 size)
// 	Description
// 		Retrieve tunnel options metadata for the packet associated to
// 		*skb*, and store the raw tunnel option data to the buffer *opt*
// 		of *size*.
//
// 		This helper can be used with encapsulation devices that can
// 		operate in "collect metadata" mode (please refer to the related
// 		note in the description of **bpf_skb_get_tunnel_key**\ () for
// 		more details). A particular example where this can be used is
// 		in combination with the Geneve encapsulation protocol, where it
// 		allows for pushing (with **bpf_skb_get_tunnel_opt**\ () helper)
// 		and retrieving arbitrary TLVs (Type-Length-Value headers) from
// 		the eBPF program. This allows for full customization of these
// 		headers.
// 	Return
// 		The size of the option data retrieved.
//
// long bpf_skb_set_tunnel_opt(struct sk_buff *skb, void *opt, u32 size)
// 	Description
// 		Set tunnel options metadata for the packet associated to *skb*
// 		to the option data contained in the raw buffer *opt* of *size*.
//
// 		See also the description of the **bpf_skb_get_tunnel_opt**\ ()
// 		helper for additional information.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_change_proto(struct sk_buff *skb, __be16 proto, u64 flags)
// 	Description
// 		Change the protocol of the *skb* to *proto*. Currently
// 		supported are transition from IPv4 to IPv6, and from IPv6 to
// 		IPv4. The helper takes care of the groundwork for the
// 		transition, including resizing the socket buffer. The eBPF
// 		program is expected to fill the new headers, if any, via
// 		**skb_store_bytes**\ () and to recompute the checksums with
// 		**bpf_l3_csum_replace**\ () and **bpf_l4_csum_replace** * 		(). The main case for this helper is to perform NAT64
// 		operations out of an eBPF program.
//
// 		Internally, the GSO type is marked as dodgy so that headers are
// 		checked and segments are recalculated by the GSO/GRO engine.
// 		The size for GSO target is adapted as well.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_change_type(struct sk_buff *skb, u32 type)
// 	Description
// 		Change the packet type for the packet associated to *skb*. This
// 		comes down to setting *skb*\ **->pkt_type** to *type*, except
// 		the eBPF program does not have a write access to *skb* * 		**->pkt_type** beside this helper. Using a helper here allows
// 		for graceful handling of errors.
//
// 		The major use case is to change incoming *skb*s to
// 		**PACKET_HOST** in a programmatic way instead of having to
// 		recirculate via **redirect**\ (..., **BPF_F_INGRESS**), for
// 		example.
//
// 		Note that *type* only allows certain values. At this time, they
// 		are:
//
// 		**PACKET_HOST**
// 			Packet is for us.
// 		**PACKET_BROADCAST**
// 			Send packet to all.
// 		**PACKET_MULTICAST**
// 			Send packet to group.
// 		**PACKET_OTHERHOST**
// 			Send packet to someone else.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_under_cgroup(struct sk_buff *skb, struct bpf_map *map, u32 index)
// 	Description
// 		Check whether *skb* is a descendant of the cgroup2 held by
// 		*map* of type **BPF_MAP_TYPE_CGROUP_ARRAY**, at *index*.
// 	Return
// 		The return value depends on the result of the test, and can be:
//
// 		* 0, if the *skb* failed the cgroup2 descendant test.
// 		* 1, if the *skb* succeeded the cgroup2 descendant test.
// 		* A negative error code, if an error occurred.
//
// u32 bpf_get_hash_recalc(struct sk_buff *skb)
// 	Description
// 		Retrieve the hash of the packet, *skb*\ **->hash**. If it is
// 		not set, in particular if the hash was cleared due to mangling,
// 		recompute this hash. Later accesses to the hash can be done
// 		directly with *skb*\ **->hash**.
//
// 		Calling **bpf_set_hash_invalid**\ (), changing a packet
// 		prototype with **bpf_skb_change_proto**\ (), or calling
// 		**bpf_skb_store_bytes**\ () with the
// 		**BPF_F_INVALIDATE_HASH** are actions susceptible to clear
// 		the hash and to trigger a new computation for the next call to
// 		**bpf_get_hash_recalc**\ ().
// 	Return
// 		The 32-bit hash.
//
// u64 bpf_get_current_task(void)
// 	Description
// 		Get the current task.
// 	Return
// 		A pointer to the current task struct.
//
// long bpf_probe_write_user(void *dst, const void *src, u32 len)
// 	Description
// 		Attempt in a safe way to write *len* bytes from the buffer
// 		*src* to *dst* in memory. It only works for threads that are in
// 		user context, and *dst* must be a valid user space address.
//
// 		This helper should not be used to implement any kind of
// 		security mechanism because of TOC-TOU attacks, but rather to
// 		debug, divert, and manipulate execution of semi-cooperative
// 		processes.
//
// 		Keep in mind that this feature is meant for experiments, and it
// 		has a risk of crashing the system and running programs.
// 		Therefore, when an eBPF program using this helper is attached,
// 		a warning including PID and process name is printed to kernel
// 		logs.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_current_task_under_cgroup(struct bpf_map *map, u32 index)
// 	Description
// 		Check whether the probe is being run is the context of a given
// 		subset of the cgroup2 hierarchy. The cgroup2 to test is held by
// 		*map* of type **BPF_MAP_TYPE_CGROUP_ARRAY**, at *index*.
// 	Return
// 		The return value depends on the result of the test, and can be:
//
// 		* 1, if current task belongs to the cgroup2.
// 		* 0, if current task does not belong to the cgroup2.
// 		* A negative error code, if an error occurred.
//
// long bpf_skb_change_tail(struct sk_buff *skb, u32 len, u64 flags)
// 	Description
// 		Resize (trim or grow) the packet associated to *skb* to the
// 		new *len*. The *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		The basic idea is that the helper performs the needed work to
// 		change the size of the packet, then the eBPF program rewrites
// 		the rest via helpers like **bpf_skb_store_bytes**\ (),
// 		**bpf_l3_csum_replace**\ (), **bpf_l3_csum_replace**\ ()
// 		and others. This helper is a slow path utility intended for
// 		replies with control messages. And because it is targeted for
// 		slow path, the helper itself can afford to be slow: it
// 		implicitly linearizes, unclones and drops offloads from the
// 		*skb*.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_pull_data(struct sk_buff *skb, u32 len)
// 	Description
// 		Pull in non-linear data in case the *skb* is non-linear and not
// 		all of *len* are part of the linear section. Make *len* bytes
// 		from *skb* readable and writable. If a zero value is passed for
// 		*len*, then all bytes in the linear part of *skb* will be made
// 		readable and writable.
//
// 		This helper is only needed for reading and writing with direct
// 		packet access.
//
// 		For direct packet access, testing that offsets to access
// 		are within packet boundaries (test on *skb*\ **->data_end**) is
// 		susceptible to fail if offsets are invalid, or if the requested
// 		data is in non-linear parts of the *skb*. On failure the
// 		program can just bail out, or in the case of a non-linear
// 		buffer, use a helper to make the data available. The
// 		**bpf_skb_load_bytes**\ () helper is a first solution to access
// 		the data. Another one consists in using **bpf_skb_pull_data**
// 		to pull in once the non-linear parts, then retesting and
// 		eventually access the data.
//
// 		At the same time, this also makes sure the *skb* is uncloned,
// 		which is a necessary condition for direct write. As this needs
// 		to be an invariant for the write part only, the verifier
// 		detects writes and adds a prologue that is calling
// 		**bpf_skb_pull_data()** to effectively unclone the *skb* from
// 		the very beginning in case it is indeed cloned.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// s64 bpf_csum_update(struct sk_buff *skb, __wsum csum)
// 	Description
// 		Add the checksum *csum* into *skb*\ **->csum** in case the
// 		driver has supplied a checksum for the entire packet into that
// 		field. Return an error otherwise. This helper is intended to be
// 		used in combination with **bpf_csum_diff**\ (), in particular
// 		when the checksum needs to be updated after data has been
// 		written into the packet through direct packet access.
// 	Return
// 		The checksum on success, or a negative error code in case of
// 		failure.
//
// void bpf_set_hash_invalid(struct sk_buff *skb)
// 	Description
// 		Invalidate the current *skb*\ **->hash**. It can be used after
// 		mangling on headers through direct packet access, in order to
// 		indicate that the hash is outdated and to trigger a
// 		recalculation the next time the kernel tries to access this
// 		hash or when the **bpf_get_hash_recalc**\ () helper is called.
// 	Return
// 		void.
//
// long bpf_get_numa_node_id(void)
// 	Description
// 		Return the id of the current NUMA node. The primary use case
// 		for this helper is the selection of sockets for the local NUMA
// 		node, when the program is attached to sockets using the
// 		**SO_ATTACH_REUSEPORT_EBPF** option (see also **socket(7)**),
// 		but the helper is also available to other eBPF program types,
// 		similarly to **bpf_get_smp_processor_id**\ ().
// 	Return
// 		The id of current NUMA node.
//
// long bpf_skb_change_head(struct sk_buff *skb, u32 len, u64 flags)
// 	Description
// 		Grows headroom of packet associated to *skb* and adjusts the
// 		offset of the MAC header accordingly, adding *len* bytes of
// 		space. It automatically extends and reallocates memory as
// 		required.
//
// 		This helper can be used on a layer 3 *skb* to push a MAC header
// 		for redirection into a layer 2 device.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_xdp_adjust_head(struct xdp_buff *xdp_md, int delta)
// 	Description
// 		Adjust (move) *xdp_md*\ **->data** by *delta* bytes. Note that
// 		it is possible to use a negative value for *delta*. This helper
// 		can be used to prepare the packet for pushing or popping
// 		headers.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_probe_read_str(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		Copy a NUL terminated string from an unsafe kernel address
// 		*unsafe_ptr* to *dst*. See **bpf_probe_read_kernel_str**\ () for
// 		more details.
//
// 		Generally, use **bpf_probe_read_user_str**\ () or
// 		**bpf_probe_read_kernel_str**\ () instead.
// 	Return
// 		On success, the strictly positive length of the string,
// 		including the trailing NUL character. On error, a negative
// 		value.
//
// u64 bpf_get_socket_cookie(struct sk_buff *skb)
// 	Description
// 		If the **struct sk_buff** pointed by *skb* has a known socket,
// 		retrieve the cookie (generated by the kernel) of this socket.
// 		If no cookie has been set yet, generate a new cookie. Once
// 		generated, the socket cookie remains stable for the life of the
// 		socket. This helper can be useful for monitoring per socket
// 		networking traffic statistics as it provides a global socket
// 		identifier that can be assumed unique.
// 	Return
// 		A 8-byte long unique number on success, or 0 if the socket
// 		field is missing inside *skb*.
//
// u64 bpf_get_socket_cookie(struct bpf_sock_addr *ctx)
// 	Description
// 		Equivalent to bpf_get_socket_cookie() helper that accepts
// 		*skb*, but gets socket from **struct bpf_sock_addr** context.
// 	Return
// 		A 8-byte long unique number.
//
// u64 bpf_get_socket_cookie(struct bpf_sock_ops *ctx)
// 	Description
// 		Equivalent to **bpf_get_socket_cookie**\ () helper that accepts
// 		*skb*, but gets socket from **struct bpf_sock_ops** context.
// 	Return
// 		A 8-byte long unique number.
//
// u64 bpf_get_socket_cookie(struct sock *sk)
// 	Description
// 		Equivalent to **bpf_get_socket_cookie**\ () helper that accepts
// 		*sk*, but gets socket from a BTF **struct sock**. This helper
// 		also works for sleepable programs.
// 	Return
// 		A 8-byte long unique number or 0 if *sk* is NULL.
//
// u32 bpf_get_socket_uid(struct sk_buff *skb)
// 	Description
// 		Get the owner UID of the socked associated to *skb*.
// 	Return
// 		The owner UID of the socket associated to *skb*. If the socket
// 		is **NULL**, or if it is not a full socket (i.e. if it is a
// 		time-wait or a request socket instead), **overflowuid** value
// 		is returned (note that **overflowuid** might also be the actual
// 		UID value for the socket).
//
// long bpf_set_hash(struct sk_buff *skb, u32 hash)
// 	Description
// 		Set the full hash for *skb* (set the field *skb*\ **->hash**)
// 		to value *hash*.
// 	Return
// 		0
//
// long bpf_setsockopt(void *bpf_socket, int level, int optname, void *optval, int optlen)
// 	Description
// 		Emulate a call to **setsockopt()** on the socket associated to
// 		*bpf_socket*, which must be a full socket. The *level* at
// 		which the option resides and the name *optname* of the option
// 		must be specified, see **setsockopt(2)** for more information.
// 		The option value of length *optlen* is pointed by *optval*.
//
// 		*bpf_socket* should be one of the following:
//
// 		* **struct bpf_sock_ops** for **BPF_PROG_TYPE_SOCK_OPS**.
// 		* **struct bpf_sock_addr** for **BPF_CGROUP_INET4_CONNECT**,
// 		  **BPF_CGROUP_INET6_CONNECT** and **BPF_CGROUP_UNIX_CONNECT**.
//
// 		This helper actually implements a subset of **setsockopt()**.
// 		It supports the following *level*\ s:
//
// 		* **SOL_SOCKET**, which supports the following *optname*\ s:
// 		  **SO_RCVBUF**, **SO_SNDBUF**, **SO_MAX_PACING_RATE**,
// 		  **SO_PRIORITY**, **SO_RCVLOWAT**, **SO_MARK**,
// 		  **SO_BINDTODEVICE**, **SO_KEEPALIVE**, **SO_REUSEADDR**,
// 		  **SO_REUSEPORT**, **SO_BINDTOIFINDEX**, **SO_TXREHASH**.
// 		* **IPPROTO_TCP**, which supports the following *optname*\ s:
// 		  **TCP_CONGESTION**, **TCP_BPF_IW**,
// 		  **TCP_BPF_SNDCWND_CLAMP**, **TCP_SAVE_SYN**,
// 		  **TCP_KEEPIDLE**, **TCP_KEEPINTVL**, **TCP_KEEPCNT**,
// 		  **TCP_SYNCNT**, **TCP_USER_TIMEOUT**, **TCP_NOTSENT_LOWAT**,
// 		  **TCP_NODELAY**, **TCP_MAXSEG**, **TCP_WINDOW_CLAMP**,
// 		  **TCP_THIN_LINEAR_TIMEOUTS**, **TCP_BPF_DELACK_MAX**,
// 		  **TCP_BPF_RTO_MIN**, **TCP_BPF_SOCK_OPS_CB_FLAGS**.
// 		* **IPPROTO_IP**, which supports *optname* **IP_TOS**.
// 		* **IPPROTO_IPV6**, which supports the following *optname*\ s:
// 		  **IPV6_TCLASS**, **IPV6_AUTOFLOWLABEL**.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_adjust_room(struct sk_buff *skb, s32 len_diff, u32 mode, u64 flags)
// 	Description
// 		Grow or shrink the room for data in the packet associated to
// 		*skb* by *len_diff*, and according to the selected *mode*.
//
// 		By default, the helper will reset any offloaded checksum
// 		indicator of the skb to CHECKSUM_NONE. This can be avoided
// 		by the following flag:
//
// 		* **BPF_F_ADJ_ROOM_NO_CSUM_RESET**: Do not reset offloaded
// 		  checksum data of the skb to CHECKSUM_NONE.
//
// 		There are two supported modes at this time:
//
// 		* **BPF_ADJ_ROOM_MAC**: Adjust room at the mac layer
// 		  (room space is added or removed between the layer 2 and
// 		  layer 3 headers).
//
// 		* **BPF_ADJ_ROOM_NET**: Adjust room at the network layer
// 		  (room space is added or removed between the layer 3 and
// 		  layer 4 headers).
//
// 		The following flags are supported at this time:
//
// 		* **BPF_F_ADJ_ROOM_FIXED_GSO**: Do not adjust gso_size.
// 		  Adjusting mss in this way is not allowed for datagrams.
//
// 		* **BPF_F_ADJ_ROOM_ENCAP_L3_IPV4**,
// 		  **BPF_F_ADJ_ROOM_ENCAP_L3_IPV6**:
// 		  Any new space is reserved to hold a tunnel header.
// 		  Configure skb offsets and other fields accordingly.
//
// 		* **BPF_F_ADJ_ROOM_ENCAP_L4_GRE**,
// 		  **BPF_F_ADJ_ROOM_ENCAP_L4_UDP**:
// 		  Use with ENCAP_L3 flags to further specify the tunnel type.
//
// 		* **BPF_F_ADJ_ROOM_ENCAP_L2**\ (*len*):
// 		  Use with ENCAP_L3/L4 flags to further specify the tunnel
// 		  type; *len* is the length of the inner MAC header.
//
// 		* **BPF_F_ADJ_ROOM_ENCAP_L2_ETH**:
// 		  Use with BPF_F_ADJ_ROOM_ENCAP_L2 flag to further specify the
// 		  L2 type as Ethernet.
//
// 		* **BPF_F_ADJ_ROOM_DECAP_L3_IPV4**,
// 		  **BPF_F_ADJ_ROOM_DECAP_L3_IPV6**:
// 		  Indicate the new IP header version after decapsulating the
// 		  outer IP header. Used when the inner and outer IP versions
// 		  are different. These flags only trigger a protocol change
// 		  without clearing any tunnel-specific GSO flags.
//
// 		* **BPF_F_ADJ_ROOM_DECAP_L4_GRE**:
// 		  Clear GRE tunnel GSO flags (SKB_GSO_GRE and SKB_GSO_GRE_CSUM)
// 		  when decapsulating a GRE tunnel.
//
// 		* **BPF_F_ADJ_ROOM_DECAP_L4_UDP**:
// 		  Clear UDP tunnel GSO flags (SKB_GSO_UDP_TUNNEL and
// 		  SKB_GSO_UDP_TUNNEL_CSUM) when decapsulating a UDP tunnel.
//
// 		* **BPF_F_ADJ_ROOM_DECAP_IPXIP4**:
// 		  Clear IPIP/SIT tunnel GSO flag (SKB_GSO_IPXIP4) when decapsulating
// 		  a tunnel with an outer IPv4 header (IPv4-in-IPv4 or IPv6-in-IPv4).
//
// 		* **BPF_F_ADJ_ROOM_DECAP_IPXIP6**:
// 		  Clear IPv6 encapsulation tunnel GSO flag (SKB_GSO_IPXIP6) when
// 		  decapsulating a tunnel with an outer IPv6 header (IPv6-in-IPv6
// 		  or IPv4-in-IPv6).
//
// 		When using the decapsulation flags above, the skb->encapsulation
// 		flag is automatically cleared if all tunnel-specific GSO flags
// 		(SKB_GSO_UDP_TUNNEL, SKB_GSO_UDP_TUNNEL_CSUM, SKB_GSO_GRE,
// 		SKB_GSO_GRE_CSUM, SKB_GSO_IPXIP4, SKB_GSO_IPXIP6) have been
// 		removed from the packet. This handles cases where all tunnel
// 		layers have been decapsulated.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_redirect_map(struct bpf_map *map, u64 key, u64 flags)
// 	Description
// 		Redirect the packet to the endpoint referenced by *map* at
// 		index *key*. Depending on its type, this *map* can contain
// 		references to net devices (for forwarding packets through other
// 		ports), or to CPUs (for redirecting XDP frames to another CPU;
// 		but this is only implemented for native XDP (with driver
// 		support) as of this writing).
//
// 		The lower two bits of *flags* are used as the return code if
// 		the map lookup fails. This is so that the return value can be
// 		one of the XDP program return codes up to **XDP_TX**, as chosen
// 		by the caller. The higher bits of *flags* can be set to
// 		BPF_F_BROADCAST or BPF_F_EXCLUDE_INGRESS as defined below.
//
// 		With BPF_F_BROADCAST the packet will be broadcasted to all the
// 		interfaces in the map, with BPF_F_EXCLUDE_INGRESS the ingress
// 		interface will be excluded when do broadcasting.
//
// 		See also **bpf_redirect**\ (), which only supports redirecting
// 		to an ifindex, but doesn't require a map to do so.
// 	Return
// 		**XDP_REDIRECT** on success, or the value of the two lower bits
// 		of the *flags* argument on error.
//
// long bpf_sk_redirect_map(struct sk_buff *skb, struct bpf_map *map, u32 key, u64 flags)
// 	Description
// 		Redirect the packet to the socket referenced by *map* (of type
// 		**BPF_MAP_TYPE_SOCKMAP**) at index *key*. Both ingress and
// 		egress interfaces can be used for redirection. The
// 		**BPF_F_INGRESS** value in *flags* is used to make the
// 		distinction (ingress path is selected if the flag is present,
// 		egress path otherwise). This is the only flag supported for now.
// 	Return
// 		**SK_PASS** on success, or **SK_DROP** on error.
//
// long bpf_sock_map_update(struct bpf_sock_ops *skops, struct bpf_map *map, void *key, u64 flags)
// 	Description
// 		Add an entry to, or update a *map* referencing sockets. The
// 		*skops* is used as a new value for the entry associated to
// 		*key*. *flags* is one of:
//
// 		**BPF_NOEXIST**
// 			The entry for *key* must not exist in the map.
// 		**BPF_EXIST**
// 			The entry for *key* must already exist in the map.
// 		**BPF_ANY**
// 			No condition on the existence of the entry for *key*.
//
// 		If the *map* has eBPF programs (parser and verdict), those will
// 		be inherited by the socket being added. If the socket is
// 		already attached to eBPF programs, this results in an error.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_xdp_adjust_meta(struct xdp_buff *xdp_md, int delta)
// 	Description
// 		Adjust the address pointed by *xdp_md*\ **->data_meta** by
// 		*delta* (which can be positive or negative). Note that this
// 		operation modifies the address stored in *xdp_md*\ **->data**,
// 		so the latter must be loaded only after the helper has been
// 		called.
//
// 		The use of *xdp_md*\ **->data_meta** is optional and programs
// 		are not required to use it. The rationale is that when the
// 		packet is processed with XDP (e.g. as DoS filter), it is
// 		possible to push further meta data along with it before passing
// 		to the stack, and to give the guarantee that an ingress eBPF
// 		program attached as a TC classifier on the same device can pick
// 		this up for further post-processing. Since TC works with socket
// 		buffers, it remains possible to set from XDP the **mark** or
// 		**priority** pointers, or other pointers for the socket buffer.
// 		Having this scratch space generic and programmable allows for
// 		more flexibility as the user is free to store whatever meta
// 		data they need.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_perf_event_read_value(struct bpf_map *map, u64 flags, struct bpf_perf_event_value *buf, u32 buf_size)
// 	Description
// 		Read the value of a perf event counter, and store it into *buf*
// 		of size *buf_size*. This helper relies on a *map* of type
// 		**BPF_MAP_TYPE_PERF_EVENT_ARRAY**. The nature of the perf event
// 		counter is selected when *map* is updated with perf event file
// 		descriptors. The *map* is an array whose size is the number of
// 		available CPUs, and each cell contains a value relative to one
// 		CPU. The value to retrieve is indicated by *flags*, that
// 		contains the index of the CPU to look up, masked with
// 		**BPF_F_INDEX_MASK**. Alternatively, *flags* can be set to
// 		**BPF_F_CURRENT_CPU** to indicate that the value for the
// 		current CPU should be retrieved.
//
// 		This helper behaves in a way close to
// 		**bpf_perf_event_read**\ () helper, save that instead of
// 		just returning the value observed, it fills the *buf*
// 		structure. This allows for additional data to be retrieved: in
// 		particular, the enabled and running times (in *buf* * 		**->enabled** and *buf*\ **->running**, respectively) are
// 		copied. In general, **bpf_perf_event_read_value**\ () is
// 		recommended over **bpf_perf_event_read**\ (), which has some
// 		ABI issues and provides fewer functionalities.
//
// 		These values are interesting, because hardware PMU (Performance
// 		Monitoring Unit) counters are limited resources. When there are
// 		more PMU based perf events opened than available counters,
// 		kernel will multiplex these events so each event gets certain
// 		percentage (but not all) of the PMU time. In case that
// 		multiplexing happens, the number of samples or counter value
// 		will not reflect the case compared to when no multiplexing
// 		occurs. This makes comparison between different runs difficult.
// 		Typically, the counter value should be normalized before
// 		comparing to other experiments. The usual normalization is done
// 		as follows.
//
// 		::
//
// 			normalized_counter = counter * t_enabled / t_running
//
// 		Where t_enabled is the time enabled for event and t_running is
// 		the time running for event since last normalization. The
// 		enabled and running times are accumulated since the perf event
// 		open. To achieve scaling factor between two invocations of an
// 		eBPF program, users can use CPU id as the key (which is
// 		typical for perf array usage model) to remember the previous
// 		value and do the calculation inside the eBPF program.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_perf_prog_read_value(struct bpf_perf_event_data *ctx, struct bpf_perf_event_value *buf, u32 buf_size)
// 	Description
// 		For an eBPF program attached to a perf event, retrieve the
// 		value of the event counter associated to *ctx* and store it in
// 		the structure pointed by *buf* and of size *buf_size*. Enabled
// 		and running times are also stored in the structure (see
// 		description of helper **bpf_perf_event_read_value**\ () for
// 		more details).
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_getsockopt(void *bpf_socket, int level, int optname, void *optval, int optlen)
// 	Description
// 		Emulate a call to **getsockopt()** on the socket associated to
// 		*bpf_socket*, which must be a full socket. The *level* at
// 		which the option resides and the name *optname* of the option
// 		must be specified, see **getsockopt(2)** for more information.
// 		The retrieved value is stored in the structure pointed by
// 		*opval* and of length *optlen*.
//
// 		*bpf_socket* should be one of the following:
//
// 		* **struct bpf_sock_ops** for **BPF_PROG_TYPE_SOCK_OPS**.
// 		* **struct bpf_sock_addr** for **BPF_CGROUP_INET4_CONNECT**,
// 		  **BPF_CGROUP_INET6_CONNECT** and **BPF_CGROUP_UNIX_CONNECT**.
//
// 		This helper actually implements a subset of **getsockopt()**.
// 		It supports the same set of *optname*\ s that is supported by
// 		the **bpf_setsockopt**\ () helper.  The exceptions are
// 		**TCP_BPF_*** is **bpf_setsockopt**\ () only and
// 		**TCP_SAVED_SYN** is **bpf_getsockopt**\ () only.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_override_return(struct pt_regs *regs, u64 rc)
// 	Description
// 		Used for error injection, this helper uses kprobes to override
// 		the return value of the probed function, and to set it to *rc*.
// 		The first argument is the context *regs* on which the kprobe
// 		works.
//
// 		This helper works by setting the PC (program counter)
// 		to an override function which is run in place of the original
// 		probed function. This means the probed function is not run at
// 		all. The replacement function just returns with the required
// 		value.
//
// 		This helper has security implications, and thus is subject to
// 		restrictions. It is only available if the kernel was compiled
// 		with the **CONFIG_BPF_KPROBE_OVERRIDE** configuration
// 		option, and in this case it only works on functions tagged with
// 		**ALLOW_ERROR_INJECTION** in the kernel code.
// 	Return
// 		0
//
// long bpf_sock_ops_cb_flags_set(struct bpf_sock_ops *bpf_sock, int argval)
// 	Description
// 		Attempt to set the value of the **bpf_sock_ops_cb_flags** field
// 		for the full TCP socket associated to *bpf_sock_ops* to
// 		*argval*.
//
// 		The primary use of this field is to determine if there should
// 		be calls to eBPF programs of type
// 		**BPF_PROG_TYPE_SOCK_OPS** at various points in the TCP
// 		code. A program of the same type can change its value, per
// 		connection and as necessary, when the connection is
// 		established. This field is directly accessible for reading, but
// 		this helper must be used for updates in order to return an
// 		error if an eBPF program tries to set a callback that is not
// 		supported in the current kernel.
//
// 		*argval* is a flag array which can combine these flags:
//
// 		* **BPF_SOCK_OPS_RTO_CB_FLAG** (retransmission time out)
// 		* **BPF_SOCK_OPS_RETRANS_CB_FLAG** (retransmission)
// 		* **BPF_SOCK_OPS_STATE_CB_FLAG** (TCP state change)
// 		* **BPF_SOCK_OPS_RTT_CB_FLAG** (every RTT)
//
// 		Therefore, this function can be used to clear a callback flag by
// 		setting the appropriate bit to zero. e.g. to disable the RTO
// 		callback:
//
// 		**bpf_sock_ops_cb_flags_set(bpf_sock,**
// 			**bpf_sock->bpf_sock_ops_cb_flags & ~BPF_SOCK_OPS_RTO_CB_FLAG)**
//
// 		Here are some examples of where one could call such eBPF
// 		program:
//
// 		* When RTO fires.
// 		* When a packet is retransmitted.
// 		* When the connection terminates.
// 		* When a packet is sent.
// 		* When a packet is received.
// 	Return
// 		Code **-EINVAL** if the socket is not a full TCP socket;
// 		otherwise, a positive number containing the bits that could not
// 		be set is returned (which comes down to 0 if all bits were set
// 		as required).
//
// long bpf_msg_redirect_map(struct sk_msg_buff *msg, struct bpf_map *map, u32 key, u64 flags)
// 	Description
// 		This helper is used in programs implementing policies at the
// 		socket level. If the message *msg* is allowed to pass (i.e. if
// 		the verdict eBPF program returns **SK_PASS**), redirect it to
// 		the socket referenced by *map* (of type
// 		**BPF_MAP_TYPE_SOCKMAP**) at index *key*. Both ingress and
// 		egress interfaces can be used for redirection. The
// 		**BPF_F_INGRESS** value in *flags* is used to make the
// 		distinction (ingress path is selected if the flag is present,
// 		egress path otherwise). This is the only flag supported for now.
// 	Return
// 		**SK_PASS** on success, or **SK_DROP** on error.
//
// long bpf_msg_apply_bytes(struct sk_msg_buff *msg, u32 bytes)
// 	Description
// 		For socket policies, apply the verdict of the eBPF program to
// 		the next *bytes* (number of bytes) of message *msg*.
//
// 		For example, this helper can be used in the following cases:
//
// 		* A single **sendmsg**\ () or **sendfile**\ () system call
// 		  contains multiple logical messages that the eBPF program is
// 		  supposed to read and for which it should apply a verdict.
// 		* An eBPF program only cares to read the first *bytes* of a
// 		  *msg*. If the message has a large payload, then setting up
// 		  and calling the eBPF program repeatedly for all bytes, even
// 		  though the verdict is already known, would create unnecessary
// 		  overhead.
//
// 		When called from within an eBPF program, the helper sets a
// 		counter internal to the BPF infrastructure, that is used to
// 		apply the last verdict to the next *bytes*. If *bytes* is
// 		smaller than the current data being processed from a
// 		**sendmsg**\ () or **sendfile**\ () system call, the first
// 		*bytes* will be sent and the eBPF program will be re-run with
// 		the pointer for start of data pointing to byte number *bytes*
// 		**+ 1**. If *bytes* is larger than the current data being
// 		processed, then the eBPF verdict will be applied to multiple
// 		**sendmsg**\ () or **sendfile**\ () calls until *bytes* are
// 		consumed.
//
// 		Note that if a socket closes with the internal counter holding
// 		a non-zero value, this is not a problem because data is not
// 		being buffered for *bytes* and is sent as it is received.
// 	Return
// 		0
//
// long bpf_msg_cork_bytes(struct sk_msg_buff *msg, u32 bytes)
// 	Description
// 		For socket policies, prevent the execution of the verdict eBPF
// 		program for message *msg* until *bytes* (byte number) have been
// 		accumulated.
//
// 		This can be used when one needs a specific number of bytes
// 		before a verdict can be assigned, even if the data spans
// 		multiple **sendmsg**\ () or **sendfile**\ () calls. The extreme
// 		case would be a user calling **sendmsg**\ () repeatedly with
// 		1-byte long message segments. Obviously, this is bad for
// 		performance, but it is still valid. If the eBPF program needs
// 		*bytes* bytes to validate a header, this helper can be used to
// 		prevent the eBPF program to be called again until *bytes* have
// 		been accumulated.
// 	Return
// 		0
//
// long bpf_msg_pull_data(struct sk_msg_buff *msg, u32 start, u32 end, u64 flags)
// 	Description
// 		For socket policies, pull in non-linear data from user space
// 		for *msg* and set pointers *msg*\ **->data** and *msg* * 		**->data_end** to *start* and *end* bytes offsets into *msg*,
// 		respectively.
//
// 		If a program of type **BPF_PROG_TYPE_SK_MSG** is run on a
// 		*msg* it can only parse data that the (**data**, **data_end**)
// 		pointers have already consumed. For **sendmsg**\ () hooks this
// 		is likely the first scatterlist element. But for calls relying
// 		on the **sendpage** handler (e.g. **sendfile**\ ()) this will
// 		be the range (**0**, **0**) because the data is shared with
// 		user space and by default the objective is to avoid allowing
// 		user space to modify data while (or after) eBPF verdict is
// 		being decided. This helper can be used to pull in data and to
// 		set the start and end pointer to given values. Data will be
// 		copied if necessary (i.e. if data was not linear and if start
// 		and end pointers do not point to the same chunk).
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_bind(struct bpf_sock_addr *ctx, struct sockaddr *addr, int addr_len)
// 	Description
// 		Bind the socket associated to *ctx* to the address pointed by
// 		*addr*, of length *addr_len*. This allows for making outgoing
// 		connection from the desired IP address, which can be useful for
// 		example when all processes inside a cgroup should use one
// 		single IP address on a host that has multiple IP configured.
//
// 		This helper works for IPv4 and IPv6, TCP and UDP sockets. The
// 		domain (*addr*\ **->sa_family**) must be **AF_INET** (or
// 		**AF_INET6**). It's advised to pass zero port (**sin_port**
// 		or **sin6_port**) which triggers IP_BIND_ADDRESS_NO_PORT-like
// 		behavior and lets the kernel efficiently pick up an unused
// 		port as long as 4-tuple is unique. Passing non-zero port might
// 		lead to degraded performance.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_xdp_adjust_tail(struct xdp_buff *xdp_md, int delta)
// 	Description
// 		Adjust (move) *xdp_md*\ **->data_end** by *delta* bytes. It is
// 		possible to both shrink and grow the packet tail.
// 		Shrink done via *delta* being a negative integer.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_get_xfrm_state(struct sk_buff *skb, u32 index, struct bpf_xfrm_state *xfrm_state, u32 size, u64 flags)
// 	Description
// 		Retrieve the XFRM state (IP transform framework, see also
// 		**ip-xfrm(8)**) at *index* in XFRM "security path" for *skb*.
//
// 		The retrieved value is stored in the **struct bpf_xfrm_state**
// 		pointed by *xfrm_state* and of length *size*.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		This helper is available only if the kernel was compiled with
// 		**CONFIG_XFRM** configuration option.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_get_stack(void *ctx, void *buf, u32 size, u64 flags)
// 	Description
// 		Return a user or a kernel stack in bpf program provided buffer.
// 		To achieve this, the helper needs *ctx*, which is a pointer
// 		to the context on which the tracing program is executed.
// 		To store the stacktrace, the bpf program provides *buf* with
// 		a nonnegative *size*.
//
// 		The last argument, *flags*, holds the number of stack frames to
// 		skip (from 0 to 255), masked with
// 		**BPF_F_SKIP_FIELD_MASK**. The next bits can be used to set
// 		the following flags:
//
// 		**BPF_F_USER_STACK**
// 			Collect a user space stack instead of a kernel stack.
// 		**BPF_F_USER_BUILD_ID**
// 			Collect (build_id, file_offset) instead of ips for user
// 			stack, only valid if **BPF_F_USER_STACK** is also
// 			specified.
//
// 			*file_offset* is an offset relative to the beginning
// 			of the executable or shared object file backing the vma
// 			which the *ip* falls in. It is *not* an offset relative
// 			to that object's base address. Accordingly, it must be
// 			adjusted by adding (sh_addr - sh_offset), where
// 			sh_{addr,offset} correspond to the executable section
// 			containing *file_offset* in the object, for comparisons
// 			to symbols' st_value to be valid.
//
// 		**bpf_get_stack**\ () can collect up to
// 		**PERF_MAX_STACK_DEPTH** both kernel and user frames, subject
// 		to sufficient large buffer size. Note that
// 		this limit can be controlled with the **sysctl** program, and
// 		that it should be manually increased in order to profile long
// 		user stacks (such as stacks for Java programs). To do so, use:
//
// 		::
//
// 			# sysctl kernel.perf_event_max_stack=<new value>
// 	Return
// 		The non-negative copied *buf* length equal to or less than
// 		*size* on success, or a negative error in case of failure.
//
// long bpf_skb_load_bytes_relative(const void *skb, u32 offset, void *to, u32 len, u32 start_header)
// 	Description
// 		This helper is similar to **bpf_skb_load_bytes**\ () in that
// 		it provides an easy way to load *len* bytes from *offset*
// 		from the packet associated to *skb*, into the buffer pointed
// 		by *to*. The difference to **bpf_skb_load_bytes**\ () is that
// 		a fifth argument *start_header* exists in order to select a
// 		base offset to start from. *start_header* can be one of:
//
// 		**BPF_HDR_START_MAC**
// 			Base offset to load data from is *skb*'s mac header.
// 		**BPF_HDR_START_NET**
// 			Base offset to load data from is *skb*'s network header.
//
// 		In general, "direct packet access" is the preferred method to
// 		access packet data, however, this helper is in particular useful
// 		in socket filters where *skb*\ **->data** does not always point
// 		to the start of the mac header and where "direct packet access"
// 		is not available.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_fib_lookup(void *ctx, struct bpf_fib_lookup *params, int plen, u32 flags)
// 	Description
// 		Do FIB lookup in kernel tables using parameters in *params*.
// 		If lookup is successful and result shows packet is to be
// 		forwarded, the neighbor tables are searched for the nexthop.
// 		If successful (ie., FIB lookup shows forwarding and nexthop
// 		is resolved), the nexthop address is returned in ipv4_dst
// 		or ipv6_dst based on family, smac is set to mac address of
// 		egress device, dmac is set to nexthop mac address, rt_metric
// 		is set to metric from route (IPv4/IPv6 only), and ifindex
// 		is set to the device index of the nexthop from the FIB lookup.
//
// 		*plen* argument is the size of the passed in struct.
// 		*flags* argument can be a combination of one or more of the
// 		following values:
//
// 		**BPF_FIB_LOOKUP_DIRECT**
// 			Do a direct table lookup vs full lookup using FIB
// 			rules.
// 		**BPF_FIB_LOOKUP_TBID**
// 			Used with BPF_FIB_LOOKUP_DIRECT.
// 			Use the routing table ID present in *params*->tbid
// 			for the fib lookup.
// 		**BPF_FIB_LOOKUP_OUTPUT**
// 			Perform lookup from an egress perspective (default is
// 			ingress).
// 		**BPF_FIB_LOOKUP_SKIP_NEIGH**
// 			Skip the neighbour table lookup. *params*->dmac
// 			and *params*->smac will not be set as output. A common
// 			use case is to call **bpf_redirect_neigh**\ () after
// 			doing **bpf_fib_lookup**\ ().
// 		**BPF_FIB_LOOKUP_SRC**
// 			Derive and set source IP addr in *params*->ipv{4,6}_src
// 			for the nexthop. If the src addr cannot be derived,
// 			**BPF_FIB_LKUP_RET_NO_SRC_ADDR** is returned. In this
// 			case, *params*->dmac and *params*->smac are not set either.
// 		**BPF_FIB_LOOKUP_MARK**
// 			Use the mark present in *params*->mark for the fib lookup.
// 			This option should not be used with BPF_FIB_LOOKUP_DIRECT,
// 			as it only has meaning for full lookups.
// 		**BPF_FIB_LOOKUP_VLAN**
// 			If the fib lookup resolves to a VLAN device whose
// 			parent is a real (non-VLAN) device, set
// 			*params*->h_vlan_proto and *params*->h_vlan_TCI from
// 			the VLAN device and replace *params*->ifindex with the
// 			parent's ifindex. *params*->h_vlan_TCI carries the VID
// 			only, with PCP and DEI bits zero; a consumer wanting to
// 			set egress priority writes PCP itself. *params*->smac is
// 			the VLAN device's own address, which can differ from the
// 			parent's. Only the immediate parent is resolved; if it
// 			is itself a VLAN device (QinQ) or in another namespace,
// 			the egress cannot be reduced to a physical device plus
// 			one tag and the lookup returns
// 			**BPF_FIB_LKUP_RET_VLAN_FAILURE** with *params*->ifindex
// 			left at the input. To obtain the VLAN device's own
// 			ifindex, repeat the lookup without
// 			**BPF_FIB_LOOKUP_VLAN**, re-initializing *params*
// 			first: output fields overwrite the inputs they share
// 			storage with. The swap and the vlan fields
// 			are written only on success; other output fields keep
// 			the helper's existing behaviour, so a frag-needed result
// 			still reports the route mtu in *params*->mtu_result.
// 			This flag is only valid for XDP programs; tc programs
// 			receive -EINVAL since they can redirect to the VLAN
// 			device directly.
// 		**BPF_FIB_LOOKUP_VLAN_INPUT**
// 			Treat *params*->h_vlan_proto and *params*->h_vlan_TCI
// 			as an input VLAN tag and run the lookup as if ingress
// 			had happened on the VLAN subinterface carrying that tag
// 			on *params*->ifindex. The VID is the low 12 bits of
// 			*params*->h_vlan_TCI; *params*->h_vlan_proto must be
// 			ETH_P_8021Q or ETH_P_8021AD in network byte order, else
// 			**-EINVAL**. If *params*->ifindex is itself a VLAN
// 			device, its inner (QinQ) subinterface is matched; for a
// 			bond or team, pass the master's ifindex. An unmatched
// 			tag, a down device, or one in another namespace returns
// 			**BPF_FIB_LKUP_RET_NOT_FWDED**, mirroring real ingress.
// 			A VID of 0 is looked up literally, so do not set this
// 			flag for priority-tagged frames. Cannot be combined with
// 			**BPF_FIB_LOOKUP_TBID** or **BPF_FIB_LOOKUP_OUTPUT**
// 			(returns **-EINVAL**).
//
// 		*ctx* is either **struct xdp_md** for XDP programs or
// 		**struct sk_buff** tc cls_act programs.
// 	Return
// 		* < 0 if any input argument is invalid
// 		*   0 on success (packet is forwarded, nexthop neighbor exists)
// 		* > 0 one of **BPF_FIB_LKUP_RET_** codes explaining why the
// 		  packet is not forwarded or needs assist from full stack
//
// 		If lookup fails with BPF_FIB_LKUP_RET_FRAG_NEEDED, then the MTU
// 		was exceeded and output params->mtu_result contains the MTU.
//
// long bpf_sock_hash_update(struct bpf_sock_ops *skops, struct bpf_map *map, void *key, u64 flags)
// 	Description
// 		Add an entry to, or update a sockhash *map* referencing sockets.
// 		The *skops* is used as a new value for the entry associated to
// 		*key*. *flags* is one of:
//
// 		**BPF_NOEXIST**
// 			The entry for *key* must not exist in the map.
// 		**BPF_EXIST**
// 			The entry for *key* must already exist in the map.
// 		**BPF_ANY**
// 			No condition on the existence of the entry for *key*.
//
// 		If the *map* has eBPF programs (parser and verdict), those will
// 		be inherited by the socket being added. If the socket is
// 		already attached to eBPF programs, this results in an error.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_msg_redirect_hash(struct sk_msg_buff *msg, struct bpf_map *map, void *key, u64 flags)
// 	Description
// 		This helper is used in programs implementing policies at the
// 		socket level. If the message *msg* is allowed to pass (i.e. if
// 		the verdict eBPF program returns **SK_PASS**), redirect it to
// 		the socket referenced by *map* (of type
// 		**BPF_MAP_TYPE_SOCKHASH**) using hash *key*. Both ingress and
// 		egress interfaces can be used for redirection. The
// 		**BPF_F_INGRESS** value in *flags* is used to make the
// 		distinction (ingress path is selected if the flag is present,
// 		egress path otherwise). This is the only flag supported for now.
// 	Return
// 		**SK_PASS** on success, or **SK_DROP** on error.
//
// long bpf_sk_redirect_hash(struct sk_buff *skb, struct bpf_map *map, void *key, u64 flags)
// 	Description
// 		This helper is used in programs implementing policies at the
// 		skb socket level. If the sk_buff *skb* is allowed to pass (i.e.
// 		if the verdict eBPF program returns **SK_PASS**), redirect it
// 		to the socket referenced by *map* (of type
// 		**BPF_MAP_TYPE_SOCKHASH**) using hash *key*. Both ingress and
// 		egress interfaces can be used for redirection. The
// 		**BPF_F_INGRESS** value in *flags* is used to make the
// 		distinction (ingress path is selected if the flag is present,
// 		egress otherwise). This is the only flag supported for now.
// 	Return
// 		**SK_PASS** on success, or **SK_DROP** on error.
//
// long bpf_lwt_push_encap(struct sk_buff *skb, u32 type, void *hdr, u32 len)
// 	Description
// 		Encapsulate the packet associated to *skb* within a Layer 3
// 		protocol header. This header is provided in the buffer at
// 		address *hdr*, with *len* its size in bytes. *type* indicates
// 		the protocol of the header and can be one of:
//
// 		**BPF_LWT_ENCAP_SEG6**
// 			IPv6 encapsulation with Segment Routing Header
// 			(**struct ipv6_sr_hdr**). *hdr* only contains the SRH,
// 			the IPv6 header is computed by the kernel.
// 		**BPF_LWT_ENCAP_SEG6_INLINE**
// 			Only works if *skb* contains an IPv6 packet. Insert a
// 			Segment Routing Header (**struct ipv6_sr_hdr**) inside
// 			the IPv6 header.
// 		**BPF_LWT_ENCAP_IP**
// 			IP encapsulation (GRE/GUE/IPIP/etc). The outer header
// 			must be IPv4 or IPv6, followed by zero or more
// 			additional headers, up to **LWT_BPF_MAX_HEADROOM**
// 			total bytes in all prepended headers. Please note that
// 			if **skb_is_gso**\ (*skb*) is true, no more than two
// 			headers can be prepended, and the inner header, if
// 			present, should be either GRE or UDP/GUE.
//
// 		**BPF_LWT_ENCAP_SEG6**\ \* types can be called by BPF programs
// 		of type **BPF_PROG_TYPE_LWT_IN**; **BPF_LWT_ENCAP_IP** type can
// 		be called by bpf programs of types **BPF_PROG_TYPE_LWT_IN** and
// 		**BPF_PROG_TYPE_LWT_XMIT**.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_lwt_seg6_store_bytes(struct sk_buff *skb, u32 offset, const void *from, u32 len)
// 	Description
// 		Store *len* bytes from address *from* into the packet
// 		associated to *skb*, at *offset*. Only the flags, tag and TLVs
// 		inside the outermost IPv6 Segment Routing Header can be
// 		modified through this helper.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_lwt_seg6_adjust_srh(struct sk_buff *skb, u32 offset, s32 delta)
// 	Description
// 		Adjust the size allocated to TLVs in the outermost IPv6
// 		Segment Routing Header contained in the packet associated to
// 		*skb*, at position *offset* by *delta* bytes. Only offsets
// 		after the segments are accepted. *delta* can be as well
// 		positive (growing) as negative (shrinking).
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_lwt_seg6_action(struct sk_buff *skb, u32 action, void *param, u32 param_len)
// 	Description
// 		Apply an IPv6 Segment Routing action of type *action* to the
// 		packet associated to *skb*. Each action takes a parameter
// 		contained at address *param*, and of length *param_len* bytes.
// 		*action* can be one of:
//
// 		**SEG6_LOCAL_ACTION_END_X**
// 			End.X action: Endpoint with Layer-3 cross-connect.
// 			Type of *param*: **struct in6_addr**.
// 		**SEG6_LOCAL_ACTION_END_T**
// 			End.T action: Endpoint with specific IPv6 table lookup.
// 			Type of *param*: **int**.
// 		**SEG6_LOCAL_ACTION_END_B6**
// 			End.B6 action: Endpoint bound to an SRv6 policy.
// 			Type of *param*: **struct ipv6_sr_hdr**.
// 		**SEG6_LOCAL_ACTION_END_B6_ENCAP**
// 			End.B6.Encap action: Endpoint bound to an SRv6
// 			encapsulation policy.
// 			Type of *param*: **struct ipv6_sr_hdr**.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_rc_repeat(void *ctx)
// 	Description
// 		This helper is used in programs implementing IR decoding, to
// 		report a successfully decoded repeat key message. This delays
// 		the generation of a key up event for previously generated
// 		key down event.
//
// 		Some IR protocols like NEC have a special IR message for
// 		repeating last button, for when a button is held down.
//
// 		The *ctx* should point to the lirc sample as passed into
// 		the program.
//
// 		This helper is only available is the kernel was compiled with
// 		the **CONFIG_BPF_LIRC_MODE2** configuration option set to
// 		"**y**".
// 	Return
// 		0
//
// long bpf_rc_keydown(void *ctx, u32 protocol, u64 scancode, u32 toggle)
// 	Description
// 		This helper is used in programs implementing IR decoding, to
// 		report a successfully decoded key press with *scancode*,
// 		*toggle* value in the given *protocol*. The scancode will be
// 		translated to a keycode using the rc keymap, and reported as
// 		an input key down event. After a period a key up event is
// 		generated. This period can be extended by calling either
// 		**bpf_rc_keydown**\ () again with the same values, or calling
// 		**bpf_rc_repeat**\ ().
//
// 		Some protocols include a toggle bit, in case the button was
// 		released and pressed again between consecutive scancodes.
//
// 		The *ctx* should point to the lirc sample as passed into
// 		the program.
//
// 		The *protocol* is the decoded protocol number (see
// 		**enum rc_proto** for some predefined values).
//
// 		This helper is only available is the kernel was compiled with
// 		the **CONFIG_BPF_LIRC_MODE2** configuration option set to
// 		"**y**".
// 	Return
// 		0
//
// u64 bpf_skb_cgroup_id(struct sk_buff *skb)
// 	Description
// 		Return the cgroup v2 id of the socket associated with the *skb*.
// 		This is roughly similar to the **bpf_get_cgroup_classid**\ ()
// 		helper for cgroup v1 by providing a tag resp. identifier that
// 		can be matched on or used for map lookups e.g. to implement
// 		policy. The cgroup v2 id of a given path in the hierarchy is
// 		exposed in user space through the f_handle API in order to get
// 		to the same 64-bit id.
//
// 		This helper can be used on TC egress path, but not on ingress,
// 		and is available only if the kernel was compiled with the
// 		**CONFIG_SOCK_CGROUP_DATA** configuration option.
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// u64 bpf_get_current_cgroup_id(void)
// 	Description
// 		Get the current cgroup id based on the cgroup within which
// 		the current task is running.
// 	Return
// 		A 64-bit integer containing the current cgroup id based
// 		on the cgroup within which the current task is running.
//
// void *bpf_get_local_storage(void *map, u64 flags)
// 	Description
// 		Get the pointer to the local storage area.
// 		The type and the size of the local storage is defined
// 		by the *map* argument.
// 		The *flags* meaning is specific for each map type,
// 		and has to be 0 for cgroup local storage.
//
// 		Depending on the BPF program type, a local storage area
// 		can be shared between multiple instances of the BPF program,
// 		running simultaneously.
//
// 		A user should care about the synchronization by himself.
// 		For example, by using the **BPF_ATOMIC** instructions to alter
// 		the shared data.
// 	Return
// 		A pointer to the local storage area.
//
// long bpf_sk_select_reuseport(struct sk_reuseport_md *reuse, struct bpf_map *map, void *key, u64 flags)
// 	Description
// 		Select a **SO_REUSEPORT** socket from a
// 		**BPF_MAP_TYPE_REUSEPORT_SOCKARRAY** *map*.
// 		It checks the selected socket is matching the incoming
// 		request in the socket buffer.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u64 bpf_skb_ancestor_cgroup_id(struct sk_buff *skb, int ancestor_level)
// 	Description
// 		Return id of cgroup v2 that is ancestor of cgroup associated
// 		with the *skb* at the *ancestor_level*.  The root cgroup is at
// 		*ancestor_level* zero and each step down the hierarchy
// 		increments the level. If *ancestor_level* == level of cgroup
// 		associated with *skb*, then return value will be same as that
// 		of **bpf_skb_cgroup_id**\ ().
//
// 		The helper is useful to implement policies based on cgroups
// 		that are upper in hierarchy than immediate cgroup associated
// 		with *skb*.
//
// 		The format of returned id and helper limitations are same as in
// 		**bpf_skb_cgroup_id**\ ().
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// struct bpf_sock *bpf_sk_lookup_tcp(void *ctx, struct bpf_sock_tuple *tuple, u32 tuple_size, u64 netns, u64 flags)
// 	Description
// 		Look for TCP socket matching *tuple*, optionally in a child
// 		network namespace *netns*. The return value must be checked,
// 		and if non-**NULL**, released via **bpf_sk_release**\ ().
//
// 		The *ctx* should point to the context of the program, such as
// 		the skb or socket (depending on the hook in use). This is used
// 		to determine the base network namespace for the lookup.
//
// 		*tuple_size* must be one of:
//
// 		**sizeof**\ (*tuple*\ **->ipv4**)
// 			Look for an IPv4 socket.
// 		**sizeof**\ (*tuple*\ **->ipv6**)
// 			Look for an IPv6 socket.
//
// 		If the *netns* is a negative signed 32-bit integer, then the
// 		socket lookup table in the netns associated with the *ctx*
// 		will be used. For the TC hooks, this is the netns of the device
// 		in the skb. For socket hooks, this is the netns of the socket.
// 		If *netns* is any other signed 32-bit value greater than or
// 		equal to zero then it specifies the ID of the netns relative to
// 		the netns associated with the *ctx*. *netns* values beyond the
// 		range of 32-bit integers are reserved for future use.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		This helper is available only if the kernel was compiled with
// 		**CONFIG_NET** configuration option.
// 	Return
// 		Pointer to **struct bpf_sock**, or **NULL** in case of failure.
// 		For sockets with reuseport option, the **struct bpf_sock**
// 		result is from *reuse*\ **->socks**\ [] using the hash of the
// 		tuple.
//
// struct bpf_sock *bpf_sk_lookup_udp(void *ctx, struct bpf_sock_tuple *tuple, u32 tuple_size, u64 netns, u64 flags)
// 	Description
// 		Look for UDP socket matching *tuple*, optionally in a child
// 		network namespace *netns*. The return value must be checked,
// 		and if non-**NULL**, released via **bpf_sk_release**\ ().
//
// 		The *ctx* should point to the context of the program, such as
// 		the skb or socket (depending on the hook in use). This is used
// 		to determine the base network namespace for the lookup.
//
// 		*tuple_size* must be one of:
//
// 		**sizeof**\ (*tuple*\ **->ipv4**)
// 			Look for an IPv4 socket.
// 		**sizeof**\ (*tuple*\ **->ipv6**)
// 			Look for an IPv6 socket.
//
// 		If the *netns* is a negative signed 32-bit integer, then the
// 		socket lookup table in the netns associated with the *ctx*
// 		will be used. For the TC hooks, this is the netns of the device
// 		in the skb. For socket hooks, this is the netns of the socket.
// 		If *netns* is any other signed 32-bit value greater than or
// 		equal to zero then it specifies the ID of the netns relative to
// 		the netns associated with the *ctx*. *netns* values beyond the
// 		range of 32-bit integers are reserved for future use.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		This helper is available only if the kernel was compiled with
// 		**CONFIG_NET** configuration option.
// 	Return
// 		Pointer to **struct bpf_sock**, or **NULL** in case of failure.
// 		For sockets with reuseport option, the **struct bpf_sock**
// 		result is from *reuse*\ **->socks**\ [] using the hash of the
// 		tuple.
//
// long bpf_sk_release(void *sock)
// 	Description
// 		Release the reference held by *sock*. *sock* must be a
// 		non-**NULL** pointer that was returned from
// 		**bpf_sk_lookup_xxx**\ ().
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_map_push_elem(struct bpf_map *map, const void *value, u64 flags)
// 	Description
// 		Push an element *value* in *map*. *flags* is one of:
//
// 		**BPF_EXIST**
// 			If the queue/stack is full, the oldest element is
// 			removed to make room for this.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_map_pop_elem(struct bpf_map *map, void *value)
// 	Description
// 		Pop an element from *map*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_map_peek_elem(struct bpf_map *map, void *value)
// 	Description
// 		Get an element from *map* without removing it.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_msg_push_data(struct sk_msg_buff *msg, u32 start, u32 len, u64 flags)
// 	Description
// 		For socket policies, insert *len* bytes into *msg* at offset
// 		*start*.
//
// 		If a program of type **BPF_PROG_TYPE_SK_MSG** is run on a
// 		*msg* it may want to insert metadata or options into the *msg*.
// 		This can later be read and used by any of the lower layer BPF
// 		hooks.
//
// 		This helper may fail if under memory pressure (a malloc
// 		fails) in these cases BPF programs will get an appropriate
// 		error and BPF programs will need to handle them.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_msg_pop_data(struct sk_msg_buff *msg, u32 start, u32 len, u64 flags)
// 	Description
// 		Will remove *len* bytes from a *msg* starting at byte *start*.
// 		This may result in **ENOMEM** errors under certain situations if
// 		an allocation and copy are required due to a full ring buffer.
// 		However, the helper will try to avoid doing the allocation
// 		if possible. Other errors can occur if input parameters are
// 		invalid either due to *start* byte not being valid part of *msg*
// 		payload and/or *pop* value being to large.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_rc_pointer_rel(void *ctx, s32 rel_x, s32 rel_y)
// 	Description
// 		This helper is used in programs implementing IR decoding, to
// 		report a successfully decoded pointer movement.
//
// 		The *ctx* should point to the lirc sample as passed into
// 		the program.
//
// 		This helper is only available is the kernel was compiled with
// 		the **CONFIG_BPF_LIRC_MODE2** configuration option set to
// 		"**y**".
// 	Return
// 		0
//
// long bpf_spin_lock(struct bpf_spin_lock *lock)
// 	Description
// 		Acquire a spinlock represented by the pointer *lock*, which is
// 		stored as part of a value of a map. Taking the lock allows to
// 		safely update the rest of the fields in that value. The
// 		spinlock can (and must) later be released with a call to
// 		**bpf_spin_unlock**\ (\ *lock*\ ).
//
// 		Spinlocks in BPF programs come with a number of restrictions
// 		and constraints:
//
// 		* **bpf_spin_lock** objects are only allowed inside maps of
// 		  types **BPF_MAP_TYPE_HASH** and **BPF_MAP_TYPE_ARRAY** (this
// 		  list could be extended in the future).
// 		* BTF description of the map is mandatory.
// 		* The BPF program can take ONE lock at a time, since taking two
// 		  or more could cause dead locks.
// 		* Only one **struct bpf_spin_lock** is allowed per map element.
// 		* When the lock is taken, calls (either BPF to BPF or helpers)
// 		  are not allowed.
// 		* The **BPF_LD_ABS** and **BPF_LD_IND** instructions are not
// 		  allowed inside a spinlock-ed region.
// 		* The BPF program MUST call **bpf_spin_unlock**\ () to release
// 		  the lock, on all execution paths, before it returns.
// 		* The BPF program can access **struct bpf_spin_lock** only via
// 		  the **bpf_spin_lock**\ () and **bpf_spin_unlock**\ ()
// 		  helpers. Loading or storing data into the **struct
// 		  bpf_spin_lock** *lock*\ **;** field of a map is not allowed.
// 		* To use the **bpf_spin_lock**\ () helper, the BTF description
// 		  of the map value must be a struct and have **struct
// 		  bpf_spin_lock** *anyname*\ **;** field at the top level.
// 		  Nested lock inside another struct is not allowed.
// 		* The **struct bpf_spin_lock** *lock* field in a map value must
// 		  be aligned on a multiple of 4 bytes in that value.
// 		* Syscall with command **BPF_MAP_LOOKUP_ELEM** does not copy
// 		  the **bpf_spin_lock** field to user space.
// 		* Syscall with command **BPF_MAP_UPDATE_ELEM**, or update from
// 		  a BPF program, do not update the **bpf_spin_lock** field.
// 		* **bpf_spin_lock** cannot be on the stack or inside a
// 		  networking packet (it can only be inside of a map values).
// 		* **bpf_spin_lock** is available to root only.
// 		* Tracing programs and socket filter programs cannot use
// 		  **bpf_spin_lock**\ () due to insufficient preemption checks
// 		  (but this may change in the future).
// 		* **bpf_spin_lock** is not allowed in inner maps of map-in-map.
// 	Return
// 		0
//
// long bpf_spin_unlock(struct bpf_spin_lock *lock)
// 	Description
// 		Release the *lock* previously locked by a call to
// 		**bpf_spin_lock**\ (\ *lock*\ ).
// 	Return
// 		0
//
// struct bpf_sock *bpf_sk_fullsock(struct bpf_sock *sk)
// 	Description
// 		This helper gets a **struct bpf_sock** pointer such
// 		that all the fields in this **bpf_sock** can be accessed.
// 	Return
// 		A **struct bpf_sock** pointer on success, or **NULL** in
// 		case of failure.
//
// struct bpf_tcp_sock *bpf_tcp_sock(struct bpf_sock *sk)
// 	Description
// 		This helper gets a **struct bpf_tcp_sock** pointer from a
// 		**struct bpf_sock** pointer.
// 	Return
// 		A **struct bpf_tcp_sock** pointer on success, or **NULL** in
// 		case of failure.
//
// long bpf_skb_ecn_set_ce(struct sk_buff *skb)
// 	Description
// 		Set ECN (Explicit Congestion Notification) field of IP header
// 		to **CE** (Congestion Encountered) if current value is **ECT**
// 		(ECN Capable Transport). Otherwise, do nothing. Works with IPv6
// 		and IPv4.
// 	Return
// 		1 if the **CE** flag is set (either by the current helper call
// 		or because it was already present), 0 if it is not set.
//
// struct bpf_sock *bpf_get_listener_sock(struct bpf_sock *sk)
// 	Description
// 		Return a **struct bpf_sock** pointer in **TCP_LISTEN** state.
// 		**bpf_sk_release**\ () is unnecessary and not allowed.
// 	Return
// 		A **struct bpf_sock** pointer on success, or **NULL** in
// 		case of failure.
//
// struct bpf_sock *bpf_skc_lookup_tcp(void *ctx, struct bpf_sock_tuple *tuple, u32 tuple_size, u64 netns, u64 flags)
// 	Description
// 		Look for TCP socket matching *tuple*, optionally in a child
// 		network namespace *netns*. The return value must be checked,
// 		and if non-**NULL**, released via **bpf_sk_release**\ ().
//
// 		This function is identical to **bpf_sk_lookup_tcp**\ (), except
// 		that it also returns timewait or request sockets. Use
// 		**bpf_sk_fullsock**\ () or **bpf_tcp_sock**\ () to access the
// 		full structure.
//
// 		This helper is available only if the kernel was compiled with
// 		**CONFIG_NET** configuration option.
// 	Return
// 		Pointer to **struct bpf_sock**, or **NULL** in case of failure.
// 		For sockets with reuseport option, the **struct bpf_sock**
// 		result is from *reuse*\ **->socks**\ [] using the hash of the
// 		tuple.
//
// long bpf_tcp_check_syncookie(void *sk, void *iph, u32 iph_len, struct tcphdr *th, u32 th_len)
// 	Description
// 		Check whether *iph* and *th* contain a valid SYN cookie ACK for
// 		the listening socket in *sk*.
//
// 		*iph* points to the start of the IPv4 or IPv6 header, while
// 		*iph_len* contains **sizeof**\ (**struct iphdr**) or
// 		**sizeof**\ (**struct ipv6hdr**).
//
// 		*th* points to the start of the TCP header, while *th_len*
// 		contains the length of the TCP header (at least
// 		**sizeof**\ (**struct tcphdr**)).
// 	Return
// 		0 if *iph* and *th* are a valid SYN cookie ACK, or a negative
// 		error otherwise.
//
// long bpf_sysctl_get_name(struct bpf_sysctl *ctx, char *buf, size_t buf_len, u64 flags)
// 	Description
// 		Get name of sysctl in /proc/sys/ and copy it into provided by
// 		program buffer *buf* of size *buf_len*.
//
// 		The buffer is always NUL terminated, unless it's zero-sized.
//
// 		If *flags* is zero, full name (e.g. "net/ipv4/tcp_mem") is
// 		copied. Use **BPF_F_SYSCTL_BASE_NAME** flag to copy base name
// 		only (e.g. "tcp_mem").
// 	Return
// 		Number of character copied (not including the trailing NUL).
//
// 		**-E2BIG** if the buffer wasn't big enough (*buf* will contain
// 		truncated name in this case).
//
// long bpf_sysctl_get_current_value(struct bpf_sysctl *ctx, char *buf, size_t buf_len)
// 	Description
// 		Get current value of sysctl as it is presented in /proc/sys
// 		(incl. newline, etc), and copy it as a string into provided
// 		by program buffer *buf* of size *buf_len*.
//
// 		The whole value is copied, no matter what file position user
// 		space issued e.g. sys_read at.
//
// 		The buffer is always NUL terminated, unless it's zero-sized.
// 	Return
// 		Number of character copied (not including the trailing NUL).
//
// 		**-E2BIG** if the buffer wasn't big enough (*buf* will contain
// 		truncated name in this case).
//
// 		**-EINVAL** if current value was unavailable, e.g. because
// 		sysctl is uninitialized and read returns -EIO for it.
//
// long bpf_sysctl_get_new_value(struct bpf_sysctl *ctx, char *buf, size_t buf_len)
// 	Description
// 		Get new value being written by user space to sysctl (before
// 		the actual write happens) and copy it as a string into
// 		provided by program buffer *buf* of size *buf_len*.
//
// 		User space may write new value at file position > 0.
//
// 		The buffer is always NUL terminated, unless it's zero-sized.
// 	Return
// 		Number of character copied (not including the trailing NUL).
//
// 		**-E2BIG** if the buffer wasn't big enough (*buf* will contain
// 		truncated name in this case).
//
// 		**-EINVAL** if sysctl is being read.
//
// long bpf_sysctl_set_new_value(struct bpf_sysctl *ctx, const char *buf, size_t buf_len)
// 	Description
// 		Override new value being written by user space to sysctl with
// 		value provided by program in buffer *buf* of size *buf_len*.
//
// 		*buf* should contain a string in same form as provided by user
// 		space on sysctl write.
//
// 		User space may write new value at file position > 0. To override
// 		the whole sysctl value file position should be set to zero.
// 	Return
// 		0 on success.
//
// 		**-E2BIG** if the *buf_len* is too big.
//
// 		**-EINVAL** if sysctl is being read.
//
// long bpf_strtol(const char *buf, size_t buf_len, u64 flags, long *res)
// 	Description
// 		Convert the initial part of the string from buffer *buf* of
// 		size *buf_len* to a long integer according to the given base
// 		and save the result in *res*.
//
// 		The string may begin with an arbitrary amount of white space
// 		(as determined by **isspace**\ (3)) followed by a single
// 		optional '**-**' sign.
//
// 		Five least significant bits of *flags* encode base, other bits
// 		are currently unused.
//
// 		Base must be either 8, 10, 16 or 0 to detect it automatically
// 		similar to user space **strtol**\ (3).
// 	Return
// 		Number of characters consumed on success. Must be positive but
// 		no more than *buf_len*.
//
// 		**-EINVAL** if no valid digits were found or unsupported base
// 		was provided.
//
// 		**-ERANGE** if resulting value was out of range.
//
// long bpf_strtoul(const char *buf, size_t buf_len, u64 flags, unsigned long *res)
// 	Description
// 		Convert the initial part of the string from buffer *buf* of
// 		size *buf_len* to an unsigned long integer according to the
// 		given base and save the result in *res*.
//
// 		The string may begin with an arbitrary amount of white space
// 		(as determined by **isspace**\ (3)).
//
// 		Five least significant bits of *flags* encode base, other bits
// 		are currently unused.
//
// 		Base must be either 8, 10, 16 or 0 to detect it automatically
// 		similar to user space **strtoul**\ (3).
// 	Return
// 		Number of characters consumed on success. Must be positive but
// 		no more than *buf_len*.
//
// 		**-EINVAL** if no valid digits were found or unsupported base
// 		was provided.
//
// 		**-ERANGE** if resulting value was out of range.
//
// void *bpf_sk_storage_get(struct bpf_map *map, void *sk, void *value, u64 flags)
// 	Description
// 		Get a bpf-local-storage from a *sk*.
//
// 		Logically, it could be thought of getting the value from
// 		a *map* with *sk* as the **key**.  From this
// 		perspective,  the usage is not much different from
// 		**bpf_map_lookup_elem**\ (*map*, **&**\ *sk*) except this
// 		helper enforces the key must be a full socket and the map must
// 		be a **BPF_MAP_TYPE_SK_STORAGE** also.
//
// 		Underneath, the value is stored locally at *sk* instead of
// 		the *map*.  The *map* is used as the bpf-local-storage
// 		"type". The bpf-local-storage "type" (i.e. the *map*) is
// 		searched against all bpf-local-storages residing at *sk*.
//
// 		*sk* is a kernel **struct sock** pointer for LSM program.
// 		*sk* is a **struct bpf_sock** pointer for other program types.
//
// 		An optional *flags* (**BPF_SK_STORAGE_GET_F_CREATE**) can be
// 		used such that a new bpf-local-storage will be
// 		created if one does not exist.  *value* can be used
// 		together with **BPF_SK_STORAGE_GET_F_CREATE** to specify
// 		the initial value of a bpf-local-storage.  If *value* is
// 		**NULL**, the new bpf-local-storage will be zero initialized.
// 	Return
// 		A bpf-local-storage pointer is returned on success.
//
// 		**NULL** if not found or there was an error in adding
// 		a new bpf-local-storage.
//
// long bpf_sk_storage_delete(struct bpf_map *map, void *sk)
// 	Description
// 		Delete a bpf-local-storage from a *sk*.
// 	Return
// 		0 on success.
//
// 		**-ENOENT** if the bpf-local-storage cannot be found.
// 		**-EINVAL** if sk is not a fullsock (e.g. a request_sock).
//
// long bpf_send_signal(u32 sig)
// 	Description
// 		Send signal *sig* to the process of the current task.
// 		The signal may be delivered to any of this process's threads.
// 	Return
// 		0 on success or successfully queued.
//
// 		**-EBUSY** if work queue under nmi is full.
//
// 		**-EINVAL** if *sig* is invalid.
//
// 		**-EPERM** if no permission to send the *sig*.
//
// 		**-EAGAIN** if bpf program can try again.
//
// s64 bpf_tcp_gen_syncookie(void *sk, void *iph, u32 iph_len, struct tcphdr *th, u32 th_len)
// 	Description
// 		Try to issue a SYN cookie for the packet with corresponding
// 		IP/TCP headers, *iph* and *th*, on the listening socket in *sk*.
//
// 		*iph* points to the start of the IPv4 or IPv6 header, while
// 		*iph_len* contains **sizeof**\ (**struct iphdr**) or
// 		**sizeof**\ (**struct ipv6hdr**).
//
// 		*th* points to the start of the TCP header, while *th_len*
// 		contains the length of the TCP header with options (at least
// 		**sizeof**\ (**struct tcphdr**)).
// 	Return
// 		On success, lower 32 bits hold the generated SYN cookie in
// 		followed by 16 bits which hold the MSS value for that cookie,
// 		and the top 16 bits are unused.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EINVAL** SYN cookie cannot be issued due to error
//
// 		**-ENOENT** SYN cookie should not be issued (no SYN flood)
//
// 		**-EOPNOTSUPP** kernel configuration does not enable SYN cookies
//
// 		**-EPROTONOSUPPORT** IP packet version is not 4 or 6
//
// long bpf_skb_output(void *ctx, struct bpf_map *map, u64 flags, void *data, u64 size)
// 	Description
// 		Write raw *data* blob into a special BPF perf event held by
// 		*map* of type **BPF_MAP_TYPE_PERF_EVENT_ARRAY**. This perf
// 		event must have the following attributes: **PERF_SAMPLE_RAW**
// 		as **sample_type**, **PERF_TYPE_SOFTWARE** as **type**, and
// 		**PERF_COUNT_SW_BPF_OUTPUT** as **config**.
//
// 		The *flags* are used to indicate the index in *map* for which
// 		the value must be put, masked with **BPF_F_INDEX_MASK**.
// 		Alternatively, *flags* can be set to **BPF_F_CURRENT_CPU**
// 		to indicate that the index of the current CPU core should be
// 		used.
//
// 		The value to write, of *size*, is passed through eBPF stack and
// 		pointed by *data*.
//
// 		*ctx* is a pointer to in-kernel struct sk_buff.
//
// 		This helper is similar to **bpf_perf_event_output**\ () but
// 		restricted to raw_tracepoint bpf programs.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_probe_read_user(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		Safely attempt to read *size* bytes from user space address
// 		*unsafe_ptr* and store the data in *dst*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_probe_read_kernel(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		Safely attempt to read *size* bytes from kernel space address
// 		*unsafe_ptr* and store the data in *dst*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_probe_read_user_str(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		Copy a NUL terminated string from an unsafe user address
// 		*unsafe_ptr* to *dst*. The *size* should include the
// 		terminating NUL byte. In case the string length is smaller than
// 		*size*, the target is not padded with further NUL bytes. If the
// 		string length is larger than *size*, just *size*-1 bytes are
// 		copied and the last byte is set to NUL.
//
// 		On success, returns the number of bytes that were written,
// 		including the terminal NUL. This makes this helper useful in
// 		tracing programs for reading strings, and more importantly to
// 		get its length at runtime. See the following snippet:
//
// 		::
//
// 			SEC("kprobe/sys_open")
// 			void bpf_sys_open(struct pt_regs *ctx)
// 			{
// 			        char buf[PATHLEN]; // PATHLEN is defined to 256
// 			        int res = bpf_probe_read_user_str(buf, sizeof(buf),
// 				                                  ctx->di);
//
// 				// Consume buf, for example push it to
// 				// userspace via bpf_perf_event_output(); we
// 				// can use res (the string length) as event
// 				// size, after checking its boundaries.
// 			}
//
// 		In comparison, using **bpf_probe_read_user**\ () helper here
// 		instead to read the string would require to estimate the length
// 		at compile time, and would often result in copying more memory
// 		than necessary.
//
// 		Another useful use case is when parsing individual process
// 		arguments or individual environment variables navigating
// 		*current*\ **->mm->arg_start** and *current* * 		**->mm->env_start**: using this helper and the return value,
// 		one can quickly iterate at the right offset of the memory area.
// 	Return
// 		On success, the strictly positive length of the output string,
// 		including the trailing NUL character. On error, a negative
// 		value.
//
// long bpf_probe_read_kernel_str(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		Copy a NUL terminated string from an unsafe kernel address *unsafe_ptr*
// 		to *dst*. Same semantics as with **bpf_probe_read_user_str**\ () apply.
// 	Return
// 		On success, the strictly positive length of the string, including
// 		the trailing NUL character. On error, a negative value.
//
// long bpf_tcp_send_ack(void *tp, u32 rcv_nxt)
// 	Description
// 		Send out a tcp-ack. *tp* is the in-kernel struct **tcp_sock**.
// 		*rcv_nxt* is the ack_seq to be sent out.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_send_signal_thread(u32 sig)
// 	Description
// 		Send signal *sig* to the thread corresponding to the current task.
// 	Return
// 		0 on success or successfully queued.
//
// 		**-EBUSY** if work queue under nmi is full.
//
// 		**-EINVAL** if *sig* is invalid.
//
// 		**-EPERM** if no permission to send the *sig*.
//
// 		**-EAGAIN** if bpf program can try again.
//
// u64 bpf_jiffies64(void)
// 	Description
// 		Obtain the 64bit jiffies
// 	Return
// 		The 64 bit jiffies
//
// long bpf_read_branch_records(struct bpf_perf_event_data *ctx, void *buf, u32 size, u64 flags)
// 	Description
// 		For an eBPF program attached to a perf event, retrieve the
// 		branch records (**struct perf_branch_entry**) associated to *ctx*
// 		and store it in the buffer pointed by *buf* up to size
// 		*size* bytes.
// 	Return
// 		On success, number of bytes written to *buf*. On error, a
// 		negative value.
//
// 		The *flags* can be set to **BPF_F_GET_BRANCH_RECORDS_SIZE** to
// 		instead return the number of bytes required to store all the
// 		branch entries. If this flag is set, *buf* may be NULL.
//
// 		**-EINVAL** if arguments invalid or **size** not a multiple
// 		of **sizeof**\ (**struct perf_branch_entry**\ ).
//
// 		**-ENOENT** if architecture does not support branch records.
//
// long bpf_get_ns_current_pid_tgid(u64 dev, u64 ino, struct bpf_pidns_info *nsdata, u32 size)
// 	Description
// 		Returns 0 on success, values for *pid* and *tgid* as seen from the current
// 		*namespace* will be returned in *nsdata*.
// 	Return
// 		0 on success, or one of the following in case of failure:
//
// 		**-EINVAL** if dev and inum supplied don't match dev_t and inode number
//              with nsfs of current task, or if dev conversion to dev_t lost high bits.
//
// 		**-ENOENT** if pidns does not exists for the current task.
//
// long bpf_xdp_output(void *ctx, struct bpf_map *map, u64 flags, void *data, u64 size)
// 	Description
// 		Write raw *data* blob into a special BPF perf event held by
// 		*map* of type **BPF_MAP_TYPE_PERF_EVENT_ARRAY**. This perf
// 		event must have the following attributes: **PERF_SAMPLE_RAW**
// 		as **sample_type**, **PERF_TYPE_SOFTWARE** as **type**, and
// 		**PERF_COUNT_SW_BPF_OUTPUT** as **config**.
//
// 		The *flags* are used to indicate the index in *map* for which
// 		the value must be put, masked with **BPF_F_INDEX_MASK**.
// 		Alternatively, *flags* can be set to **BPF_F_CURRENT_CPU**
// 		to indicate that the index of the current CPU core should be
// 		used.
//
// 		The value to write, of *size*, is passed through eBPF stack and
// 		pointed by *data*.
//
// 		*ctx* is a pointer to in-kernel struct xdp_buff.
//
// 		This helper is similar to **bpf_perf_eventoutput**\ () but
// 		restricted to raw_tracepoint bpf programs.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u64 bpf_get_netns_cookie(void *ctx)
// 	Description
// 		Retrieve the cookie (generated by the kernel) of the network
// 		namespace the input *ctx* is associated with. The network
// 		namespace cookie remains stable for its lifetime and provides
// 		a global identifier that can be assumed unique. If *ctx* is
// 		NULL, then the helper returns the cookie for the initial
// 		network namespace. The cookie itself is very similar to that
// 		of **bpf_get_socket_cookie**\ () helper, but for network
// 		namespaces instead of sockets.
// 	Return
// 		A 8-byte long opaque number.
//
// u64 bpf_get_current_ancestor_cgroup_id(int ancestor_level)
// 	Description
// 		Return id of cgroup v2 that is ancestor of the cgroup associated
// 		with the current task at the *ancestor_level*. The root cgroup
// 		is at *ancestor_level* zero and each step down the hierarchy
// 		increments the level. If *ancestor_level* == level of cgroup
// 		associated with the current task, then return value will be the
// 		same as that of **bpf_get_current_cgroup_id**\ ().
//
// 		The helper is useful to implement policies based on cgroups
// 		that are upper in hierarchy than immediate cgroup associated
// 		with the current task.
//
// 		The format of returned id and helper limitations are same as in
// 		**bpf_get_current_cgroup_id**\ ().
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// long bpf_sk_assign(struct sk_buff *skb, void *sk, u64 flags)
// 	Description
// 		Helper is overloaded depending on BPF program type. This
// 		description applies to **BPF_PROG_TYPE_SCHED_CLS** and
// 		**BPF_PROG_TYPE_SCHED_ACT** programs.
//
// 		Assign the *sk* to the *skb*. When combined with appropriate
// 		routing configuration to receive the packet towards the socket,
// 		will cause *skb* to be delivered to the specified socket.
// 		Subsequent redirection of *skb* via  **bpf_redirect**\ (),
// 		**bpf_clone_redirect**\ () or other methods outside of BPF may
// 		interfere with successful delivery to the socket.
//
// 		This operation is only valid from TC ingress path.
//
// 		The *flags* argument must be zero.
// 	Return
// 		0 on success, or a negative error in case of failure:
//
// 		**-EINVAL** if specified *flags* are not supported.
//
// 		**-ENOENT** if the socket is unavailable for assignment.
//
// 		**-ENETUNREACH** if the socket is unreachable (wrong netns).
//
// 		**-EOPNOTSUPP** if the operation is not supported, for example
// 		a call from outside of TC ingress.
//
// long bpf_sk_assign(struct bpf_sk_lookup *ctx, struct bpf_sock *sk, u64 flags)
// 	Description
// 		Helper is overloaded depending on BPF program type. This
// 		description applies to **BPF_PROG_TYPE_SK_LOOKUP** programs.
//
// 		Select the *sk* as a result of a socket lookup.
//
// 		For the operation to succeed passed socket must be compatible
// 		with the packet description provided by the *ctx* object.
//
// 		L4 protocol (**IPPROTO_TCP** or **IPPROTO_UDP**) must
// 		be an exact match. While IP family (**AF_INET** or
// 		**AF_INET6**) must be compatible, that is IPv6 sockets
// 		that are not v6-only can be selected for IPv4 packets.
//
// 		Only TCP listeners and UDP unconnected sockets can be
// 		selected. *sk* can also be NULL to reset any previous
// 		selection.
//
// 		*flags* argument can combination of following values:
//
// 		* **BPF_SK_LOOKUP_F_REPLACE** to override the previous
// 		  socket selection, potentially done by a BPF program
// 		  that ran before us.
//
// 		* **BPF_SK_LOOKUP_F_NO_REUSEPORT** to skip
// 		  load-balancing within reuseport group for the socket
// 		  being selected.
//
// 		On success *ctx->sk* will point to the selected socket.
//
// 	Return
// 		0 on success, or a negative errno in case of failure.
//
// 		* **-EAFNOSUPPORT** if socket family (*sk->family*) is
// 		  not compatible with packet family (*ctx->family*).
//
// 		* **-EEXIST** if socket has been already selected,
// 		  potentially by another program, and
// 		  **BPF_SK_LOOKUP_F_REPLACE** flag was not specified.
//
// 		* **-EINVAL** if unsupported flags were specified.
//
// 		* **-EPROTOTYPE** if socket L4 protocol
// 		  (*sk->protocol*) doesn't match packet protocol
// 		  (*ctx->protocol*).
//
// 		* **-ESOCKTNOSUPPORT** if socket is not in allowed
// 		  state (TCP listening or UDP unconnected).
//
// u64 bpf_ktime_get_boot_ns(void)
// 	Description
// 		Return the time elapsed since system boot, in nanoseconds.
// 		Does include the time the system was suspended.
// 		See: **clock_gettime**\ (**CLOCK_BOOTTIME**)
// 	Return
// 		Current *ktime*.
//
// long bpf_seq_printf(struct seq_file *m, const char *fmt, u32 fmt_size, const void *data, u32 data_len)
// 	Description
// 		**bpf_seq_printf**\ () uses seq_file **seq_printf**\ () to print
// 		out the format string.
// 		The *m* represents the seq_file. The *fmt* and *fmt_size* are for
// 		the format string itself. The *data* and *data_len* are format string
// 		arguments. The *data* are a **u64** array and corresponding format string
// 		values are stored in the array. For strings and pointers where pointees
// 		are accessed, only the pointer values are stored in the *data* array.
// 		The *data_len* is the size of *data* in bytes - must be a multiple of 8.
//
// 		Formats **%s**, **%p{i,I}{4,6}** requires to read kernel memory.
// 		Reading kernel memory may fail due to either invalid address or
// 		valid address but requiring a major memory fault. If reading kernel memory
// 		fails, the string for **%s** will be an empty string, and the ip
// 		address for **%p{i,I}{4,6}** will be 0. Not returning error to
// 		bpf program is consistent with what **bpf_trace_printk**\ () does for now.
// 	Return
// 		0 on success, or a negative error in case of failure:
//
// 		**-EBUSY** if per-CPU memory copy buffer is busy, can try again
// 		by returning 1 from bpf program.
//
// 		**-EINVAL** if arguments are invalid, or if *fmt* is invalid/unsupported.
//
// 		**-E2BIG** if *fmt* contains too many format specifiers.
//
// 		**-EOVERFLOW** if an overflow happened: The same object will be tried again.
//
// long bpf_seq_write(struct seq_file *m, const void *data, u32 len)
// 	Description
// 		**bpf_seq_write**\ () uses seq_file **seq_write**\ () to write the data.
// 		The *m* represents the seq_file. The *data* and *len* represent the
// 		data to write in bytes.
// 	Return
// 		0 on success, or a negative error in case of failure:
//
// 		**-EOVERFLOW** if an overflow happened: The same object will be tried again.
//
// u64 bpf_sk_cgroup_id(void *sk)
// 	Description
// 		Return the cgroup v2 id of the socket *sk*.
//
// 		*sk* must be a non-**NULL** pointer to a socket, e.g. one
// 		returned from **bpf_sk_lookup_xxx**\ (),
// 		**bpf_sk_fullsock**\ (), etc. The format of returned id is
// 		same as in **bpf_skb_cgroup_id**\ ().
//
// 		This helper is available only if the kernel was compiled with
// 		the **CONFIG_SOCK_CGROUP_DATA** configuration option.
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// u64 bpf_sk_ancestor_cgroup_id(void *sk, int ancestor_level)
// 	Description
// 		Return id of cgroup v2 that is ancestor of cgroup associated
// 		with the *sk* at the *ancestor_level*.  The root cgroup is at
// 		*ancestor_level* zero and each step down the hierarchy
// 		increments the level. If *ancestor_level* == level of cgroup
// 		associated with *sk*, then return value will be same as that
// 		of **bpf_sk_cgroup_id**\ ().
//
// 		The helper is useful to implement policies based on cgroups
// 		that are upper in hierarchy than immediate cgroup associated
// 		with *sk*.
//
// 		The format of returned id and helper limitations are same as in
// 		**bpf_sk_cgroup_id**\ ().
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// long bpf_ringbuf_output(void *ringbuf, void *data, u64 size, u64 flags)
// 	Description
// 		Copy *size* bytes from *data* into a ring buffer *ringbuf*.
// 		If **BPF_RB_NO_WAKEUP** is specified in *flags*, no notification
// 		of new data availability is sent.
// 		If **BPF_RB_FORCE_WAKEUP** is specified in *flags*, notification
// 		of new data availability is sent unconditionally.
// 		If **0** is specified in *flags*, an adaptive notification
// 		of new data availability is sent.
//
// 		An adaptive notification is a notification sent whenever the user-space
// 		process has caught up and consumed all available payloads. In case the user-space
// 		process is still processing a previous payload, then no notification is needed
// 		as it will process the newly added payload automatically.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// void *bpf_ringbuf_reserve(void *ringbuf, u64 size, u64 flags)
// 	Description
// 		Reserve *size* bytes of payload in a ring buffer *ringbuf*.
// 		*flags* must be 0.
// 	Return
// 		Valid pointer with *size* bytes of memory available; NULL,
// 		otherwise.
//
// void bpf_ringbuf_submit(void *data, u64 flags)
// 	Description
// 		Submit reserved ring buffer sample, pointed to by *data*.
// 		If **BPF_RB_NO_WAKEUP** is specified in *flags*, no notification
// 		of new data availability is sent.
// 		If **BPF_RB_FORCE_WAKEUP** is specified in *flags*, notification
// 		of new data availability is sent unconditionally.
// 		If **0** is specified in *flags*, an adaptive notification
// 		of new data availability is sent.
//
// 		See 'bpf_ringbuf_output()' for the definition of adaptive notification.
// 	Return
// 		Nothing. Always succeeds.
//
// void bpf_ringbuf_discard(void *data, u64 flags)
// 	Description
// 		Discard reserved ring buffer sample, pointed to by *data*.
// 		If **BPF_RB_NO_WAKEUP** is specified in *flags*, no notification
// 		of new data availability is sent. Discarded records remain in
// 		the ring buffer until consumed by user space, so a later submit
// 		using adaptive wakeup might not wake up the consumer.
// 		If **BPF_RB_FORCE_WAKEUP** is specified in *flags*, notification
// 		of new data availability is sent unconditionally.
// 		If **0** is specified in *flags*, an adaptive notification
// 		of new data availability is sent.
//
// 		See 'bpf_ringbuf_output()' for the definition of adaptive notification.
// 	Return
// 		Nothing. Always succeeds.
//
// u64 bpf_ringbuf_query(void *ringbuf, u64 flags)
// 	Description
// 		Query various characteristics of provided ring buffer. What
// 		exactly is queries is determined by *flags*:
//
// 		* **BPF_RB_AVAIL_DATA**: Amount of data not yet consumed.
// 		* **BPF_RB_RING_SIZE**: The size of ring buffer.
// 		* **BPF_RB_CONS_POS**: Consumer position (can wrap around).
// 		* **BPF_RB_PROD_POS**: Producer(s) position (can wrap around).
// 		* **BPF_RB_OVERWRITE_POS**: Overwrite position (can wrap around).
//
// 		Data returned is just a momentary snapshot of actual values
// 		and could be inaccurate, so this facility should be used to
// 		power heuristics and for reporting, not to make 100% correct
// 		calculation.
// 	Return
// 		Requested value, or 0, if *flags* are not recognized.
//
// long bpf_csum_level(struct sk_buff *skb, u64 level)
// 	Description
// 		Change the skbs checksum level by one layer up or down, or
// 		reset it entirely to none in order to have the stack perform
// 		checksum validation. The level is applicable to the following
// 		protocols: TCP, UDP, GRE, SCTP, FCOE. For example, a decap of
// 		| ETH | IP | UDP | GUE | IP | TCP | into | ETH | IP | TCP |
// 		through **bpf_skb_adjust_room**\ () helper with passing in
// 		**BPF_F_ADJ_ROOM_NO_CSUM_RESET** flag would require one	call
// 		to **bpf_csum_level**\ () with **BPF_CSUM_LEVEL_DEC** since
// 		the UDP header is removed. Similarly, an encap of the latter
// 		into the former could be accompanied by a helper call to
// 		**bpf_csum_level**\ () with **BPF_CSUM_LEVEL_INC** if the
// 		skb is still intended to be processed in higher layers of the
// 		stack instead of just egressing at tc.
//
// 		There are three supported level settings at this time:
//
// 		* **BPF_CSUM_LEVEL_INC**: Increases skb->csum_level for skbs
// 		  with CHECKSUM_UNNECESSARY.
// 		* **BPF_CSUM_LEVEL_DEC**: Decreases skb->csum_level for skbs
// 		  with CHECKSUM_UNNECESSARY.
// 		* **BPF_CSUM_LEVEL_RESET**: Resets skb->csum_level to 0 and
// 		  sets CHECKSUM_NONE to force checksum validation by the stack.
// 		* **BPF_CSUM_LEVEL_QUERY**: No-op, returns the current
// 		  skb->csum_level.
// 	Return
// 		0 on success, or a negative error in case of failure. In the
// 		case of **BPF_CSUM_LEVEL_QUERY**, the current skb->csum_level
// 		is returned or the error code -EACCES in case the skb is not
// 		subject to CHECKSUM_UNNECESSARY.
//
// struct tcp6_sock *bpf_skc_to_tcp6_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *tcp6_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// struct tcp_sock *bpf_skc_to_tcp_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *tcp_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// struct tcp_timewait_sock *bpf_skc_to_tcp_timewait_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *tcp_timewait_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// struct tcp_request_sock *bpf_skc_to_tcp_request_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *tcp_request_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// struct udp6_sock *bpf_skc_to_udp6_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *udp6_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// long bpf_get_task_stack(struct task_struct *task, void *buf, u32 size, u64 flags)
// 	Description
// 		Return a user or a kernel stack in bpf program provided buffer.
// 		Note: the user stack will only be populated if the *task* is
// 		the current task; all other tasks will return -EOPNOTSUPP.
// 		To achieve this, the helper needs *task*, which is a valid
// 		pointer to **struct task_struct**. To store the stacktrace, the
// 		bpf program provides *buf* with a nonnegative *size*.
//
// 		The last argument, *flags*, holds the number of stack frames to
// 		skip (from 0 to 255), masked with
// 		**BPF_F_SKIP_FIELD_MASK**. The next bits can be used to set
// 		the following flags:
//
// 		**BPF_F_USER_STACK**
// 			Collect a user space stack instead of a kernel stack.
// 			The *task* must be the current task.
// 		**BPF_F_USER_BUILD_ID**
// 			Collect buildid+offset instead of ips for user stack,
// 			only valid if **BPF_F_USER_STACK** is also specified.
//
// 		**bpf_get_task_stack**\ () can collect up to
// 		**PERF_MAX_STACK_DEPTH** both kernel and user frames, subject
// 		to sufficient large buffer size. Note that
// 		this limit can be controlled with the **sysctl** program, and
// 		that it should be manually increased in order to profile long
// 		user stacks (such as stacks for Java programs). To do so, use:
//
// 		::
//
// 			# sysctl kernel.perf_event_max_stack=<new value>
// 	Return
// 		The non-negative copied *buf* length equal to or less than
// 		*size* on success, or a negative error in case of failure.
//
// long bpf_load_hdr_opt(struct bpf_sock_ops *skops, void *searchby_res, u32 len, u64 flags)
// 	Description
// 		Load header option.  Support reading a particular TCP header
// 		option for bpf program (**BPF_PROG_TYPE_SOCK_OPS**).
//
// 		If *flags* is 0, it will search the option from the
// 		*skops*\ **->skb_data**.  The comment in **struct bpf_sock_ops**
// 		has details on what skb_data contains under different
// 		*skops*\ **->op**.
//
// 		The first byte of the *searchby_res* specifies the
// 		kind that it wants to search.
//
// 		If the searching kind is an experimental kind
// 		(i.e. 253 or 254 according to RFC6994).  It also
// 		needs to specify the "magic" which is either
// 		2 bytes or 4 bytes.  It then also needs to
// 		specify the size of the magic by using
// 		the 2nd byte which is "kind-length" of a TCP
// 		header option and the "kind-length" also
// 		includes the first 2 bytes "kind" and "kind-length"
// 		itself as a normal TCP header option also does.
//
// 		For example, to search experimental kind 254 with
// 		2 byte magic 0xeB9F, the searchby_res should be
// 		[ 254, 4, 0xeB, 0x9F, 0, 0, .... 0 ].
//
// 		To search for the standard window scale option (3),
// 		the *searchby_res* should be [ 3, 0, 0, .... 0 ].
// 		Note, kind-length must be 0 for regular option.
//
// 		Searching for No-Op (0) and End-of-Option-List (1) are
// 		not supported.
//
// 		*len* must be at least 2 bytes which is the minimal size
// 		of a header option.
//
// 		Supported flags:
//
// 		* **BPF_LOAD_HDR_OPT_TCP_SYN** to search from the
// 		  saved_syn packet or the just-received syn packet.
//
// 	Return
// 		> 0 when found, the header option is copied to *searchby_res*.
// 		The return value is the total length copied. On failure, a
// 		negative error code is returned:
//
// 		**-EINVAL** if a parameter is invalid.
//
// 		**-ENOMSG** if the option is not found.
//
// 		**-ENOENT** if no syn packet is available when
// 		**BPF_LOAD_HDR_OPT_TCP_SYN** is used.
//
// 		**-ENOSPC** if there is not enough space.  Only *len* number of
// 		bytes are copied.
//
// 		**-EFAULT** on failure to parse the header options in the
// 		packet.
//
// 		**-EPERM** if the helper cannot be used under the current
// 		*skops*\ **->op**.
//
// long bpf_store_hdr_opt(struct bpf_sock_ops *skops, const void *from, u32 len, u64 flags)
// 	Description
// 		Store header option.  The data will be copied
// 		from buffer *from* with length *len* to the TCP header.
//
// 		The buffer *from* should have the whole option that
// 		includes the kind, kind-length, and the actual
// 		option data.  The *len* must be at least kind-length
// 		long.  The kind-length does not have to be 4 byte
// 		aligned.  The kernel will take care of the padding
// 		and setting the 4 bytes aligned value to th->doff.
//
// 		This helper will check for duplicated option
// 		by searching the same option in the outgoing skb.
//
// 		This helper can only be called during
// 		**BPF_SOCK_OPS_WRITE_HDR_OPT_CB**.
//
// 	Return
// 		0 on success, or negative error in case of failure:
//
// 		**-EINVAL** If param is invalid.
//
// 		**-ENOSPC** if there is not enough space in the header.
// 		Nothing has been written
//
// 		**-EEXIST** if the option already exists.
//
// 		**-EFAULT** on failure to parse the existing header options.
//
// 		**-EPERM** if the helper cannot be used under the current
// 		*skops*\ **->op**.
//
// long bpf_reserve_hdr_opt(struct bpf_sock_ops *skops, u32 len, u64 flags)
// 	Description
// 		Reserve *len* bytes for the bpf header option.  The
// 		space will be used by **bpf_store_hdr_opt**\ () later in
// 		**BPF_SOCK_OPS_WRITE_HDR_OPT_CB**.
//
// 		If **bpf_reserve_hdr_opt**\ () is called multiple times,
// 		the total number of bytes will be reserved.
//
// 		This helper can only be called during
// 		**BPF_SOCK_OPS_HDR_OPT_LEN_CB**.
//
// 	Return
// 		0 on success, or negative error in case of failure:
//
// 		**-EINVAL** if a parameter is invalid.
//
// 		**-ENOSPC** if there is not enough space in the header.
//
// 		**-EPERM** if the helper cannot be used under the current
// 		*skops*\ **->op**.
//
// void *bpf_inode_storage_get(struct bpf_map *map, void *inode, void *value, u64 flags)
// 	Description
// 		Get a bpf_local_storage from an *inode*.
//
// 		Logically, it could be thought of as getting the value from
// 		a *map* with *inode* as the **key**.  From this
// 		perspective,  the usage is not much different from
// 		**bpf_map_lookup_elem**\ (*map*, **&**\ *inode*) except this
// 		helper enforces the key must be an inode and the map must also
// 		be a **BPF_MAP_TYPE_INODE_STORAGE**.
//
// 		Underneath, the value is stored locally at *inode* instead of
// 		the *map*.  The *map* is used as the bpf-local-storage
// 		"type". The bpf-local-storage "type" (i.e. the *map*) is
// 		searched against all bpf_local_storage residing at *inode*.
//
// 		An optional *flags* (**BPF_LOCAL_STORAGE_GET_F_CREATE**) can be
// 		used such that a new bpf_local_storage will be
// 		created if one does not exist.  *value* can be used
// 		together with **BPF_LOCAL_STORAGE_GET_F_CREATE** to specify
// 		the initial value of a bpf_local_storage.  If *value* is
// 		**NULL**, the new bpf_local_storage will be zero initialized.
// 	Return
// 		A bpf_local_storage pointer is returned on success.
//
// 		**NULL** if not found or there was an error in adding
// 		a new bpf_local_storage.
//
// int bpf_inode_storage_delete(struct bpf_map *map, void *inode)
// 	Description
// 		Delete a bpf_local_storage from an *inode*.
// 	Return
// 		0 on success.
//
// 		**-ENOENT** if the bpf_local_storage cannot be found.
//
// long bpf_d_path(const struct path *path, char *buf, u32 sz)
// 	Description
// 		Return full path for given **struct path** object, which
// 		needs to be the kernel BTF *path* object. The path is
// 		returned in the provided buffer *buf* of size *sz* and
// 		is zero terminated.
//
// 	Return
// 		On success, the strictly positive length of the string,
// 		including the trailing NUL character. On error, a negative
// 		value.
//
// long bpf_copy_from_user(void *dst, u32 size, const void *user_ptr)
// 	Description
// 		Read *size* bytes from user space address *user_ptr* and store
// 		the data in *dst*. This is a wrapper of **copy_from_user**\ ().
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_snprintf_btf(char *str, u32 str_size, struct btf_ptr *ptr, u32 btf_ptr_size, u64 flags)
// 	Description
// 		Use BTF to store a string representation of *ptr*->ptr in *str*,
// 		using *ptr*->type_id.  This value should specify the type
// 		that *ptr*->ptr points to. LLVM __builtin_btf_type_id(type, 1)
// 		can be used to look up vmlinux BTF type ids. Traversing the
// 		data structure using BTF, the type information and values are
// 		stored in the first *str_size* - 1 bytes of *str*.  Safe copy of
// 		the pointer data is carried out to avoid kernel crashes during
// 		operation.  Smaller types can use string space on the stack;
// 		larger programs can use map data to store the string
// 		representation.
//
// 		The string can be subsequently shared with userspace via
// 		bpf_perf_event_output() or ring buffer interfaces.
// 		bpf_trace_printk() is to be avoided as it places too small
// 		a limit on string size to be useful.
//
// 		*flags* is a combination of
//
// 		**BTF_F_COMPACT**
// 			no formatting around type information
// 		**BTF_F_NONAME**
// 			no struct/union member names/types
// 		**BTF_F_PTR_RAW**
// 			show raw (unobfuscated) pointer values;
// 			equivalent to printk specifier %px.
// 		**BTF_F_ZERO**
// 			show zero-valued struct/union members; they
// 			are not displayed by default
//
// 	Return
// 		The number of bytes that were written (or would have been
// 		written if output had to be truncated due to string size),
// 		or a negative error in cases of failure.
//
// long bpf_seq_printf_btf(struct seq_file *m, struct btf_ptr *ptr, u32 ptr_size, u64 flags)
// 	Description
// 		Use BTF to write to seq_write a string representation of
// 		*ptr*->ptr, using *ptr*->type_id as per bpf_snprintf_btf().
// 		*flags* are identical to those used for bpf_snprintf_btf.
// 	Return
// 		0 on success or a negative error in case of failure.
//
// u64 bpf_skb_cgroup_classid(struct sk_buff *skb)
// 	Description
// 		See **bpf_get_cgroup_classid**\ () for the main description.
// 		This helper differs from **bpf_get_cgroup_classid**\ () in that
// 		the cgroup v1 net_cls class is retrieved only from the *skb*'s
// 		associated socket instead of the current process.
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// long bpf_redirect_neigh(u32 ifindex, struct bpf_redir_neigh *params, int plen, u64 flags)
// 	Description
// 		Redirect the packet to another net device of index *ifindex*
// 		and fill in L2 addresses from neighboring subsystem. This helper
// 		is somewhat similar to **bpf_redirect**\ (), except that it
// 		populates L2 addresses as well, meaning, internally, the helper
// 		relies on the neighbor lookup for the L2 address of the nexthop.
//
// 		The helper will perform a FIB lookup based on the skb's
// 		networking header to get the address of the next hop, unless
// 		this is supplied by the caller in the *params* argument. The
// 		*plen* argument indicates the len of *params* and should be set
// 		to 0 if *params* is NULL.
//
// 		The *flags* argument is reserved and must be 0. The helper is
// 		currently only supported for tc BPF program types, and enabled
// 		for IPv4 and IPv6 protocols.
// 	Return
// 		The helper returns **TC_ACT_REDIRECT** on success or
// 		**TC_ACT_SHOT** on error.
//
// void *bpf_per_cpu_ptr(const void *percpu_ptr, u32 cpu)
//     Description
//             Take a pointer to a percpu ksym, *percpu_ptr*, and return a
//             pointer to the percpu kernel variable on *cpu*. A ksym is an
//             extern variable decorated with '__ksym'. For ksym, there is a
//             global var (either static or global) defined of the same name
//             in the kernel. The ksym is percpu if the global var is percpu.
//             The returned pointer points to the global percpu var on *cpu*.
//
//             bpf_per_cpu_ptr() has the same semantic as per_cpu_ptr() in the
//             kernel, except that bpf_per_cpu_ptr() may return NULL. This
//             happens if *cpu* is larger than nr_cpu_ids. The caller of
//             bpf_per_cpu_ptr() must check the returned value.
//     Return
//             A pointer pointing to the kernel percpu variable on *cpu*, or
//             NULL, if *cpu* is invalid.
//
// void *bpf_this_cpu_ptr(const void *percpu_ptr)
// 	Description
// 		Take a pointer to a percpu ksym, *percpu_ptr*, and return a
// 		pointer to the percpu kernel variable on this cpu. See the
// 		description of 'ksym' in **bpf_per_cpu_ptr**\ ().
//
// 		bpf_this_cpu_ptr() has the same semantic as this_cpu_ptr() in
// 		the kernel. Different from **bpf_per_cpu_ptr**\ (), it would
// 		never return NULL.
// 	Return
// 		A pointer pointing to the kernel percpu variable on this cpu.
//
// long bpf_redirect_peer(u32 ifindex, u64 flags)
// 	Description
// 		Redirect the packet to another net device of index *ifindex*.
// 		This helper is somewhat similar to **bpf_redirect**\ (), except
// 		that the redirection happens to the *ifindex*' peer device. If
// 		*flags* is 0, the netns switch takes place from ingress to
// 		ingress without going through the CPU's backlog queue. If the
// 		**BPF_F_EGRESS** flag is provided then redirection happens in
// 		the egress direction of the peer device.
//
// 		*skb*\ **->mark** and *skb*\ **->tstamp** are not cleared during
// 		the netns switch.
//
// 		If the *flags* argument is 0, the helper is currently only
// 		supported for tc BPF program types at the ingress hook and for
// 		veth and netkit target device types. The peer device must reside
// 		in a different network namespace.
// 	Return
// 		The helper returns **TC_ACT_REDIRECT** on success or
// 		**TC_ACT_SHOT** on error.
//
// void *bpf_task_storage_get(struct bpf_map *map, struct task_struct *task, void *value, u64 flags)
// 	Description
// 		Get a bpf_local_storage from the *task*.
//
// 		Logically, it could be thought of as getting the value from
// 		a *map* with *task* as the **key**.  From this
// 		perspective,  the usage is not much different from
// 		**bpf_map_lookup_elem**\ (*map*, **&**\ *task*) except this
// 		helper enforces the key must be a task_struct and the map must also
// 		be a **BPF_MAP_TYPE_TASK_STORAGE**.
//
// 		Underneath, the value is stored locally at *task* instead of
// 		the *map*.  The *map* is used as the bpf-local-storage
// 		"type". The bpf-local-storage "type" (i.e. the *map*) is
// 		searched against all bpf_local_storage residing at *task*.
//
// 		An optional *flags* (**BPF_LOCAL_STORAGE_GET_F_CREATE**) can be
// 		used such that a new bpf_local_storage will be
// 		created if one does not exist.  *value* can be used
// 		together with **BPF_LOCAL_STORAGE_GET_F_CREATE** to specify
// 		the initial value of a bpf_local_storage.  If *value* is
// 		**NULL**, the new bpf_local_storage will be zero initialized.
// 	Return
// 		A bpf_local_storage pointer is returned on success.
//
// 		**NULL** if not found or there was an error in adding
// 		a new bpf_local_storage.
//
// long bpf_task_storage_delete(struct bpf_map *map, struct task_struct *task)
// 	Description
// 		Delete a bpf_local_storage from a *task*.
// 	Return
// 		0 on success.
//
// 		**-ENOENT** if the bpf_local_storage cannot be found.
//
// struct task_struct *bpf_get_current_task_btf(void)
// 	Description
// 		Return a BTF pointer to the "current" task.
// 		This pointer can also be used in helpers that accept an
// 		*ARG_PTR_TO_BTF_ID* of type *task_struct*.
// 	Return
// 		Pointer to the current task.
//
// long bpf_bprm_opts_set(struct linux_binprm *bprm, u64 flags)
// 	Description
// 		Set or clear certain options on *bprm*:
//
// 		**BPF_F_BPRM_SECUREEXEC** Set the secureexec bit
// 		which sets the **AT_SECURE** auxv for glibc. The bit
// 		is cleared if the flag is not specified.
// 	Return
// 		**-EINVAL** if invalid *flags* are passed, zero otherwise.
//
// u64 bpf_ktime_get_coarse_ns(void)
// 	Description
// 		Return a coarse-grained version of the time elapsed since
// 		system boot, in nanoseconds. Does not include time the system
// 		was suspended.
//
// 		See: **clock_gettime**\ (**CLOCK_MONOTONIC_COARSE**)
// 	Return
// 		Current *ktime*.
//
// long bpf_ima_inode_hash(struct inode *inode, void *dst, u32 size)
// 	Description
// 		Returns the stored IMA hash of the *inode* (if it's available).
// 		If the hash is larger than *size*, then only *size*
// 		bytes will be copied to *dst*
// 	Return
// 		The **hash_algo** is returned on success,
// 		**-EOPNOTSUPP** if IMA is disabled or **-EINVAL** if
// 		invalid arguments are passed.
//
// struct socket *bpf_sock_from_file(struct file *file)
// 	Description
// 		If the given file represents a socket, returns the associated
// 		socket.
// 	Return
// 		A pointer to a struct socket on success or NULL if the file is
// 		not a socket.
//
// long bpf_check_mtu(void *ctx, u32 ifindex, u32 *mtu_len, s32 len_diff, u64 flags)
// 	Description
// 		Check packet size against exceeding MTU of net device (based
// 		on *ifindex*).  This helper will likely be used in combination
// 		with helpers that adjust/change the packet size.
//
// 		The argument *len_diff* can be used for querying with a planned
// 		size change. This allows to check MTU prior to changing packet
// 		ctx. Providing a *len_diff* adjustment that is larger than the
// 		actual packet size (resulting in negative packet size) will in
// 		principle not exceed the MTU, which is why it is not considered
// 		a failure.  Other BPF helpers are needed for performing the
// 		planned size change; therefore the responsibility for catching
// 		a negative packet size belongs in those helpers.
//
// 		Specifying *ifindex* zero means the MTU check is performed
// 		against the current net device.  This is practical if this isn't
// 		used prior to redirect.
//
// 		On input *mtu_len* must be a valid pointer, else verifier will
// 		reject BPF program.  If the value *mtu_len* is initialized to
// 		zero then the ctx packet size is use.  When value *mtu_len* is
// 		provided as input this specify the L3 length that the MTU check
// 		is done against. Remember XDP and TC length operate at L2, but
// 		this value is L3 as this correlate to MTU and IP-header tot_len
// 		values which are L3 (similar behavior as bpf_fib_lookup).
//
// 		The Linux kernel route table can configure MTUs on a more
// 		specific per route level, which is not provided by this helper.
// 		For route level MTU checks use the **bpf_fib_lookup**\ ()
// 		helper.
//
// 		*ctx* is either **struct xdp_md** for XDP programs or
// 		**struct sk_buff** for tc cls_act programs.
//
// 		The *flags* argument can be a combination of one or more of the
// 		following values:
//
// 		**BPF_MTU_CHK_SEGS**
// 			This flag will only works for *ctx* **struct sk_buff**.
// 			If packet context contains extra packet segment buffers
// 			(often knows as GSO skb), then MTU check is harder to
// 			check at this point, because in transmit path it is
// 			possible for the skb packet to get re-segmented
// 			(depending on net device features).  This could still be
// 			a MTU violation, so this flag enables performing MTU
// 			check against segments, with a different violation
// 			return code to tell it apart. Check cannot use len_diff.
//
// 		On return *mtu_len* pointer contains the MTU value of the net
// 		device.  Remember the net device configured MTU is the L3 size,
// 		which is returned here and XDP and TC length operate at L2.
// 		Helper take this into account for you, but remember when using
// 		MTU value in your BPF-code.
//
// 	Return
// 		* 0 on success, and populate MTU value in *mtu_len* pointer.
//
// 		* < 0 if any input argument is invalid (*mtu_len* not updated)
//
// 		MTU violations return positive values, but also populate MTU
// 		value in *mtu_len* pointer, as this can be needed for
// 		implementing PMTU handing:
//
// 		* **BPF_MTU_CHK_RET_FRAG_NEEDED**
// 		* **BPF_MTU_CHK_RET_SEGS_TOOBIG**
//
// long bpf_for_each_map_elem(struct bpf_map *map, void *callback_fn, void *callback_ctx, u64 flags)
// 	Description
// 		For each element in **map**, call **callback_fn** function with
// 		**map**, **callback_ctx** and other map-specific parameters.
// 		The **callback_fn** should be a static function and
// 		the **callback_ctx** should be a pointer to the stack.
// 		The **flags** is used to control certain aspects of the helper.
// 		Currently, the **flags** must be 0.
//
// 		The following are a list of supported map types and their
// 		respective expected callback signatures:
//
// 		BPF_MAP_TYPE_HASH, BPF_MAP_TYPE_PERCPU_HASH,
// 		BPF_MAP_TYPE_LRU_HASH, BPF_MAP_TYPE_LRU_PERCPU_HASH,
// 		BPF_MAP_TYPE_ARRAY, BPF_MAP_TYPE_PERCPU_ARRAY
//
// 		long (\*callback_fn)(struct bpf_map \*map, const void \*key, void \*value, void \*ctx);
//
// 		For per_cpu maps, the map_value is the value on the cpu where the
// 		bpf_prog is running.
//
// 		If **callback_fn** return 0, the helper will continue to the next
// 		element. If return value is 1, the helper will skip the rest of
// 		elements and return. Other return values are not used now.
//
// 	Return
// 		The number of traversed map elements for success, **-EINVAL** for
// 		invalid **flags**.
//
// long bpf_snprintf(char *str, u32 str_size, const char *fmt, u64 *data, u32 data_len)
// 	Description
// 		Outputs a string into the **str** buffer of size **str_size**
// 		based on a format string stored in a read-only map pointed by
// 		**fmt**.
//
// 		Each format specifier in **fmt** corresponds to one u64 element
// 		in the **data** array. For strings and pointers where pointees
// 		are accessed, only the pointer values are stored in the *data*
// 		array. The *data_len* is the size of *data* in bytes - must be
// 		a multiple of 8.
//
// 		Formats **%s** and **%p{i,I}{4,6}** require to read kernel
// 		memory. Reading kernel memory may fail due to either invalid
// 		address or valid address but requiring a major memory fault. If
// 		reading kernel memory fails, the string for **%s** will be an
// 		empty string, and the ip address for **%p{i,I}{4,6}** will be 0.
// 		Not returning error to bpf program is consistent with what
// 		**bpf_trace_printk**\ () does for now.
//
// 	Return
// 		The strictly positive length of the formatted string, including
// 		the trailing zero character. If the return value is greater than
// 		**str_size**, **str** contains a truncated string, guaranteed to
// 		be zero-terminated except when **str_size** is 0.
//
// 		Or **-EBUSY** if the per-CPU memory copy buffer is busy.
//
// long bpf_sys_bpf(u32 cmd, void *attr, u32 attr_size)
// 	Description
// 		Execute bpf syscall with given arguments.
// 	Return
// 		A syscall result.
//
// long bpf_btf_find_by_name_kind(char *name, int name_sz, u32 kind, int flags)
// 	Description
// 		Find BTF type with given name and kind in vmlinux BTF or in module's BTFs.
// 	Return
// 		Returns btf_id and btf_obj_fd in lower and upper 32 bits.
//
// long bpf_sys_close(u32 fd)
// 	Description
// 		Execute close syscall for given FD.
// 	Return
// 		A syscall result.
//
// long bpf_timer_init(struct bpf_timer *timer, struct bpf_map *map, u64 flags)
// 	Description
// 		Initialize the timer.
// 		First 4 bits of *flags* specify clockid.
// 		Only CLOCK_MONOTONIC, CLOCK_REALTIME, CLOCK_BOOTTIME are allowed.
// 		All other bits of *flags* are reserved.
// 		The verifier will reject the program if *timer* is not from
// 		the same *map*.
// 	Return
// 		0 on success.
// 		**-EBUSY** if *timer* is already initialized.
// 		**-EINVAL** if invalid *flags* are passed.
// 		**-EPERM** if *timer* is in a map that doesn't have any user references.
// 		The user space should either hold a file descriptor to a map with timers
// 		or pin such map in bpffs. When map is unpinned or file descriptor is
// 		closed all timers in the map will be cancelled and freed.
//
// long bpf_timer_set_callback(struct bpf_timer *timer, void *callback_fn)
// 	Description
// 		Configure the timer to call *callback_fn* static function.
// 	Return
// 		0 on success.
// 		**-EINVAL** if *timer* was not initialized with bpf_timer_init() earlier.
// 		**-EPERM** if *timer* is in a map that doesn't have any user references.
// 		The user space should either hold a file descriptor to a map with timers
// 		or pin such map in bpffs. When map is unpinned or file descriptor is
// 		closed all timers in the map will be cancelled and freed.
//
// long bpf_timer_start(struct bpf_timer *timer, u64 nsecs, u64 flags)
// 	Description
// 		Set timer expiration N nanoseconds from the current time. The
// 		configured callback will be invoked in soft irq context on some cpu
// 		and will not repeat unless another bpf_timer_start() is made.
// 		In such case the next invocation can migrate to a different cpu.
// 		Since struct bpf_timer is a field inside map element the map
// 		owns the timer. The bpf_timer_set_callback() will increment refcnt
// 		of BPF program to make sure that callback_fn code stays valid.
// 		When user space reference to a map reaches zero all timers
// 		in a map are cancelled and corresponding program's refcnts are
// 		decremented. This is done to make sure that Ctrl-C of a user
// 		process doesn't leave any timers running. If map is pinned in
// 		bpffs the callback_fn can re-arm itself indefinitely.
// 		bpf_map_update/delete_elem() helpers and user space sys_bpf commands
// 		cancel and free the timer in the given map element.
// 		The map can contain timers that invoke callback_fn-s from different
// 		programs. The same callback_fn can serve different timers from
// 		different maps if key/value layout matches across maps.
// 		Every bpf_timer_set_callback() can have different callback_fn.
//
// 		*flags* can be one of:
//
// 		**BPF_F_TIMER_ABS**
// 			Start the timer in absolute expire value instead of the
// 			default relative one.
// 		**BPF_F_TIMER_CPU_PIN**
// 			Timer will be pinned to the CPU of the caller.
//
// 	Return
// 		0 on success.
// 		**-EINVAL** if *timer* was not initialized with bpf_timer_init() earlier
// 		or invalid *flags* are passed.
//
// long bpf_timer_cancel(struct bpf_timer *timer)
// 	Description
// 		Cancel the timer and wait for callback_fn to finish if it was running.
// 	Return
// 		0 if the timer was not active.
// 		1 if the timer was active.
// 		**-EINVAL** if *timer* was not initialized with bpf_timer_init() earlier.
// 		**-EDEADLK** if callback_fn tried to call bpf_timer_cancel() on its
// 		own timer which would have led to a deadlock otherwise.
//
// u64 bpf_get_func_ip(void *ctx)
// 	Description
// 		Get address of the traced function (for tracing and kprobe programs).
//
// 		When called for kprobe program attached as uprobe it returns
// 		probe address for both entry and return uprobe.
//
// 	Return
// 		Address of the traced function for kprobe.
// 		0 for kprobes placed within the function (not at the entry).
// 		Address of the probe for uprobe and return uprobe.
//
// u64 bpf_get_attach_cookie(void *ctx)
// 	Description
// 		Get bpf_cookie value provided (optionally) during the program
// 		attachment. It might be different for each individual
// 		attachment, even if BPF program itself is the same.
// 		Expects BPF program context *ctx* as a first argument.
//
// 		Supported for the following program types:
// 			- kprobe/uprobe;
// 			- tracepoint;
// 			- perf_event.
// 	Return
// 		Value specified by user at BPF link creation/attachment time
// 		or 0, if it was not specified.
//
// long bpf_task_pt_regs(struct task_struct *task)
// 	Description
// 		Get the struct pt_regs associated with **task**.
// 	Return
// 		A pointer to struct pt_regs.
//
// long bpf_get_branch_snapshot(void *entries, u32 size, u64 flags)
// 	Description
// 		Get branch trace from hardware engines like Intel LBR. The
// 		hardware engine is stopped shortly after the helper is
// 		called. Therefore, the user need to filter branch entries
// 		based on the actual use case. To capture branch trace
// 		before the trigger point of the BPF program, the helper
// 		should be called at the beginning of the BPF program.
//
// 		The data is stored as struct perf_branch_entry into output
// 		buffer *entries*. *size* is the size of *entries* in bytes.
// 		*flags* is reserved for now and must be zero.
//
// 	Return
// 		On success, number of bytes written to *buf*. On error, a
// 		negative value.
//
// 		**-EINVAL** if *flags* is not zero.
//
// 		**-ENOENT** if architecture does not support branch records.
//
// long bpf_trace_vprintk(const char *fmt, u32 fmt_size, const void *data, u32 data_len)
// 	Description
// 		Behaves like **bpf_trace_printk**\ () helper, but takes an array of u64
// 		to format and can handle more format args as a result.
//
// 		Arguments are to be used as in **bpf_seq_printf**\ () helper.
// 	Return
// 		The number of bytes written to the buffer, or a negative error
// 		in case of failure.
//
// struct unix_sock *bpf_skc_to_unix_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *unix_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// long bpf_kallsyms_lookup_name(const char *name, int name_sz, int flags, u64 *res)
// 	Description
// 		Get the address of a kernel symbol, returned in *res*. *res* is
// 		set to 0 if the symbol is not found.
// 	Return
// 		On success, zero. On error, a negative value.
//
// 		**-EINVAL** if *flags* is not zero.
//
// 		**-EINVAL** if string *name* is not the same size as *name_sz*.
//
// 		**-ENOENT** if symbol is not found.
//
// 		**-EPERM** if caller does not have permission to obtain kernel address.
//
// long bpf_find_vma(struct task_struct *task, u64 addr, void *callback_fn, void *callback_ctx, u64 flags)
// 	Description
// 		Find vma of *task* that contains *addr*, call *callback_fn*
// 		function with *task*, *vma*, and *callback_ctx*.
// 		The *callback_fn* should be a static function and
// 		the *callback_ctx* should be a pointer to the stack.
// 		The *flags* is used to control certain aspects of the helper.
// 		Currently, the *flags* must be 0.
//
// 		The expected callback signature is
//
// 		long (\*callback_fn)(struct task_struct \*task, struct vm_area_struct \*vma, void \*callback_ctx);
//
// 	Return
// 		0 on success.
// 		**-ENOENT** if *task->mm* is NULL, or no vma contains *addr*.
// 		**-EBUSY** if failed to try lock mmap_lock.
// 		**-EINVAL** for invalid **flags**.
//
// long bpf_loop(u32 nr_loops, void *callback_fn, void *callback_ctx, u64 flags)
// 	Description
// 		For **nr_loops**, call **callback_fn** function
// 		with **callback_ctx** as the context parameter.
// 		The **callback_fn** should be a static function and
// 		the **callback_ctx** should be a pointer to the stack.
// 		The **flags** is used to control certain aspects of the helper.
// 		Currently, the **flags** must be 0. Currently, nr_loops is
// 		limited to 1 << 23 (~8 million) loops.
//
// 		long (\*callback_fn)(u64 index, void \*ctx);
//
// 		where **index** is the current index in the loop. The index
// 		is zero-indexed.
//
// 		If **callback_fn** returns 0, the helper will continue to the next
// 		loop. If return value is 1, the helper will skip the rest of
// 		the loops and return. Other return values are not used now,
// 		and will be rejected by the verifier.
//
// 	Return
// 		The number of loops performed, **-EINVAL** for invalid **flags**,
// 		**-E2BIG** if **nr_loops** exceeds the maximum number of loops.
//
// long bpf_strncmp(const char *s1, u32 s1_sz, const char *s2)
// 	Description
// 		Do strncmp() between **s1** and **s2**. **s1** doesn't need
// 		to be null-terminated and **s1_sz** is the maximum storage
// 		size of **s1**. **s2** must be a read-only string.
// 	Return
// 		An integer less than, equal to, or greater than zero
// 		if the first **s1_sz** bytes of **s1** is found to be
// 		less than, to match, or be greater than **s2**.
//
// long bpf_get_func_arg(void *ctx, u32 n, u64 *value)
// 	Description
// 		Get **n**-th argument register (zero based) of the traced function (for tracing programs)
// 		returned in **value**.
//
// 	Return
// 		0 on success.
// 		**-EINVAL** if n >= argument register count of traced function.
//
// long bpf_get_func_ret(void *ctx, u64 *value)
// 	Description
// 		Get return value of the traced function (for tracing programs)
// 		in **value**.
//
// 	Return
// 		0 on success.
// 		**-EOPNOTSUPP** for tracing programs other than BPF_TRACE_FEXIT or BPF_MODIFY_RETURN.
//
// long bpf_get_func_arg_cnt(void *ctx)
// 	Description
// 		Get number of registers of the traced function (for tracing programs) where
// 		function arguments are stored in these registers.
//
// 	Return
// 		The number of argument registers of the traced function.
//
// int bpf_get_retval(void)
// 	Description
// 		Get the BPF program's return value that will be returned to the upper layers.
//
// 		This helper is currently supported by cgroup programs and only by the hooks
// 		where BPF program's return value is returned to the userspace via errno.
// 	Return
// 		The BPF program's return value.
//
// int bpf_set_retval(int retval)
// 	Description
// 		Set the BPF program's return value that will be returned to the upper layers.
//
// 		This helper is currently supported by cgroup programs and only by the hooks
// 		where BPF program's return value is returned to the userspace via errno.
//
// 		Note that there is the following corner case where the program exports an error
// 		via bpf_set_retval but signals success via 'return 1':
//
// 			bpf_set_retval(-EPERM);
// 			return 1;
//
// 		In this case, the BPF program's return value will use helper's -EPERM. This
// 		still holds true for cgroup/bind{4,6} which supports extra 'return 3' success case.
//
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u64 bpf_xdp_get_buff_len(struct xdp_buff *xdp_md)
// 	Description
// 		Get the total size of a given xdp buff (linear and paged area)
// 	Return
// 		The total size of a given xdp buffer.
//
// long bpf_xdp_load_bytes(struct xdp_buff *xdp_md, u32 offset, void *buf, u32 len)
// 	Description
// 		This helper is provided as an easy way to load data from a
// 		xdp buffer. It can be used to load *len* bytes from *offset* from
// 		the frame associated to *xdp_md*, into the buffer pointed by
// 		*buf*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_xdp_store_bytes(struct xdp_buff *xdp_md, u32 offset, void *buf, u32 len)
// 	Description
// 		Store *len* bytes from buffer *buf* into the frame
// 		associated to *xdp_md*, at *offset*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_copy_from_user_task(void *dst, u32 size, const void *user_ptr, struct task_struct *tsk, u64 flags)
// 	Description
// 		Read *size* bytes from user space address *user_ptr* in *tsk*'s
// 		address space, and stores the data in *dst*. *flags* is not
// 		used yet and is provided for future extensibility. This helper
// 		can only be used by sleepable programs.
// 	Return
// 		0 on success, or a negative error in case of failure. On error
// 		*dst* buffer is zeroed out.
//
// long bpf_skb_set_tstamp(struct sk_buff *skb, u64 tstamp, u32 tstamp_type)
// 	Description
// 		Change the __sk_buff->tstamp_type to *tstamp_type*
// 		and set *tstamp* to the __sk_buff->tstamp together.
//
// 		If there is no need to change the __sk_buff->tstamp_type,
// 		the tstamp value can be directly written to __sk_buff->tstamp
// 		instead.
//
// 		BPF_SKB_TSTAMP_DELIVERY_MONO is the only tstamp that
// 		will be kept during bpf_redirect_*().  A non zero
// 		*tstamp* must be used with the BPF_SKB_TSTAMP_DELIVERY_MONO
// 		*tstamp_type*.
//
// 		A BPF_SKB_TSTAMP_UNSPEC *tstamp_type* can only be used
// 		with a zero *tstamp*.
//
// 		Only IPv4 and IPv6 skb->protocol are supported.
//
// 		This function is most useful when it needs to set a
// 		mono delivery time to __sk_buff->tstamp and then
// 		bpf_redirect_*() to the egress of an iface.  For example,
// 		changing the (rcv) timestamp in __sk_buff->tstamp at
// 		ingress to a mono delivery time and then bpf_redirect_*()
// 		to sch_fq@phy-dev.
// 	Return
// 		0 on success.
// 		**-EINVAL** for invalid input
// 		**-EOPNOTSUPP** for unsupported protocol
//
// long bpf_ima_file_hash(struct file *file, void *dst, u32 size)
// 	Description
// 		Returns a calculated IMA hash of the *file*.
// 		If the hash is larger than *size*, then only *size*
// 		bytes will be copied to *dst*
// 	Return
// 		The **hash_algo** is returned on success,
// 		**-EOPNOTSUPP** if the hash calculation failed or **-EINVAL** if
// 		invalid arguments are passed.
//
// void *bpf_kptr_xchg(void *dst, void *ptr)
// 	Description
// 		Exchange kptr at pointer *dst* with *ptr*, and return the old value.
// 		*dst* can be map value or local kptr. *ptr* can be NULL, otherwise
// 		it must be a referenced pointer which will be released when this helper
// 		is called.
// 	Return
// 		The old value of kptr (which can be NULL). The returned pointer
// 		if not NULL, is a reference which must be released using its
// 		corresponding release function, or moved into a BPF map before
// 		program exit.
//
// void *bpf_map_lookup_percpu_elem(struct bpf_map *map, const void *key, u32 cpu)
// 	Description
// 		Perform a lookup in *percpu map* for an entry associated to
// 		*key* on *cpu*.
// 	Return
// 		Map value associated to *key* on *cpu*, or **NULL** if no entry
// 		was found or *cpu* is invalid.
//
// struct mptcp_sock *bpf_skc_to_mptcp_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *mptcp_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// long bpf_dynptr_from_mem(void *data, u64 size, u64 flags, struct bpf_dynptr *ptr)
// 	Description
// 		Get a dynptr to local memory *data*.
//
// 		*data* must be a ptr to a map value.
// 		The maximum *size* supported is DYNPTR_MAX_SIZE.
// 		*flags* is currently unused.
// 	Return
// 		0 on success, -E2BIG if the size exceeds DYNPTR_MAX_SIZE,
// 		-EINVAL if flags is not 0.
//
// long bpf_ringbuf_reserve_dynptr(void *ringbuf, u32 size, u64 flags, struct bpf_dynptr *ptr)
// 	Description
// 		Reserve *size* bytes of payload in a ring buffer *ringbuf*
// 		through the dynptr interface. *flags* must be 0.
//
// 		Please note that a corresponding bpf_ringbuf_submit_dynptr or
// 		bpf_ringbuf_discard_dynptr must be called on *ptr*, even if the
// 		reservation fails. This is enforced by the verifier.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// void bpf_ringbuf_submit_dynptr(struct bpf_dynptr *ptr, u64 flags)
// 	Description
// 		Submit reserved ring buffer sample, pointed to by *data*,
// 		through the dynptr interface. This is a no-op if the dynptr is
// 		invalid/null.
//
// 		For more information on *flags*, please see
// 		'bpf_ringbuf_submit'.
// 	Return
// 		Nothing. Always succeeds.
//
// void bpf_ringbuf_discard_dynptr(struct bpf_dynptr *ptr, u64 flags)
// 	Description
// 		Discard reserved ring buffer sample through the dynptr
// 		interface. This is a no-op if the dynptr is invalid/null.
//
// 		For more information on *flags*, please see
// 		'bpf_ringbuf_discard'.
// 	Return
// 		Nothing. Always succeeds.
//
// long bpf_dynptr_read(void *dst, u64 len, const struct bpf_dynptr *src, u64 offset, u64 flags)
// 	Description
// 		Read *len* bytes from *src* into *dst*, starting from *offset*
// 		into *src*.
// 		*flags* is currently unused.
// 	Return
// 		0 on success, -E2BIG if *offset* + *len* exceeds the length
// 		of *src*'s data, -EINVAL if *src* is an invalid dynptr or if
// 		*flags* is not 0.
//
// long bpf_dynptr_write(const struct bpf_dynptr *dst, u64 offset, void *src, u64 len, u64 flags)
// 	Description
// 		Write *len* bytes from *src* into *dst*, starting from *offset*
// 		into *dst*.
//
// 		*flags* must be 0 except for skb-type dynptrs.
//
// 		For skb-type dynptrs:
// 		    *  All data slices of the dynptr are automatically
// 		       invalidated after **bpf_dynptr_write**\ (). This is
// 		       because writing may pull the skb and change the
// 		       underlying packet buffer.
//
// 		    *  For *flags*, please see the flags accepted by
// 		       **bpf_skb_store_bytes**\ ().
// 	Return
// 		0 on success, -E2BIG if *offset* + *len* exceeds the length
// 		of *dst*'s data, -EINVAL if *dst* is an invalid dynptr or if *dst*
// 		is a read-only dynptr or if *flags* is not correct. For skb-type dynptrs,
// 		other errors correspond to errors returned by **bpf_skb_store_bytes**\ ().
//
// void *bpf_dynptr_data(const struct bpf_dynptr *ptr, u64 offset, u64 len)
// 	Description
// 		Get a pointer to the underlying dynptr data.
//
// 		*len* must be a statically known value. The returned data slice
// 		is invalidated whenever the dynptr is invalidated.
//
// 		skb and xdp type dynptrs may not use bpf_dynptr_data. They should
// 		instead use bpf_dynptr_slice and bpf_dynptr_slice_rdwr.
// 	Return
// 		Pointer to the underlying dynptr data, NULL if the dynptr is
// 		read-only, if the dynptr is invalid, or if the offset and length
// 		is out of bounds.
//
// s64 bpf_tcp_raw_gen_syncookie_ipv4(struct iphdr *iph, struct tcphdr *th, u32 th_len)
// 	Description
// 		Try to issue a SYN cookie for the packet with corresponding
// 		IPv4/TCP headers, *iph* and *th*, without depending on a
// 		listening socket.
//
// 		*iph* points to the IPv4 header.
//
// 		*th* points to the start of the TCP header, while *th_len*
// 		contains the length of the TCP header (at least
// 		**sizeof**\ (**struct tcphdr**)).
// 	Return
// 		On success, lower 32 bits hold the generated SYN cookie in
// 		followed by 16 bits which hold the MSS value for that cookie,
// 		and the top 16 bits are unused.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EINVAL** if *th_len* is invalid.
//
// s64 bpf_tcp_raw_gen_syncookie_ipv6(struct ipv6hdr *iph, struct tcphdr *th, u32 th_len)
// 	Description
// 		Try to issue a SYN cookie for the packet with corresponding
// 		IPv6/TCP headers, *iph* and *th*, without depending on a
// 		listening socket.
//
// 		*iph* points to the IPv6 header.
//
// 		*th* points to the start of the TCP header, while *th_len*
// 		contains the length of the TCP header (at least
// 		**sizeof**\ (**struct tcphdr**)).
// 	Return
// 		On success, lower 32 bits hold the generated SYN cookie in
// 		followed by 16 bits which hold the MSS value for that cookie,
// 		and the top 16 bits are unused.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EINVAL** if *th_len* is invalid.
//
// 		**-EPROTONOSUPPORT** if CONFIG_IPV6 is not builtin.
//
// long bpf_tcp_raw_check_syncookie_ipv4(struct iphdr *iph, struct tcphdr *th)
// 	Description
// 		Check whether *iph* and *th* contain a valid SYN cookie ACK
// 		without depending on a listening socket.
//
// 		*iph* points to the IPv4 header.
//
// 		*th* points to the TCP header.
// 	Return
// 		0 if *iph* and *th* are a valid SYN cookie ACK.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EACCES** if the SYN cookie is not valid.
//
// long bpf_tcp_raw_check_syncookie_ipv6(struct ipv6hdr *iph, struct tcphdr *th)
// 	Description
// 		Check whether *iph* and *th* contain a valid SYN cookie ACK
// 		without depending on a listening socket.
//
// 		*iph* points to the IPv6 header.
//
// 		*th* points to the TCP header.
// 	Return
// 		0 if *iph* and *th* are a valid SYN cookie ACK.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EACCES** if the SYN cookie is not valid.
//
// 		**-EPROTONOSUPPORT** if CONFIG_IPV6 is not builtin.
//
// u64 bpf_ktime_get_tai_ns(void)
// 	Description
// 		A nonsettable system-wide clock derived from wall-clock time but
// 		ignoring leap seconds.  This clock does not experience
// 		discontinuities and backwards jumps caused by NTP inserting leap
// 		seconds as CLOCK_REALTIME does.
//
// 		See: **clock_gettime**\ (**CLOCK_TAI**)
// 	Return
// 		Current *ktime*.
//
// long bpf_user_ringbuf_drain(struct bpf_map *map, void *callback_fn, void *ctx, u64 flags)
// 	Description
// 		Drain samples from the specified user ring buffer, and invoke
// 		the provided callback for each such sample:
//
// 		long (\*callback_fn)(const struct bpf_dynptr \*dynptr, void \*ctx);
//
// 		If **callback_fn** returns 0, the helper will continue to try
// 		and drain the next sample, up to a maximum of
// 		BPF_MAX_USER_RINGBUF_SAMPLES samples. If the return value is 1,
// 		the helper will skip the rest of the samples and return. Other
// 		return values are not used now, and will be rejected by the
// 		verifier.
// 	Return
// 		The number of drained samples if no error was encountered while
// 		draining samples, or 0 if no samples were present in the ring
// 		buffer. If a user-space producer was epoll-waiting on this map,
// 		and at least one sample was drained, they will receive an event
// 		notification notifying them of available space in the ring
// 		buffer. If the BPF_RB_NO_WAKEUP flag is passed to this
// 		function, no wakeup notification will be sent. If the
// 		BPF_RB_FORCE_WAKEUP flag is passed, a wakeup notification will
// 		be sent even if no sample was drained.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EBUSY** if the ring buffer is contended, and another calling
// 		context was concurrently draining the ring buffer.
//
// 		**-EINVAL** if user-space is not properly tracking the ring
// 		buffer due to the producer position not being aligned to 8
// 		bytes, a sample not being aligned to 8 bytes, or the producer
// 		position not matching the advertised length of a sample.
//
// 		**-E2BIG** if user-space has tried to publish a sample which is
// 		larger than the size of the ring buffer, or which cannot fit
// 		within a struct bpf_dynptr.
//
// void *bpf_cgrp_storage_get(struct bpf_map *map, struct cgroup *cgroup, void *value, u64 flags)
// 	Description
// 		Get a bpf_local_storage from the *cgroup*.
//
// 		Logically, it could be thought of as getting the value from
// 		a *map* with *cgroup* as the **key**.  From this
// 		perspective,  the usage is not much different from
// 		**bpf_map_lookup_elem**\ (*map*, **&**\ *cgroup*) except this
// 		helper enforces the key must be a cgroup struct and the map must also
// 		be a **BPF_MAP_TYPE_CGRP_STORAGE**.
//
// 		In reality, the local-storage value is embedded directly inside of the
// 		*cgroup* object itself, rather than being located in the
// 		**BPF_MAP_TYPE_CGRP_STORAGE** map. When the local-storage value is
// 		queried for some *map* on a *cgroup* object, the kernel will perform an
// 		O(n) iteration over all of the live local-storage values for that
// 		*cgroup* object until the local-storage value for the *map* is found.
//
// 		An optional *flags* (**BPF_LOCAL_STORAGE_GET_F_CREATE**) can be
// 		used such that a new bpf_local_storage will be
// 		created if one does not exist.  *value* can be used
// 		together with **BPF_LOCAL_STORAGE_GET_F_CREATE** to specify
// 		the initial value of a bpf_local_storage.  If *value* is
// 		**NULL**, the new bpf_local_storage will be zero initialized.
// 	Return
// 		A bpf_local_storage pointer is returned on success.
//
// 		**NULL** if not found or there was an error in adding
// 		a new bpf_local_storage.
//
// long bpf_cgrp_storage_delete(struct bpf_map *map, struct cgroup *cgroup)
// 	Description
// 		Delete a bpf_local_storage from a *cgroup*.
// 	Return
// 		0 on success.
//
// 		**-ENOENT** if the bpf_local_storage cannot be found.
// This helper list is effectively frozen. If you are trying to		 * add a new helper, you should add a kfunc instead which has		 * less stability guarantees. See Documentation/bpf/kfuncs.rst
// Attributes stored in the BTF_INT_ENCODING
// If the struct/union type info kind_flag is set, the
// following two macros are used to access bitfield_size
// and bit_offset from btf_member.offset.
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
// PT_TRACE_* event enable flags
// Max number of base types.
// Max number of all types.
// The longest tracepoint has 12 args.
// See include/trace/bpf_probe.h
//
// Also reuse this macro for maximum number of arguments a BPF function
// or a kfunc can have. Args 1-5 are passed in registers, args 6-12 via
// stack arg slots. The JIT may map some stack arg slots to registers based
// on the native calling convention (e.g., arg 6 to R9 on x86-64).
// Fits in 2048B
// Per-cpu temp buffers used by printf-like helpers to store the bprintf binary
// arguments representation.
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
/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__26 {
    () => {
        (((const { core::mem::size_of::<[u8; 1]>() }) as u64)
                / ((const { core::mem::size_of::<u8>() }) as u64))
            .wrapping_add(__must_be_array__42!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__27 {
    () => {
        ((core::mem::size_of::<[u32; 5]>() as u64)
                / (core::mem::size_of::<u32>() as u64))
            .wrapping_add(__must_be_array__30!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__34 {
    () => {
        ((core::mem::size_of::<[u8; 0]>() as u64) / (core::mem::size_of::<u8>() as u64))
            .wrapping_add(__must_be_array__40!() as u64)
    };
}

const ASYNC_CLOSING_WAIT_NONE: i32 = 65535i32;

const B0: i32 = 0x00000000i32;

const B9600: i32 = 0x0000000di32;

const BITS_PER_LONG: i32 = 64i32;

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

const BRKINT: i32 = 0x002i32;

macro_rules! BUGFLAG_TAINT {
    ($taint:expr) => {
        ($taint) << 8i32
    };
}

const CAP_SYS_ADMIN: i32 = 21i32;

const CBAUD: i32 = 0x0000100fi32;

const CLOCAL: i32 = 0x00000800i32;

const CREAD: i32 = 0x00000080i32;

const CRTSCTS: u32 = 0x80000000u32;

const CS7: i32 = 0x00000020i32;

const CS8: i32 = 0x00000030i32;

macro_rules! C_BAUD {
    ($tty:expr) => {
        _C_FLAG!($tty, 0x0000100fi32)
    };
}

macro_rules! C_CRTSCTS {
    ($tty:expr) => {
        _C_FLAG__2!($tty, 0x80000000u32)
    };
}

macro_rules! C_HUPCL {
    ($tty:expr) => {
        _C_FLAG!($tty, 0x00000400i32)
    };
}

const EBUSY: i32 = 16i32;

const EFAULT: i32 = 14i32;

const EINPROGRESS: i32 = 115i32;

const EINVAL: i32 = 22i32;

const EIO: i32 = 5i32;

const EL3HLT: i32 = 46i32;

const ENODEV: i32 = 19i32;

const ENOENT: i32 = 2i32;

const ENOIOCTLCMD: i32 = 515i32;

const ENOMEM: i32 = 12i32;

const ENOTTY: i32 = 25i32;

const ENXIO: i32 = 6i32;

const EPERM: i32 = 1i32;

const ERESTARTSYS: i32 = 512i32;

macro_rules! GFP_KERNEL {
    () => {
        ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32)
            | BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
            | (BIT!(___GFP_IO_BIT as i32) as u32) | (BIT!(___GFP_FS_BIT as i32) as u32)
    };
}

const HUPCL: i32 = 0x00000400i32;

const HZ: i32 = 1000i32;

const IGNBRK: i32 = 0x001i32;

const IGNPAR: i32 = 0x004i32;

macro_rules! INFOBIT {
    ($bit:expr, $str:expr, $uport:expr, $stat_buf:expr) => {
        if (unsafe { (*$uport).mctrl }) & (($bit) as u32) != 0 {
            unsafe {
                strncat(
                    $stat_buf.as_mut_ptr(),
                    ($str) as *const u8,
                    (core::mem::size_of::<[u8; 32]>() as u64)
                        .wrapping_sub(strlen($stat_buf.as_mut_ptr() as *const u8))
                        .wrapping_sub(2),
                )
            };
        }
    };
}

/// INIT_KFIFO - Initialize a fifo declared by DECLARE_KFIFO
/// @fifo: name of the declared fifo datatype
macro_rules! INIT_KFIFO__2 {
    ($fifo:expr) => {
        let mut __v: *mut ();
        let __tmp: *mut __SlateRecord_tty_port_h_118 = core::ptr::addr_of_mut!($fifo);
        let __kfifo: *mut __kfifo = unsafe {
            core::ptr::addr_of_mut!((*__tmp).__slate_anon_0.kfifo)
        };
        unsafe {
            (*__kfifo).r#in = 0;
            (*__kfifo).out = 0;
            (*__kfifo).mask = (if __is_kfifo_ptr__6!() {
                0u64
            } else {
                ARRAY_SIZE__34!().wrapping_sub(1)
            }) as u32;
            (*__kfifo).esize = core::mem::size_of::<u8>() as u32;
        }
        let __v2: *mut () = (if __is_kfifo_ptr__2!() {
            core::ptr::null_mut::<u8>()
        } else {
            unsafe { (*__tmp).buf.as_mut_ptr() }
        }) as *mut ();
        unsafe {
            (*__kfifo).data = __v2;
        }
        __v = __v2;
    };
}

const INPCK: i32 = 0x010i32;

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

const IXANY: i32 = 0x800i32;

const IXOFF: i32 = 0x1000i32;

const IXON: i32 = 0x0400i32;

macro_rules! I_IXOFF {
    ($tty:expr) => {
        _I_FLAG!($tty, 0x1000i32)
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

const MSEC_PER_SEC: i64 = 1000i64;

const NSEC_PER_MSEC: i64 = 1000000i64;

const NSEC_PER_SEC: i64 = 1000000000i64;

macro_rules! PAGE_SIZE {
    () => {
        _AC!() << 12i32
    };
}

const PARENB: i32 = 0x00000100i32;

const PARMRK: i32 = 0x008i32;

const PARODD: i32 = 0x00000200i32;

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

const PORT_UNKNOWN: i32 = 0i32;

macro_rules! RELOC_HIDE {
    ($ptr:expr, $off:expr) => {
        (($ptr) as u64).wrapping_add(($off) as u64) as *mut ()
    };
}

const RPM_ASYNC: i32 = 0x01i32;

const RPM_AUTO: i32 = 0x08i32;

const RPM_GET_PUT: i32 = 0x04i32;

const RS485_MAX_RTS_DELAY: i32 = 100i32;

macro_rules! SER_RS485_ADDRB {
    () => {
        _BITUL!(6i32)
    };
}

macro_rules! SER_RS485_ADDR_DEST {
    () => {
        _BITUL!(8i32)
    };
}

macro_rules! SER_RS485_ADDR_RECV {
    () => {
        _BITUL!(7i32)
    };
}

macro_rules! SER_RS485_ENABLED {
    () => {
        _BITUL!(0i32)
    };
}

macro_rules! SER_RS485_LEGACY_FLAGS {
    () => {
        _BITUL!(0i32) | _BITUL!(1i32) | _BITUL!(2i32) | _BITUL!(4i32) | _BITUL!(5i32)
    };
}

macro_rules! SER_RS485_MODE_RS422 {
    () => {
        _BITUL!(9i32)
    };
}

macro_rules! SER_RS485_RTS_AFTER_SEND {
    () => {
        _BITUL!(2i32)
    };
}

macro_rules! SER_RS485_RTS_ON_SEND {
    () => {
        _BITUL!(1i32)
    };
}

macro_rules! SER_RS485_RX_DURING_TX {
    () => {
        _BITUL!(4i32)
    };
}

macro_rules! SER_RS485_TERMINATE_BUS {
    () => {
        _BITUL!(5i32)
    };
}

const SIZE_MAX: u64 = !(0i32 as u64);

macro_rules! START_CHAR {
    ($tty:expr) => {
        unsafe { *(*$tty).termios.c_cc.as_mut_ptr().wrapping_offset(8 as isize) }
    };
}

macro_rules! STATBIT {
    ($bit:expr, $str:expr, $status:expr, $stat_buf:expr) => {
        if ($status) & (($bit) as u32) != 0 {
            unsafe {
                strncat(
                    $stat_buf.as_mut_ptr(),
                    ($str) as *const u8,
                    (core::mem::size_of::<[u8; 32]>() as u64)
                        .wrapping_sub(strlen($stat_buf.as_mut_ptr() as *const u8))
                        .wrapping_sub(2),
                )
            };
        }
    };
}

macro_rules! STOP_CHAR {
    ($tty:expr) => {
        unsafe { *(*$tty).termios.c_cc.as_mut_ptr().wrapping_offset(9 as isize) }
    };
}

macro_rules! SYSRQ_TIMEOUT {
    () => {
        1000i32.wrapping_mul(5i32)
    };
}

const TIF_NOTIFY_SIGNAL: i32 = 2i32;

const TIF_SIGPENDING: i32 = 1i32;

const TIOCMIWAIT: i32 = 0x545ci32;

const TIOCM_CAR: i32 = 0x040i32;

const TIOCM_CD: i32 = 0x040i32;

const TIOCM_CTS: i32 = 0x020i32;

const TIOCM_DSR: i32 = 0x100i32;

const TIOCM_DTR: i32 = 0x002i32;

const TIOCM_RNG: i32 = 0x080i32;

const TIOCM_RTS: i32 = 0x004i32;

const TIOCSERCONFIG: i32 = 0x5453i32;

const TIOCSER_TEMT: i32 = 0x01i32;

const TIOCSRS485: i32 = 0x542fi32;

const TTY_NORMAL: i32 = 0i32;

const TTY_OVERRUN: i32 = 4i32;

const U8_MAX: u8 = !0u32 as u8;

const UART_CONFIG_IRQ: i32 = 1i32 << 1i32;

const UART_CONFIG_TYPE: i32 = 1i32 << 0i32;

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

const UPF_AUTO_IRQ: u64 = (1u32 << 7i32) as u64;

macro_rules! UPF_BOOT_AUTOCONF {
    () => {
        BIT_ULL!(28i32) as u64
    };
}

const UPF_CHANGE_MASK: u64 = 0x17fffi32 as u64;

macro_rules! UPF_DEAD {
    () => {
        BIT_ULL!(30i32) as u64
    };
}

macro_rules! UPF_FIXED_PORT {
    () => {
        BIT_ULL!(29i32) as u64
    };
}

macro_rules! UPF_FIXED_TYPE {
    () => {
        BIT_ULL!(27i32) as u64
    };
}

const UPF_MAGIC_MULTIPLIER: u64 = (1u32 << 16i32) as u64;

macro_rules! UPF_SOFT_FLOW {
    () => {
        BIT_ULL!(22i32) as u64
    };
}

const UPF_SPD_CUST: u64 = (1u32 << 4i32 | 1u32 << 5i32) as u64;

const UPF_SPD_MASK: u64 = (1u32 << 4i32 | 1u32 << 5i32 | 1u32 << 12i32) as u64;

const UPF_USR_MASK: u64 = ((1u32 << 4i32 | 1u32 << 5i32 | 1u32 << 12i32) as u64)
    | ((1u32 << 13i32) as u64);

const UPSTAT_AUTOCTS: u32 = (1i32 << 3i32) as u32;

const UPSTAT_AUTORTS: u32 = (1i32 << 2i32) as u32;

const UPSTAT_AUTOXOFF: u32 = (1i32 << 4i32) as u32;

const UPSTAT_CTS_ENABLE: u32 = (1i32 << 0i32) as u32;

const UPSTAT_DCD_ENABLE: u32 = (1i32 << 1i32) as u32;

const UPSTAT_SYNC_FIFO: u32 = (1i32 << 5i32) as u32;

const VSTART: i32 = 8i32;

const VSTOP: i32 = 9i32;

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

macro_rules! _C_FLAG__2 {
    ($tty:expr, $f:expr) => {
        (unsafe { (*$tty).termios.c_cflag }) & $f
    };
}

macro_rules! _C_FLAG {
    ($tty:expr, $f:expr) => {
        (unsafe { (*$tty).termios.c_cflag }) & (($f) as u32)
    };
}

macro_rules! _I_FLAG {
    ($tty:expr, $f:expr) => {
        (unsafe { (*$tty).termios.c_iflag }) & (($f) as u32)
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

macro_rules! __READ_ONCE {
    ($x:expr) => {
        unsafe { core::ptr::read_volatile(core::ptr::addr_of!($x) as *const i32) }
    };
}

macro_rules! __WRITE_ONCE__2 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut u64, $val)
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

macro_rules! __irqd_to_state {
    ($d:expr) => {
        unsafe { (*(*$d).common).state_use_accessors }
    };
}

macro_rules! __is_cond_ptr__11 {
    () => {
        unsafe { class_mutex_intr_is_conditional }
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

macro_rules! __is_cond_ptr__4 {
    () => {
        unsafe { class_uart_port_lock_irqsave_is_conditional }
    };
}

macro_rules! __is_cond_ptr__5 {
    () => {
        unsafe { class_uart_port_lock_irq_is_conditional }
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

/// helper macro to distinguish between real in place fifo where the fifo
/// array is a part of the structure and the fifo type where the array is
/// outside of the fifo structure.
macro_rules! __is_kfifo_ptr {
    () => {
        (core::mem::size_of::<__SlateRecord_tty_port_h_118>() as u64)
            == (core::mem::size_of::<__SlateRecord_serial_core_c_597>() as u64)
    };
}

/// helper macro to distinguish between real in place fifo where the fifo
/// array is a part of the structure and the fifo type where the array is
/// outside of the fifo structure.
macro_rules! __is_kfifo_ptr__2 {
    () => {
        (core::mem::size_of::<__SlateRecord_tty_port_h_118>() as u64)
            == (core::mem::size_of::<__SlateRecord_serial_core_c_294_4>() as u64)
    };
}

/// helper macro to distinguish between real in place fifo where the fifo
/// array is a part of the structure and the fifo type where the array is
/// outside of the fifo structure.
macro_rules! __is_kfifo_ptr__5 {
    () => {
        (core::mem::size_of::<__SlateRecord_tty_port_h_118>() as u64)
            == (core::mem::size_of::<__SlateRecord_serial_core_c_263>() as u64)
    };
}

/// helper macro to distinguish between real in place fifo where the fifo
/// array is a part of the structure and the fifo type where the array is
/// outside of the fifo structure.
macro_rules! __is_kfifo_ptr__6 {
    () => {
        (core::mem::size_of::<__SlateRecord_tty_port_h_118>() as u64)
            == (core::mem::size_of::<__SlateRecord_serial_core_c_294>() as u64)
    };
}

macro_rules! __is_nonneg {
    ($ux:expr) => {
        statically_true!((($ux) as i64) >= 0)
    };
}

macro_rules! __must_be_array__30 {
    () => {
        core::mem::size_of::<__SlateRecord_serial_core_c_1548>() as i32
    };
}

macro_rules! __must_be_array__40 {
    () => {
        core::mem::size_of::<__SlateRecord_serial_core_c_294_3>() as i32
    };
}

macro_rules! __must_be_array__42 {
    () => {
        (const { core::mem::size_of::<__SlateRecord_serial_core_c_3557>() }) as i32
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
macro_rules! __native_word__5 {
    () => {
        ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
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

macro_rules! __ratelimit {
    ($state:expr) => {
        unsafe {
            ___ratelimit(
                $state,
                c"uart_sanitize_serial_rs485_delays".as_ptr() as *const u8,
            )
        }
    };
}

macro_rules! __ratelimit__4 {
    ($state:expr) => {
        unsafe {
            ___ratelimit($state, c"uart_sanitize_serial_rs485".as_ptr() as *const u8)
        }
    };
}

macro_rules! __ratelimit__7 {
    ($state:expr) => {
        unsafe { ___ratelimit($state, c"uart_set_info".as_ptr() as *const u8) }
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
macro_rules! __sign_use__5 {
    ($ux:expr) => {
        if is_signed_type__2!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32.wrapping_mul(((core::mem::size_of::<u32>() as u64) < 4) as i32),
                )
        }
    };
}

macro_rules! __types_ok__2 {
    ($ux:expr, $uy:expr) => {
        __sign_use!($ux) & __sign_use!($uy)
    };
}

macro_rules! __types_ok__5 {
    ($ux:expr, $uy:expr) => {
        __sign_use__5!($ux) & __sign_use__3!($uy)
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

macro_rules! arch_atomic_sub_return {
    ($i:expr, $v:expr) => {
        arch_atomic_add_return($i.wrapping_neg(), $v)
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
                    .wrapping_offset(-(offsetof__3!() as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

macro_rules! debug_normal_state_change {
    () => {};
}

macro_rules! dev_alert {
    ($dev:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        dev_printk_index_wrap__8!($dev, $fmt, $__VA_ARGS____0, $__VA_ARGS____1);
    };
}

macro_rules! dev_err {
    ($dev:expr, $fmt:expr, $__VA_ARGS____0:expr) => {
        dev_printk_index_wrap__2!($dev, $fmt, $__VA_ARGS____0);
    };
}

macro_rules! dev_fwnode {
    ($dev:expr) => {
        unsafe { __dev_fwnode($dev) }
    };
}

/// Need to take variadic arguments even though we don't use them, as dev_fmt()
/// may only just have been expanded and may result in multiple arguments.
macro_rules! dev_printk_index_emit {
    () => {
        printk_index_subsys_emit!();
    };
}

macro_rules! dev_printk_index_wrap__6 {
    ($dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_notice(($dev) as *const device, ($fmt) as *const u8, $($__VA_ARGS__,)*)
        };
    };
}

macro_rules! dev_printk_index_wrap__2 {
    ($dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_err(($dev) as *const device, ($fmt) as *const u8, $($__VA_ARGS__,)*)
        };
    };
}

macro_rules! dev_printk_index_wrap {
    ($dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_warn(($dev) as *const device, ($fmt) as *const u8, $($__VA_ARGS__,)*)
        };
    };
}

macro_rules! dev_printk_index_wrap__8 {
    ($dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_alert(($dev) as *const device, ($fmt) as *const u8, $($__VA_ARGS__,)*)
        };
    };
}

macro_rules! free_page {
    ($addr:expr) => {
        unsafe { free_pages($addr, 0u32) };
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

macro_rules! kcsan_wmb {
    () => {};
}

/// kfifo_avail - returns the number of unused elements in the fifo
/// @fifo: address of the fifo to be used
macro_rules! kfifo_avail {
    ($fifo:expr) => {
        {
            let mut __v: u32;
            let __tmpq: *mut __SlateRecord_tty_port_h_118 = $fifo;
            let __recsize: u64 = core::mem::size_of::<[u8; 0]>() as u64;
            let mut __avail: u32 = 0u32;
            __avail = kfifo_size!(__tmpq).wrapping_sub(kfifo_len!(__tmpq));
            __v = if __recsize != 0 {
                if (__avail as u64) <= __recsize {
                    0u32
                } else {
                    unsafe {
                        __kfifo_max_r(
                            (__avail as u64).wrapping_sub(__recsize) as u32,
                            __recsize,
                        )
                    }
                }
            } else {
                __avail
            };
            __kfifo_uint_must_check_helper(__v)
        }
    };
}

/// kfifo_in - put data into the fifo
/// @fifo: address of the fifo to be used
/// @buf: the data to be added
/// @n: number of elements to be added
///
/// This macro copies the given buffer into the fifo and returns the
/// number of copied elements.
///
/// Note that with only one concurrent reader and one concurrent
/// writer, you don't need extra locking to use these macro.
macro_rules! kfifo_in {
    ($fifo:expr, $buf:expr, $n:expr) => {
        {
            let mut __v: u32;
            let __tmp: *mut __SlateRecord_tty_port_h_118 = $fifo;
            let __buf: *const u8 = $buf;
            let __n: u64 = $n;
            let __recsize: u64 = core::mem::size_of::<[u8; 0]>() as u64;
            let __kfifo: *mut __kfifo = unsafe {
                core::ptr::addr_of_mut!((*__tmp).__slate_anon_0.kfifo)
            };
            __v = unsafe {
                if __recsize != 0 {
                    __kfifo_in_r(__kfifo, __buf as *const (), __n as u32, __recsize)
                } else {
                    __kfifo_in(__kfifo, __buf as *const (), __n as u32)
                }
            };
            __v
        }
    };
}

/// kfifo_init - initialize a fifo using a preallocated buffer
/// @fifo: the fifo to assign the buffer
/// @buffer: the preallocated buffer to be used
/// @size: the size of the internal buffer, this have to be a power of 2
///
/// This macro initializes a fifo using a preallocated buffer.
///
/// The number of elements will be rounded-up to a power of 2.
/// Return 0 if no error, otherwise an error code.
macro_rules! kfifo_init {
    ($fifo:expr, $buffer:expr, $size:expr) => {
        let mut __v: i32;
        let __tmp: *mut __SlateRecord_tty_port_h_118 = $fifo;
        let __kfifo: *mut __kfifo = unsafe {
            core::ptr::addr_of_mut!((*__tmp).__slate_anon_0.kfifo)
        };
        let __v2: i32 = if __is_kfifo_ptr__5!() {
            unsafe {
                __kfifo_init(
                    __kfifo,
                    ($buffer) as *mut (),
                    ($size) as u32,
                    core::mem::size_of::<u8>() as u64,
                )
            }
        } else {
            22i32.wrapping_neg()
        };
        __v = __v2;
    };
}

/// kfifo_is_full - returns true if the fifo is full
/// @fifo: address of the fifo to be used
macro_rules! kfifo_is_full {
    ($fifo:expr) => {
        {
            let mut __v: bool;
            let __tmpq: *mut __SlateRecord_tty_port_h_118 = $fifo;
            __v = kfifo_len!(__tmpq) > unsafe { (*__tmpq).__slate_anon_0.kfifo.mask };
            __v
        }
    };
}

/// kfifo_len - returns the number of used elements in the fifo
/// @fifo: address of the fifo to be used
macro_rules! kfifo_len {
    ($fifo:expr) => {
        {
            let mut __v: u32;
            let __tmpl: *mut __SlateRecord_tty_port_h_118 = $fifo;
            __v = unsafe {
                (*__tmpl).__slate_anon_0.kfifo.r#in
                    .wrapping_sub((*__tmpl).__slate_anon_0.kfifo.out)
            };
            __v
        }
    };
}

/// kfifo_reset - removes the entire fifo content
/// @fifo: address of the fifo to be used
///
/// Note: usage of kfifo_reset() is dangerous. It should be only called when the
/// fifo is exclusived locked or when it is secured that no other thread is
/// accessing the fifo.
macro_rules! kfifo_reset {
    ($fifo:expr) => {
        let mut __v: u32;
        let __tmp: *mut __SlateRecord_tty_port_h_118 = $fifo;
        unsafe {
            (*__tmp).__slate_anon_0.kfifo.out = 0;
            (*__tmp).__slate_anon_0.kfifo.r#in = 0;
        }
        __v = 0;
    };
}

/// kfifo_size - returns the size of the fifo in elements
/// @fifo: address of the fifo to be used
macro_rules! kfifo_size {
    ($fifo:expr) => {
        unsafe { (*$fifo).__slate_anon_0.kfifo.mask.wrapping_add(1) }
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

macro_rules! likely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

macro_rules! lockdep_assert_held {
    ($l:expr) => {
        __assume_ctx_lock!($l);
    };
}

macro_rules! lockdep_assert_held_once {
    ($l:expr) => {
        $l;
    };
}

macro_rules! lockdep_set_class {
    ($key:expr) => {
        $key;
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

macro_rules! offsetof__2 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, dev) as u64
    };
}

macro_rules! offsetof__3 {
    () => {
        0u64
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

macro_rules! spin_lock_irqsave {
    ($lock:expr, $flags:expr) => {
        raw_spin_lock_irqsave!(spinlock_check($lock), $flags);
        __release!();
        __acquire!();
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

macro_rules! to_serial_base_ctrl_device {
    ($d:expr) => {
        {
            let mut __v: *mut serial_ctrl_device;
            __v = unsafe {
                (((($d) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__2!(serial_ctrl_device) as isize))
                    as *mut ()) as *mut serial_ctrl_device
            };
            __v
        }
    };
}

macro_rules! trace_set_current_state {
    ($state_value:expr) => {
        if tracepoint_enabled!() != 0 {
            unsafe { __trace_set_current_state($state_value) };
        }
    };
}

macro_rules! tracepoint_enabled {
    () => {
        unsafe {
            static_branch_unlikely!(
                core::ptr::addr_of_mut!(__tracepoint_sched_set_state_tp.key)
            )
        }
    };
}

/// tty_alloc_driver - allocate tty driver
/// @lines: count of lines this driver can handle at most
/// @flags: some of enum tty_driver_flag, will be set in driver->flags
///
/// Returns: struct tty_driver or a PTR-encoded error (use IS_ERR() and friends).
macro_rules! tty_alloc_driver {
    ($lines:expr, $flags:expr) => {
        unsafe {
            __tty_alloc_driver(
                ($lines) as u32,
                core::ptr::null_mut::<module>(),
                ($flags) as u64,
            )
        }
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

macro_rules! uart_clear_mctrl {
    ($port:expr, $clear:expr) => {
        uart_update_mctrl($port, 0u32, ($clear) as u32);
    };
}

macro_rules! uart_console {
    ($port:expr) => {
        !::slate_support::opaque_is_null(unsafe { (*$port).cons })
            && unsafe { ((*(*$port).cons).index as u32) == (*$port).line }
    };
}

macro_rules! uart_set_mctrl__2 {
    ($port:expr, $set:expr) => {
        uart_update_mctrl($port, $set, 0u32);
    };
}

macro_rules! uart_set_mctrl {
    ($port:expr, $set:expr) => {
        uart_update_mctrl($port, ($set) as u32, 0u32);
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

macro_rules! unlikely__3 {
    ($x:expr) => {
        !$x.is_null() as i64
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

macro_rules! wake_up_interruptible {
    ($x:expr) => {
        unsafe { __wake_up($x, 0x00000001u32, 1i32, core::ptr::null_mut::<()>()) };
    };
}

unsafe extern "C" {
    static mut __SCK__WARN_trap: static_call_key;
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut __SCK__might_resched: static_call_key;
    static mut __invalid_size_argument_for_IOC: u32;
    static cpuinfo_op: seq_operations;
    static mut __tracepoint_sched_set_state_tp: tracepoint;
    static mut jiffies: u64;
    static mut system_percpu_wq: *mut workqueue_struct;
    static mut sighand_cachep: *mut kmem_cache;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static mut tty_std_termios: ktermios;
    static mut console_suspend_enabled: bool;
    static mut kstat: kernel_stat;
    fn __WARN_trap(arg0: *mut bug_entry, ...);
    fn __SCT__WARN_trap(arg0: *mut bug_entry, ...);
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn ___ratelimit(arg0: *mut ratelimit_state, arg1: *const u8) -> i32;
    fn _printk(arg0: *const u8, ...) -> i32;
    fn nbcon_device_try_acquire(arg0: *mut console) -> bool;
    fn nbcon_device_release(arg0: *mut console);
    fn __compiletime_assert_13();
    fn __bad_size_call_parameter();
    fn __compiletime_assert_29();
    fn ____wrong_branch_error() -> bool;
    fn __xchg_wrong_size();
    fn __cmpxchg_wrong_size();
    fn __xadd_wrong_size();
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn strlen(arg0: *const u8) -> u64;
    fn strncat(arg0: *mut u8, arg1: *const u8, arg2: u64) -> *mut u8;
    fn strncmp(arg0: *const u8, arg1: *const u8, arg2: u64) -> i32;
    fn strchr(arg0: *const u8, arg1: i32) -> *mut u8;
    fn kstrtobool(arg0: *const u8, arg1: *mut bool) -> i32;
    fn simple_strtoul(arg0: *const u8, arg1: *mut *mut u8, arg2: u32) -> u64;
    fn simple_strtoull(arg0: *const u8, arg1: *mut *mut u8, arg2: u32) -> u64;
    fn sprintf(arg0: *mut u8, arg1: *const u8, ...) -> i32;
    fn scnprintf(arg0: *mut u8, arg1: u64, arg2: *const u8, ...) -> i32;
    fn kasprintf(arg0: u32, arg1: *const u8, ...) -> *mut u8;
    fn __cond_resched() -> i32;
    fn __SCT__might_resched() -> i32;
    fn irq_get_nr_irqs() -> u32;
    fn _raw_spin_lock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_lock_irqsave(arg0: *mut raw_spinlock) -> u64;
    fn _raw_spin_unlock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irqrestore(arg0: *mut raw_spinlock, arg1: u64);
    fn schedule();
    fn __trace_set_current_state(arg0: i32);
    fn default_wake_function(
        arg0: *mut wait_queue_entry,
        arg1: u32,
        arg2: i32,
        arg3: *mut (),
    ) -> i32;
    fn __init_waitqueue_head(
        arg0: *mut wait_queue_head,
        arg1: *const u8,
        arg2: *mut lock_class_key,
    );
    fn add_wait_queue(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn remove_wait_queue(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn __wake_up(arg0: *mut wait_queue_head, arg1: u32, arg2: i32, arg3: *mut ()) -> i32;
    fn init_wait_entry(arg0: *mut wait_queue_entry, arg1: i32);
    fn prepare_to_wait_event(
        arg0: *mut wait_queue_head,
        arg1: *mut wait_queue_entry,
        arg2: i32,
    ) -> i64;
    fn finish_wait(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_lock_interruptible(arg0: *mut mutex) -> i32;
    fn mutex_unlock(arg0: *mut mutex);
    fn down_write(arg0: *mut rw_semaphore);
    fn up_write(arg0: *mut rw_semaphore);
    fn __msecs_to_jiffies(arg0: u32) -> u64;
    fn nsecs_to_jiffies(arg0: u64) -> u64;
    fn ktime_get_mono_fast_ns() -> u64;
    fn queue_work_on(
        arg0: i32,
        arg1: *mut workqueue_struct,
        arg2: *mut work_struct,
    ) -> bool;
    fn get_zeroed_page_noprof(arg0: u32) -> u64;
    fn free_pages(arg0: u64, arg1: u32);
    fn __bad_copy_from();
    fn __bad_copy_to();
    fn __copy_overflow(arg0: i32, arg1: u64);
    fn _copy_from_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn _copy_to_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn capable(arg0: i32) -> bool;
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_361();
    fn up(arg0: *mut semaphore);
    fn __compiletime_assert_386();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_392();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn _dev_alert(arg0: *const device, arg1: *const u8, ...);
    fn _dev_err(arg0: *const device, arg1: *const u8, ...);
    fn _dev_warn(arg0: *const device, arg1: *const u8, ...);
    fn _dev_notice(arg0: *const device, arg1: *const u8, ...);
    fn dev_err_probe(arg0: *const device, arg1: i32, arg2: *const u8, ...) -> i32;
    fn device_set_wakeup_capable(arg0: *mut device, arg1: bool);
    fn device_find_child(
        arg0: *mut device,
        arg1: *const (),
        arg2: Option<unsafe extern "C" fn(*mut device, *const ()) -> i32>,
    ) -> *mut device;
    fn put_device(arg0: *mut device);
    fn seq_write(arg0: *mut seq_file, arg1: *const (), arg2: u64) -> i32;
    fn seq_printf(arg0: *mut seq_file, arg1: *const u8, ...);
    fn seq_putc(arg0: *mut seq_file, arg1: u8);
    fn __seq_puts(arg0: *mut seq_file, arg1: *const u8);
    #[link_name = "strlen"]
    fn __builtin_strlen(arg0: *const u8) -> u64;
    fn __tty_alloc_driver(arg0: u32, arg1: *mut module, arg2: u64) -> *mut tty_driver;
    fn tty_driver_kref_put(arg0: *mut tty_driver);
    fn tty_register_driver(arg0: *mut tty_driver) -> i32;
    fn tty_unregister_driver(arg0: *mut tty_driver);
    fn tty_ldisc_ref(arg0: *mut tty_struct) -> *mut tty_ldisc;
    fn tty_ldisc_deref(arg0: *mut tty_ldisc);
    fn __kfifo_init(arg0: *mut __kfifo, arg1: *mut (), arg2: u32, arg3: u64) -> i32;
    fn __kfifo_in(arg0: *mut __kfifo, arg1: *const (), arg2: u32) -> u32;
    fn __kfifo_in_r(arg0: *mut __kfifo, arg1: *const (), arg2: u32, arg3: u64) -> u32;
    fn __kfifo_max_r(arg0: u32, arg1: u64) -> u32;
    fn tty_port_init(arg0: *mut tty_port);
    fn tty_port_link_device(arg0: *mut tty_port, arg1: *mut tty_driver, arg2: u32);
    fn tty_port_register_device_attr_serdev(
        arg0: *mut tty_port,
        arg1: *mut tty_driver,
        arg2: u32,
        arg3: *mut device,
        arg4: *mut device,
        arg5: *mut (),
        arg6: *mut *const attribute_group,
    ) -> *mut device;
    fn tty_port_unregister_device(arg0: *mut tty_port, arg1: *mut tty_driver, arg2: u32);
    fn tty_port_destroy(arg0: *mut tty_port);
    fn tty_port_tty_set(arg0: *mut tty_port, arg1: *mut tty_struct);
    fn tty_port_tty_vhangup(arg0: *mut tty_port);
    fn tty_port_tty_wakeup(arg0: *mut tty_port);
    fn tty_port_close(arg0: *mut tty_port, arg1: *mut tty_struct, arg2: *mut file);
    fn tty_port_open(arg0: *mut tty_port, arg1: *mut tty_struct, arg2: *mut file) -> i32;
    fn tty_name(arg0: *const tty_struct) -> *const u8;
    fn tty_hangup(arg0: *mut tty_struct);
    fn tty_termios_baud_rate(arg0: *const ktermios) -> u32;
    fn tty_termios_encode_baud_rate(arg0: *mut ktermios, arg1: u32, arg2: u32);
    fn tty_get_frame_size(arg0: u32) -> u8;
    fn tty_standard_install(arg0: *mut tty_driver, arg1: *mut tty_struct) -> i32;
    fn __tty_insert_flip_string_flags(
        arg0: *mut tty_port,
        arg1: *const u8,
        arg2: *const u8,
        arg3: bool,
        arg4: u64,
    ) -> u64;
    fn console_list_lock();
    fn console_list_unlock();
    fn register_console(arg0: *mut console);
    fn unregister_console(arg0: *mut console) -> i32;
    fn console_lock();
    fn console_unlock();
    fn console_suspend(arg0: *mut console);
    fn console_resume(arg0: *mut console);
    fn __dev_fwnode_const(arg0: *const device) -> *const fwnode_handle;
    fn __dev_fwnode(arg0: *mut device) -> *mut fwnode_handle;
    fn device_property_read_bool(arg0: *const device, arg1: *const u8) -> bool;
    fn device_property_read_u32_array(
        arg0: *const device,
        arg1: *const u8,
        arg2: *mut u32,
        arg3: u64,
    ) -> i32;
    fn __pm_runtime_suspend(arg0: *mut device, arg1: i32) -> i32;
    fn __pm_runtime_resume(arg0: *mut device, arg1: i32) -> i32;
    fn __compiletime_assert_539();
    fn synchronize_irq(arg0: u32);
    fn irq_set_irq_wake(arg0: u32, arg1: u32) -> i32;
    fn sysrq_toggle_support(arg0: i32) -> i32;
    fn __compiletime_assert_540();
    fn __compiletime_assert_543();
    fn msleep(arg0: u32);
    fn msleep_interruptible(arg0: u32) -> u64;
    fn security_locked_down(arg0: u32) -> i32;
    fn irq_get_irq_data(arg0: u32) -> *mut irq_data;
    fn serial_base_port_startup(arg0: *mut uart_port);
    fn serial_base_port_shutdown(arg0: *mut uart_port);
    fn serial_base_ctrl_add(
        arg0: *mut uart_port,
        arg1: *mut device,
    ) -> *mut serial_ctrl_device;
    fn serial_base_port_add(
        arg0: *mut uart_port,
        arg1: *mut serial_ctrl_device,
    ) -> *mut serial_port_device;
    fn serial_base_ctrl_device_remove(arg0: *mut serial_ctrl_device);
    fn serial_base_port_device_remove(arg0: *mut serial_port_device);
    fn serial_base_match_and_update_preferred_console(
        arg0: *mut uart_driver,
        arg1: *mut uart_port,
    ) -> i32;
    fn __compiletime_assert_729();
    fn __compiletime_assert_755();
    fn __compiletime_assert_756();
    fn __compiletime_assert_776();
    fn __compiletime_assert_831();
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
    #[link_name = "llvm.is.constant.i8"]
    fn __slate_intrinsic_70b71f185ebb8c4a(arg0: u8) -> bool;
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
struct __SlateRecord_types_h_200 {
    refcnt: __SlateRecord_types_h_188,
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
    unlikely!(overflow) != 0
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
fn hlist_unhashed(h: *const hlist_node) -> i32 {
    ::slate_support::opaque_is_null(unsafe { (*h).pprev }) as i32
}

fn hlist_unhashed_lockless(h: *const hlist_node) -> i32 {
    let mut __v0: *mut *mut hlist_node;
    if !(__native_word__5!()
        || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_13() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*h).pprev) as *const *mut *mut hlist_node,
        )
    };
    ::slate_support::opaque_is_null(__v0) as i32
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct cacheline_padding {
    x: [u8; 0],
}

fn div64_u64(dividend: u64, divisor: u64) -> u64 {
    dividend / divisor
}

// DIV64_U64_ROUND_UP - unsigned 64bit divide with 64bit divisor rounded up
// @ll: unsigned 64bit dividend
// @d: unsigned 64bit divisor
//
// Divide unsigned 64bit dividend by unsigned 64bit divisor
// and round up.
//
// Return: dividend / divisor rounded up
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
struct io_bitmap {}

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

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

fn kmsan_copy_to_user(to: *mut (), from: *const (), to_copy: u64, left: u64) {}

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
#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_jump_label_h_95 {
    r#type: u64,
    entries: *mut jump_entry,
    next: *mut static_key_mod,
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
struct static_key_mod {}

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
struct perf_event {}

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

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits121U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[inline(always)]
fn ERR_PTR(error: i64) -> *mut () {
    error as *mut ()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

#[inline(always)]
fn PTR_ERR(ptr: *const ()) -> i64 {
    ptr as i64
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
fn IS_ERR(ptr: *const ()) -> bool {
    IS_ERR_VALUE!(ptr as u64) != 0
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
            sym __tracepoint_sched_set_state_tp,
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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct orc_entry {
    sp_offset: i16,
    bp_offset: i16,
    __slate_bits_0: __slate_bits::__SlateBits128U0,
}

#[inline(always)]
fn arch_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    // Note for KASAN: we deliberately don't use READ_ONCE_NOCHECK() here,
    // it's non-inlined function that increases binary size and stack usage.
    unsafe { __READ_ONCE!((*v).counter) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mutex_waiter {}

#[inline(always)]
fn arch_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    unsafe {
        __WRITE_ONCE__4!((*v).counter, i);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {}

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
    if unlikely!(!success) != 0 {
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
fn raw_atomic_sub_return(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_sub_return!(i, v)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

#[inline(always)]
fn raw_atomic_dec_return(v: *mut __SlateRecord_types_h_188) -> i32 {
    raw_atomic_sub_return(1i32, v)
}

#[inline(always)]
fn raw_atomic_try_cmpxchg(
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
fn raw_atomic_fetch_add_unless(
    v: *mut __SlateRecord_types_h_188,
    a: i32,
    u: i32,
) -> i32 {
    let mut c: i32 = raw_atomic_read(v as *const __SlateRecord_types_h_188);
    while !(unlikely!(c == u) != 0) {
        if {
            let __t0 = c.wrapping_add(a);
            raw_atomic_try_cmpxchg(v, &mut c, __t0)
        } {
            break;
        }
    }
    c
}

#[inline(always)]
fn raw_atomic_add_unless(v: *mut __SlateRecord_types_h_188, a: i32, u: i32) -> bool {
    raw_atomic_fetch_add_unless(v, a, u) != u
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
fn atomic_dec_return(v: *mut __SlateRecord_types_h_188) -> i32 {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_dec_return(v)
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
struct hrtimer_clock_base {}

#[inline(always)]
fn atomic_add_unless(v: *mut __SlateRecord_types_h_188, a: i32, u: i32) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_add_unless(v, a, u)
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
struct seccomp_filter {}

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

fn might_fault() {}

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
    __slate_bits_0: __slate_bits::__SlateBits129U0,
    pkru: u32,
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
struct codetag {
    flags: u32,
    lineno: u32,
    modname: *const u8,
    function: *const u8,
    filename: *const u8,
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
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sysv_sem {
    undo_list: *mut sem_undo_list,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sysv_shm {
    shm_clist: list_head,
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
struct plist_node {
    prio: i32,
    prio_list: list_head,
    node_list: list_head,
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_cputime {
    stime: u64,
    utime: u64,
    sum_exec_runtime: u64,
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
struct __SlateRecord_signal_h_23 {
    sig: [u64; 1],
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
union sigval {
    sival_int: i32,
    sival_ptr: *mut (),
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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

#[repr(C)]
#[derive(Clone, Copy)]
struct k_sigaction {
    sa: sigaction,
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
    __slate_bits_0: __slate_bits::__SlateBits225U0,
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
struct rq_flags {}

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
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_spinlock_h_620 {
    lock: *mut spinlock,
}

#[inline(always)]
fn class_spinlock_irq_destructor(_T: *mut __SlateRecord_spinlock_h_620) {
    spin_unlock_irq(unsafe { (*_T).lock });
}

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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

#[inline(always)]
fn __class_spinlock_irq_cleanup_ctx(_T: *mut *mut __SlateRecord_spinlock_h_620) {}

static class_spinlock_irqsave_is_conditional: bool = false;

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

#[repr(C)]
#[derive(Clone, Copy)]
struct files_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_restriction {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex_waiter {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

#[inline(always)]
fn __class_spinlock_irqsave_cleanup_ctx(_T: *mut *mut __SlateRecord_spinlock_h_642) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_struct {}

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
struct uprobe {}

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
struct uprobe_xol_ops {}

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
struct xol_area {}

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
    __slate_bits_0: __slate_bits::__SlateBits294U0,
    dl_timer: hrtimer,
    inactive_timer: hrtimer,
    rq: *mut rq,
    server_pick_task: Option<unsafe extern "C" fn(*mut sched_dl_entity, *mut rq_flags) -> *mut task_struct>,
    pi_se: *mut sched_dl_entity,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ldt_struct {}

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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmap_ctrl {}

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
struct task_ipi_mask {
    __slate_anon_0: __SlateRecord_sched_h_826,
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
    __slate_bits_0: __slate_bits::__SlateBits70U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits70U1,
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
    __slate_bits_2: __slate_bits::__SlateBits70U2,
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
struct old_timespec32 {
    tv_sec: i32,
    tv_nsec: i32,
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
struct hlist_nulls_node {
    next: *mut hlist_nulls_node,
    pprev: *mut *mut hlist_nulls_node,
}

// wait_queue_entry::flags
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
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
}

// explicit shadow
// wait_event - sleep until a condition gets true
// @wq_head: the waitqueue to wait on
// @condition: a C expression for the event to wait for
//
// The process is put to sleep (TASK_UNINTERRUPTIBLE) until the
// @condition evaluates to true. The @condition is checked each time
// the waitqueue @wq_head is woken up.
//
// wake_up() has to be called after changing any variable that could
// change the result of the wait condition.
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

static class_mutex_is_conditional: bool = false;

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

#[inline(always)]
fn class_mutex_destructor(_T: *mut __SlateRecord_mutex_h_253) {
    unsafe { mutex_unlock((*_T).lock) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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

#[inline(always)]
fn class_mutex_intr_destructor(_T: *mut __SlateRecord_mutex_h_253) {
    if (unsafe { __GUARD_IS_ERR!((*_T).lock) }) != 0 {
        return;
    }
    class_mutex_destructor(_T);
}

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
struct folio_queue {}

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
struct __SlateRecord_rwsem_h_270 {
    lock: *mut rw_semaphore,
}

#[inline(always)]
fn class_rwsem_write_destructor(_T: *mut __SlateRecord_rwsem_h_270) {
    unsafe { up_write((*_T).lock) };
}

#[inline(always)]
fn class_rwsem_write_constructor(l: *mut rw_semaphore) -> __SlateRecord_rwsem_h_270 {
    let mut _t: __SlateRecord_rwsem_h_270 = __SlateRecord_rwsem_h_270 {
        lock: l,
    };
    let _T: *mut __SlateRecord_rwsem_h_270 = core::ptr::addr_of_mut!(_t);
    unsafe { down_write((*_T).lock) };
    return _t;
}

#[inline(always)]
fn __class_rwsem_write_cleanup_ctx(_T: *mut *mut __SlateRecord_rwsem_h_270) {}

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

// time_before - returns true if the time a is before time b.
// @a: first comparable as unsigned long
// @b: second comparable as unsigned long
//
// Return: %true is time a is before time b, otherwise %false.
fn jiffies_to_msecs(j: u64) -> u32 {
    ((MSEC_PER_SEC / (HZ as i64)) as u64).wrapping_mul(j) as u32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache {}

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
struct mnt_idmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcu_work {
    work: work_struct,
    rcu: callback_head,
    wq: *mut workqueue_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct net {}

fn queue_work(wq: *mut workqueue_struct, work: *mut work_struct) -> bool {
    unsafe { queue_work_on(WORK_CPU_UNBOUND as i32, wq, work) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
    rcu: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pidfs_attr {}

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
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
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
struct tty_audit_buf {}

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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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
    __slate_bits_0: __slate_bits::__SlateBits437U0,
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
struct fserror_event {}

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
struct shrink_control {
    gfp_mask: u32,
    nid: i32,
    nr_to_scan: u64,
    nr_scanned: u64,
    memcg: *mut mem_cgroup,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct semaphore_waiter {}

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
struct request_queue {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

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
struct exception_table_entry {
    insn: i32,
    fixup: i32,
    data: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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
struct __SlateRecord_capability_h_24 {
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
struct assoc_array {
    root: *mut assoc_array_ptr,
    nr_leaves_on_tree: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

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
struct io_uring_cmd {}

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
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

fn hrtimer_restart(timer: *mut hrtimer) {
    hrtimer_start_expires(timer, HRTIMER_MODE_ABS);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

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
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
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
    __slate_bits_0: __slate_bits::__SlateBits297U0,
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

fn signal_pending(p: *mut task_struct) -> i32 {
    // TIF_NOTIFY_SIGNAL isn't really a signal, but it requires the same
    // behavior in terms of ensuring that we break out of wait loops
    // so that notify signal callbacks can be processed.
    if unlikely__2!(test_tsk_thread_flag(p, TIF_NOTIFY_SIGNAL)) != 0 {
        return 1;
    }
    task_sigpending(p)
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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
struct module_param_attrs {}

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
struct wake_irq {}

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
struct dev_pm_qos {}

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
struct semaphore {
    lock: raw_spinlock,
    count: u32,
    first_waiter: *mut semaphore_waiter,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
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
struct __SlateRecord_mnt_idmapping_h_15 {
    val: u32,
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
    __slate_bits_0: __slate_bits::__SlateBits610U0,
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
// All kzalloc aliases for kmalloc_(obj|objs|flex).
fn _kzalloc_noprof(size: u64, flags: u32, token: __SlateRecord_slab_h_532) -> *mut () {
    _kmalloc_noprof(size, flags | __GFP_ZERO!(), token)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct proc_dir_entry {}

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
union __SlateRecord_tty_buffer_h_11 {
    next: *mut tty_buffer,
    free: llist_node,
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
struct printk_buffers {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct gpio_desc {}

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
union __SlateRecord_serial_h_161 {
    padding: [u32; 5],
    __slate_anon_1: __SlateRecord_serial_h_164,
}

impl __SlateRecord_serial_h_161 {
    const ZERO: Self = Self {
        padding: [0u32; 5],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_h_164 {
    addr_recv: u8,
    addr_dest: u8,
    padding0: [u8; 2],
    padding1: [u32; 4],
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
    __slate_bits_0: __slate_bits::__SlateBits681U0,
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
    __slate_bits_0: __slate_bits::__SlateBits622U0,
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
struct kset_uevent_ops {
    filter: Option<unsafe extern "C" fn(*const kobject) -> i32>,
    name: Option<unsafe extern "C" fn(*const kobject) -> *const u8>,
    uevent: Option<unsafe extern "C" fn(*const kobject, *mut kobj_uevent_env) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_taskset {}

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
struct disk_stats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_holder_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct partition_meta_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_pin {}

#[repr(C)]
#[derive(Clone, Copy)]
struct msi_msg {}

#[repr(C)]
#[derive(Clone, Copy)]
struct msi_desc {}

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
struct __SlateRecord_serial_core_c_263 {
    __slate_anon_0: __SlateRecord_serial_core_c_263_2,
    buf: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_serial_core_c_263_2 {
    kfifo: __kfifo,
    r#type: *mut u8,
    const_type: *const u8,
    rectype: *mut [u8; 0],
    ptr: *mut u8,
    ptr_const: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_294 {
    __slate_anon_0: __SlateRecord_serial_core_c_294_2,
    buf: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_serial_core_c_294_2 {
    kfifo: __kfifo,
    r#type: *mut u8,
    const_type: *const u8,
    rectype: *mut [u8; 0],
    ptr: *mut u8,
    ptr_const: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_294_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_294_4 {
    __slate_anon_0: __SlateRecord_serial_core_c_294_5,
    buf: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_serial_core_c_294_5 {
    kfifo: __kfifo,
    r#type: *mut u8,
    const_type: *const u8,
    rectype: *mut [u8; 0],
    ptr: *mut u8,
    ptr_const: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_597 {
    __slate_anon_0: __SlateRecord_serial_core_c_597_2,
    buf: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_serial_core_c_597_2 {
    kfifo: __kfifo,
    r#type: *mut u8,
    const_type: *const u8,
    rectype: *mut [u8; 0],
    ptr: *mut u8,
    ptr_const: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_1548 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct module_memory {
    base: *mut (),
    is_rox: bool,
    size: u32,
    mtn: mod_tree_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3064 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3064_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3064_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3064_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3064_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3064_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3065 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3065_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3065_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3065_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3065_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3065_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3066 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3066_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3066_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3066_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3066_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3066_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3067 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3067_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3067_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3067_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3067_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3067_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3068 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3068_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3068_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3068_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3068_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3068_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3069 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3069_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3069_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3069_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3069_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3069_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3070 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3070_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3070_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3070_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3070_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3070_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3071 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3071_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3071_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3071_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3071_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3071_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3072 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3072_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3072_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3072_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3072_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3072_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3073 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3073_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3073_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3073_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3073_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3073_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3074 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3074_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3074_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3074_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3074_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3074_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3075 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3075_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3075_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3075_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3075_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3075_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3076 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3076_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3076_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3076_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3076_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3076_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3077 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3077_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3077_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3077_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3077_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3077_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_c_3557 {}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const WORK_OFFQ_POOL_SHIFT: u32 = 21;

const WORK_OFFQ_POOL_BITS: u32 = 31;

const WORK_STRUCT_STATIC: u32 = 0;

const WORK_CPU_UNBOUND: u32 = 64;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const RPM_ACTIVE: i32 = 0;

const TTY_DRIVER_REAL_RAW: u32 = 4;

const TTY_DRIVER_DYNAMIC_DEV: u32 = 8;

const TTY_DRIVER_TYPE_SERIAL: u32 = 2;

const SERIAL_TYPE_NORMAL: u32 = 1;

const TTY_THROTTLED: u32 = 0;

const TTY_IO_ERROR: u32 = 1;

const CON_NBCON: u32 = 256;

const GPIOD_OUT_LOW: u32 = 3;

const GPIOD_OUT_HIGH: u32 = 7;

const UPIO_PORT: i32 = 0;

const UPIO_HUB6: i32 = 1;

const UPIO_MEM: i32 = 2;

const UPIO_MEM32: i32 = 3;

const UPIO_AU: i32 = 4;

const UPIO_TSI: i32 = 5;

const UPIO_MEM32BE: i32 = 6;

const UPIO_MEM16: i32 = 7;

const UPIO_BUS: i32 = 8;

const UART_PM_STATE_ON: u32 = 0;

const UART_PM_STATE_OFF: u32 = 3;

const UART_PM_STATE_UNDEFINED: u32 = 4;

const LOCKDOWN_TIOCSSERIAL: u32 = 12;

const IRQD_WAKEUP_STATE: u32 = 16384;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits576U0 {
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
    pub struct __SlateBits610U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits294U0 {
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
    pub struct __SlateBits70U0 {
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
    pub struct __SlateBits70U1 {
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
    pub struct __SlateBits437U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits681U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits858U0 {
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
    pub struct __SlateBits297U0 {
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
    pub struct __SlateBits732U0 {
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
    pub struct __SlateBits729U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits732U1 {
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
    pub struct __SlateBits732U2 {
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
    pub struct __SlateBits732U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits780U0 {
        #[bits(1)]
        pub console: u8,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u64, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits70U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits121U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits129U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits622U0 {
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
    pub struct __SlateBits128U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits225U0 {
        #[bits(1)]
        pub faultable: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits798U0 {
        #[bits(1)]
        pub allow_unsafe_takeover: u32,
        #[bits(1)]
        pub backlog: u32,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits815U0 {
        #[bits(1)]
        pub tx_enabled: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits121U0 {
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

impl __slate_bits::__SlateBits128U0 {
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

#[repr(C)]
#[derive(Clone, Copy)]
struct winsize {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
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
    __slate_bits_0: __slate_bits::__SlateBits732U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits732U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits732U2,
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
    __slate_bits_3: __slate_bits::__SlateBits732U3,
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

// DEVICE_ATTR_RW - Define a read-write device attribute.
// @_name: Attribute name.
//
// Like DEVICE_ATTR(), but @_mode is 0644, @_show is <_name>_show,
// and @_store is <_name>_store.
// DEVICE_ATTR_RO - Define a readable device attribute.
// @_name: Attribute name.
//
// Like DEVICE_ATTR(), but @_mode is 0444 and @_show is <_name>_show.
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
    __slate_bits_0: __slate_bits::__SlateBits729U0,
}

fn device_may_wakeup(dev: *mut device) -> bool {
    (unsafe { (*dev).power.__slate_bits_0.__get_can_wakeup() })
        && !::slate_support::opaque_is_null(unsafe { (*dev).power.wakeup })
}

fn device_set_wakeup_path(dev: *mut device) {
    unsafe { (*dev).power.__slate_bits_1.__set_wakeup_path(true) };
}

fn device_set_awake_path(dev: *mut device) {
    device_set_wakeup_path(dev);
}

fn dev_name(dev: *const device) -> *const u8 {
    // Use the init name until the kobject becomes available
    if !::slate_support::opaque_is_null(unsafe { (*dev).init_name }) {
        return unsafe { (*dev).init_name };
    }
    kobject_name(unsafe { core::ptr::addr_of!((*dev).kobj) })
}

fn dev_get_drvdata(dev: *const device) -> *mut () {
    unsafe { (*dev).driver_data }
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

impl tty_operations {
    const ZERO: Self = Self {
        lookup: None,
        install: None,
        remove: None,
        open: None,
        close: None,
        shutdown: None,
        cleanup: None,
        write: None,
        put_char: None,
        flush_chars: None,
        write_room: None,
        chars_in_buffer: None,
        ioctl: None,
        compat_ioctl: None,
        set_termios: None,
        throttle: None,
        unthrottle: None,
        stop: None,
        start: None,
        hangup: None,
        break_ctl: None,
        flush_buffer: None,
        ldisc_ok: None,
        set_ldisc: None,
        wait_until_sent: None,
        send_xchar: None,
        tiocmget: None,
        tiocmset: None,
        resize: None,
        get_icount: None,
        get_serial: None,
        set_serial: None,
        show_fdinfo: None,
        proc_show: None,
    };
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

fn tty_set_operations(driver: *mut tty_driver, op: *const tty_operations) {
    unsafe {
        (*driver).ops = op;
    }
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
fn __kfifo_uint_must_check_helper(val: u32) -> u32 {
    val
}

// kfifo_is_empty - returns true if the fifo is empty
// @fifo: address of the fifo to be used
// kfifo_skip_count - skip output data
// @fifo: address of the fifo to be used
// @count: count of data to skip
// kfifo_put - put data into the fifo
// @fifo: address of the fifo to be used
// @val: the data to be added
//
// This macro copies the given value into the fifo.
// It returns 0 if the fifo was full. Otherwise it returns the number
// processed elements.
//
// Note that with only one concurrent reader and one concurrent
// writer, you don't need extra locking to use these macro.
// kfifo_get - get data from the fifo
// @fifo: address of the fifo to be used
// @val: address where to store the data
//
// This macro reads the data from the fifo.
// It returns 0 if the fifo was empty. Otherwise it returns the number
// processed elements.
//
// Note that with only one concurrent reader and one concurrent
// writer, you don't need extra locking to use these macro.
// kfifo_out - get data from the fifo
// @fifo: address of the fifo to be used
// @buf: pointer to the storage buffer
// @n: max. number of elements to get
//
// This macro gets some data from the fifo and returns the numbers of elements
// copied.
//
// Note that with only one concurrent reader and one concurrent
// writer, you don't need extra locking to use these macro.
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

fn char_buf_ptr(b: *mut tty_buffer, ofs: u32) -> *mut u8 {
    unsafe {
        (core::ptr::addr_of_mut!((*b).data) as *mut u8).wrapping_offset(ofs as isize)
    }
}

fn flag_buf_ptr(b: *mut tty_buffer, ofs: u32) -> *mut u8 {
    char_buf_ptr(b, ofs).wrapping_offset(unsafe { (*b).size as isize })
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

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_port_operations {
    carrier_raised: Option<unsafe extern "C" fn(*mut tty_port) -> bool>,
    dtr_rts: Option<unsafe extern "C" fn(*mut tty_port, bool)>,
    shutdown: Option<unsafe extern "C" fn(*mut tty_port)>,
    activate: Option<unsafe extern "C" fn(*mut tty_port, *mut tty_struct) -> i32>,
    destruct: Option<unsafe extern "C" fn(*mut tty_port)>,
}

impl tty_port_operations {
    const ZERO: Self = Self {
        carrier_raised: None,
        dtr_rts: None,
        shutdown: None,
        activate: None,
        destruct: None,
    };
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
    __slate_bits_0: __slate_bits::__SlateBits780U0,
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
fn tty_port_active(port: *const tty_port) -> bool {
    (unsafe { test_bit__2!(2i32, core::ptr::addr_of!((*port).iflags)) }) != 0
}

fn tty_port_set_active(port: *mut tty_port, val: bool) {
    unsafe {
        assign_bit!(2i32, core::ptr::addr_of_mut!((*port).iflags), val);
    }
}

fn tty_port_suspended(port: *const tty_port) -> bool {
    (unsafe { test_bit__2!(1i32, core::ptr::addr_of!((*port).iflags)) }) != 0
}

fn tty_port_set_suspended(port: *mut tty_port, val: bool) {
    unsafe {
        assign_bit!(1i32, core::ptr::addr_of_mut!((*port).iflags), val);
    }
}

fn tty_port_initialized(port: *const tty_port) -> bool {
    (unsafe { test_bit__2!(0i32, core::ptr::addr_of!((*port).iflags)) }) != 0
}

fn tty_port_set_initialized(port: *mut tty_port, val: bool) {
    unsafe {
        assign_bit!(0i32, core::ptr::addr_of_mut!((*port).iflags), val);
    }
}

fn tty_port_users(port: *mut tty_port) -> i32 {
    unsafe { (*port).count.wrapping_add((*port).blocked_open) }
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

fn tty_io_error(tty: *mut tty_struct) -> bool {
    (unsafe { test_bit!(TTY_IO_ERROR as i32, core::ptr::addr_of_mut!((*tty).flags)) })
        != 0
}

fn tty_throttled(tty: *mut tty_struct) -> bool {
    (unsafe { test_bit!(TTY_THROTTLED as i32, core::ptr::addr_of_mut!((*tty).flags)) })
        != 0
}

fn tty_insert_flip_char(port: *mut tty_port, mut ch: u8, mut flag: u8) -> u64 {
    let tb: *mut tty_buffer = unsafe { (*port).buf.tail };
    let mut change: bool = false;
    change = !unsafe { (*tb).flags } && (flag as i32) != TTY_NORMAL;
    if !change && unsafe { (*tb).used < (*tb).size } {
        if unsafe { (*tb).flags } {
            unsafe {
                *flag_buf_ptr(tb, (*tb).used) = flag;
            }
        }
        let __v0: u8 = ch;
        let __v1: u32 = unsafe { (*tb).used };
        unsafe {
            (*tb).used = __v1.wrapping_add(1);
            *char_buf_ptr(tb, __v1) = __v0;
        }
        return 1;
    }
    unsafe {
        __tty_insert_flip_string_flags(
            port,
            core::ptr::addr_of_mut!(ch) as *const u8,
            core::ptr::addr_of_mut!(flag) as *const u8,
            false,
            1u64,
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct nbcon_context {
    console: *mut console,
    spinwait_max_us: u32,
    prio: u32,
    __slate_bits_0: __slate_bits::__SlateBits798U0,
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

fn console_is_registered_locked(con: *const console) -> bool {
    lockdep_assert_console_list_lock_held();
    hlist_unhashed(unsafe { core::ptr::addr_of!((*con).node) }) == 0
}

fn console_is_registered(con: *const console) -> bool {
    let mut ret: bool = false;
    unsafe { console_list_lock() };
    ret = console_is_registered_locked(con);
    unsafe { console_list_unlock() };
    ret
}

fn devm_gpiod_get_optional(
    dev: *mut device,
    con_id: *const u8,
    flags: u32,
) -> *mut gpio_desc {
    core::ptr::null_mut::<gpio_desc>()
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_uart_write_wakeup: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_update_timeout: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_get_baud_rate: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_get_divisor: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_xchar_out: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_iotype_mmio: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_iotype_io: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_console_write: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_parse_earlycon: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_parse_options: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_set_options: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_suspend_port: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_resume_port: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_get_ioinfos: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_register_driver: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_unregister_driver: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_console_device: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {16} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_match_port: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_handle_dcd_change: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {18} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_handle_cts_change: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {19} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_insert_char: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {20} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_try_toggle_sysrq: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {21} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_uart_get_rs485_mode: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {22} ; .previous",
    sym uart_write_wakeup,
    sym uart_update_timeout,
    sym uart_get_baud_rate,
    sym uart_get_divisor,
    sym uart_xchar_out,
    sym uart_iotype_mmio,
    sym uart_iotype_io,
    sym uart_console_write,
    sym uart_parse_earlycon,
    sym uart_parse_options,
    sym uart_set_options,
    sym uart_suspend_port,
    sym uart_resume_port,
    sym uart_get_ioinfos,
    sym uart_register_driver,
    sym uart_unregister_driver,
    sym uart_console_device,
    sym uart_match_port,
    sym uart_handle_dcd_change,
    sym uart_handle_cts_change,
    sym uart_insert_char,
    sym uart_try_toggle_sysrq,
    sym uart_get_rs485_mode,
    options(att_syntax),
);

fn gpiod_set_value_cansleep(desc: *mut gpio_desc, value: i32) -> i32 {
    // GPIO can never have been requested
    let __ret_warn_on: i32 = !::slate_support::opaque_is_null(desc) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "503: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 503b - ., 3; .popsection\n# {0}",
                const 503i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_gpiod_set_value_cansleep_0,
                sym __slate_asm_string_gpiod_set_value_cansleep_1,
                const 442i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "504: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 504b - ., 4; .popsection\n# {0}",
                const 504i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    0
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

fn of_console_check(dn: *const device_node, name: *const u8, index: i32) -> bool {
    false
}

// Succeed if runtime PM is disabled
fn pm_runtime_put_noidle(dev: *mut device) {
    atomic_add_unless(
        unsafe { core::ptr::addr_of_mut!((*dev).power.usage_count) },
        -1i32,
        0i32,
    );
}

fn pm_runtime_active(dev: *mut device) -> bool {
    (unsafe { (*dev).power.runtime_status }) == RPM_ACTIVE
        || (unsafe { (*dev).power.__slate_bits_2.__get_disable_depth() as i32 }) != 0
}

fn pm_runtime_enabled(dev: *mut device) -> bool {
    (unsafe { (*dev).power.__slate_bits_2.__get_disable_depth() as i32 }) == 0
}

fn pm_runtime_mark_last_busy(dev: *mut device) {
    if !(__native_word!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_539() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__2!((*dev).power.last_busy, ktime_get_mono_fast_ns());
    }
}

fn pm_runtime_get(dev: *mut device) -> i32 {
    unsafe { __pm_runtime_resume(dev, RPM_GET_PUT | RPM_ASYNC) }
}

fn __pm_runtime_put_autosuspend(dev: *mut device) -> i32 {
    unsafe { __pm_runtime_suspend(dev, RPM_GET_PUT | RPM_ASYNC | RPM_AUTO) }
}

fn pm_runtime_put_autosuspend(dev: *mut device) -> i32 {
    pm_runtime_mark_last_busy(dev);
    __pm_runtime_put_autosuspend(dev)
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

#[repr(C)]
#[derive(Clone, Copy)]
struct serial_rs485 {
    flags: u32,
    delay_rts_before_send: u32,
    delay_rts_after_send: u32,
    __slate_anon_3: __SlateRecord_serial_h_161,
}

impl serial_rs485 {
    const ZERO: Self = Self {
        flags: 0u32,
        delay_rts_before_send: 0u32,
        delay_rts_after_send: 0u32,
        __slate_anon_3: __SlateRecord_serial_h_161::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct serial_iso7816 {
    flags: u32,
    tg: u32,
    sc_fi: u32,
    sc_di: u32,
    clk: u32,
    reserved: [u32; 5],
}

impl serial_iso7816 {
    const ZERO: Self = Self {
        flags: 0u32,
        tg: 0u32,
        sc_fi: 0u32,
        sc_di: 0u32,
        clk: 0u32,
        reserved: [0u32; 5],
    };
}

fn irq_canonicalize(irq: i32) -> i32 {
    if irq == 2 { 9 } else { irq }
}

fn enable_irq_wake(irq: u32) -> i32 {
    unsafe { irq_set_irq_wake(irq, 1u32) }
}

fn disable_irq_wake(irq: u32) -> i32 {
    unsafe { irq_set_irq_wake(irq, 0u32) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uart_ops {
    tx_empty: Option<unsafe extern "C" fn(*mut uart_port) -> u32>,
    set_mctrl: Option<unsafe extern "C" fn(*mut uart_port, u32)>,
    get_mctrl: Option<unsafe extern "C" fn(*mut uart_port) -> u32>,
    stop_tx: Option<unsafe extern "C" fn(*mut uart_port)>,
    start_tx: Option<unsafe extern "C" fn(*mut uart_port)>,
    throttle: Option<unsafe extern "C" fn(*mut uart_port)>,
    unthrottle: Option<unsafe extern "C" fn(*mut uart_port)>,
    send_xchar: Option<unsafe extern "C" fn(*mut uart_port, u8)>,
    stop_rx: Option<unsafe extern "C" fn(*mut uart_port)>,
    start_rx: Option<unsafe extern "C" fn(*mut uart_port)>,
    enable_ms: Option<unsafe extern "C" fn(*mut uart_port)>,
    break_ctl: Option<unsafe extern "C" fn(*mut uart_port, i32)>,
    startup: Option<unsafe extern "C" fn(*mut uart_port) -> i32>,
    shutdown: Option<unsafe extern "C" fn(*mut uart_port)>,
    flush_buffer: Option<unsafe extern "C" fn(*mut uart_port)>,
    set_termios: Option<unsafe extern "C" fn(*mut uart_port, *mut ktermios, *const ktermios)>,
    set_ldisc: Option<unsafe extern "C" fn(*mut uart_port, *mut ktermios)>,
    pm: Option<unsafe extern "C" fn(*mut uart_port, u32, u32)>,
    r#type: Option<unsafe extern "C" fn(*mut uart_port) -> *const u8>,
    release_port: Option<unsafe extern "C" fn(*mut uart_port)>,
    request_port: Option<unsafe extern "C" fn(*mut uart_port) -> i32>,
    config_port: Option<unsafe extern "C" fn(*mut uart_port, i32)>,
    verify_port: Option<unsafe extern "C" fn(*mut uart_port, *mut serial_struct) -> i32>,
    ioctl: Option<unsafe extern "C" fn(*mut uart_port, u32, u64) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uart_icount {
    cts: u32,
    dsr: u32,
    rng: u32,
    dcd: u32,
    rx: u32,
    tx: u32,
    frame: u32,
    overrun: u32,
    parity: u32,
    brk: u32,
    buf_overrun: u32,
}

impl uart_icount {
    const ZERO: Self = Self {
        cts: 0u32,
        dsr: 0u32,
        rng: 0u32,
        dcd: 0u32,
        rx: 0u32,
        tx: 0u32,
        frame: 0u32,
        overrun: 0u32,
        parity: 0u32,
        brk: 0u32,
        buf_overrun: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uart_port {
    lock: spinlock,
    iobase: u64,
    membase: *mut u8,
    serial_in: Option<unsafe extern "C" fn(*mut uart_port, u32) -> u32>,
    serial_out: Option<unsafe extern "C" fn(*mut uart_port, u32, u32)>,
    set_termios: Option<unsafe extern "C" fn(*mut uart_port, *mut ktermios, *const ktermios)>,
    set_ldisc: Option<unsafe extern "C" fn(*mut uart_port, *mut ktermios)>,
    get_mctrl: Option<unsafe extern "C" fn(*mut uart_port) -> u32>,
    set_mctrl: Option<unsafe extern "C" fn(*mut uart_port, u32)>,
    get_divisor: Option<unsafe extern "C" fn(*mut uart_port, u32, *mut u32) -> u32>,
    set_divisor: Option<unsafe extern "C" fn(*mut uart_port, u32, u32, u32)>,
    get_rxtrig: Option<unsafe extern "C" fn(*mut uart_port) -> i32>,
    set_rxtrig: Option<unsafe extern "C" fn(*mut uart_port, u8) -> i32>,
    startup: Option<unsafe extern "C" fn(*mut uart_port) -> i32>,
    shutdown: Option<unsafe extern "C" fn(*mut uart_port)>,
    throttle: Option<unsafe extern "C" fn(*mut uart_port)>,
    unthrottle: Option<unsafe extern "C" fn(*mut uart_port)>,
    break_ctl: Option<unsafe extern "C" fn(*mut uart_port, i32)>,
    handle_irq: Option<unsafe extern "C" fn(*mut uart_port) -> i32>,
    pm: Option<unsafe extern "C" fn(*mut uart_port, u32, u32)>,
    handle_break: Option<unsafe extern "C" fn(*mut uart_port)>,
    rs485_config: Option<unsafe extern "C" fn(*mut uart_port, *mut ktermios, *mut serial_rs485) -> i32>,
    iso7816_config: Option<unsafe extern "C" fn(*mut uart_port, *mut serial_iso7816) -> i32>,
    ctrl_id: u32,
    port_id: u32,
    irq: u32,
    irqflags: u64,
    uartclk: u32,
    fifosize: u32,
    x_char: u8,
    regshift: u8,
    quirks: u8,
    iotype: i32,
    read_status_mask: u32,
    ignore_status_mask: u32,
    state: *mut uart_state,
    icount: uart_icount,
    cons: *mut console,
    flags: u64,
    status: u32,
    hw_stopped: bool,
    cons_flow: bool,
    mctrl: u32,
    frame_time: u32,
    r#type: u32,
    ops: *const uart_ops,
    custom_divisor: u32,
    line: u32,
    minor: u32,
    mapbase: u64,
    mapsize: u64,
    dev: *mut device,
    port_dev: *mut serial_port_device,
    sysrq: u64,
    sysrq_ch: u8,
    has_sysrq: u8,
    sysrq_seq: u8,
    hub6: u8,
    suspended: u8,
    console_reinit: u8,
    name: *const u8,
    attr_group: *mut attribute_group,
    tty_groups: *mut *const attribute_group,
    rs485: serial_rs485,
    rs485_supported: serial_rs485,
    rs485_term_gpio: *mut gpio_desc,
    rs485_rx_during_tx_gpio: *mut gpio_desc,
    iso7816: serial_iso7816,
    private_data: *mut (),
}

fn __uart_port_lock_irqsave(up: *mut uart_port, flags: &mut u64) {
    unsafe {
        spin_lock_irqsave!(core::ptr::addr_of_mut!((*up).lock), *(flags as *mut u64));
    }
}

fn __uart_port_unlock_irqrestore(up: *mut uart_port, flags: u64) {
    spin_unlock_irqrestore(unsafe { core::ptr::addr_of_mut!((*up).lock) }, flags);
}

fn uart_port_set_cons(up: *mut uart_port, con: *mut console) {
    let mut flags: u64 = 0;
    __uart_port_lock_irqsave(up, &mut flags);
    unsafe {
        (*up).cons = con;
    }
    __uart_port_unlock_irqrestore(up, flags);
}

fn __uart_port_using_nbcon(up: *mut uart_port) -> bool {
    unsafe {
        lockdep_assert_held_once!(core::ptr::addr_of_mut!((*up).lock));
    }
    if likely!(!uart_console!(up)) != 0 {
        return false;
    }
    // @up->cons is only modified under the port lock. Therefore it is
    // certain that it cannot disappear here.
    //
    // @up->cons->node is added/removed from the console list under the
    // port lock. Therefore it is certain that the registration status
    // cannot change here, thus @up->cons->flags can be read directly.
    if hlist_unhashed_lockless(
        unsafe { core::ptr::addr_of_mut!((*(*up).cons).node) as *const hlist_node },
    ) != 0 || (unsafe { (*(*up).cons).flags as i32 }) & (CON_NBCON as i32) == 0
        || (unsafe { (*(*up).cons).write_atomic }) == None {
        return false;
    }
    true
}

fn __uart_port_nbcon_acquire(up: *mut uart_port) {
    if !__uart_port_using_nbcon(up) {
        return;
    }
    while !unsafe { nbcon_device_try_acquire((*up).cons) } {
        cpu_relax();
    }
}

fn __uart_port_nbcon_release(up: *mut uart_port) {
    if !__uart_port_using_nbcon(up) {
        return;
    }
    unsafe { nbcon_device_release((*up).cons) };
}

fn uart_port_lock_irq(up: *mut uart_port) {
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*up).lock) });
    __uart_port_nbcon_acquire(up);
}

fn uart_port_lock_irqsave(up: *mut uart_port, flags: *mut u64) {
    unsafe {
        spin_lock_irqsave!(core::ptr::addr_of_mut!((*up).lock), *flags);
    }
    __uart_port_nbcon_acquire(up);
}

fn uart_port_unlock_irq(up: *mut uart_port) {
    __uart_port_nbcon_release(up);
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*up).lock) });
}

fn uart_port_unlock_irqrestore(up: *mut uart_port, flags: u64) {
    __uart_port_nbcon_release(up);
    spin_unlock_irqrestore(unsafe { core::ptr::addr_of_mut!((*up).lock) }, flags);
}

#[inline(always)]
fn class_uart_port_lock_irq_destructor(p: *mut *mut uart_port) {
    let _T: *mut uart_port = unsafe { *p };
    uart_port_unlock_irq(_T);
}

#[inline(always)]
fn class_uart_port_lock_irq_constructor(_T: *mut uart_port) -> *mut uart_port {
    let mut __v0: *mut uart_port;
    uart_port_lock_irq(_T);
    __v0 = _T;
    let t: *mut uart_port = __v0;
    t
}

static class_uart_port_lock_irq_is_conditional: bool = false;

#[inline(always)]
fn class_uart_port_lock_irq_lock_ptr(_T: &*mut uart_port) -> *mut () {
    let mut _ptr: *mut () = (*_T as u64) as *mut ();
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

static class_uart_port_lock_irqsave_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_serial_core_h_803 {
    lock: *mut uart_port,
    flags: u64,
}

impl __SlateRecord_serial_core_h_803 {
    const ZERO: Self = Self {
        lock: core::ptr::null_mut(),
        flags: 0u64,
    };
}

#[inline(always)]
fn class_uart_port_lock_irqsave_destructor(_T: *mut __SlateRecord_serial_core_h_803) {
    unsafe { uart_port_unlock_irqrestore((*_T).lock, (*_T).flags) };
}

#[inline(always)]
fn class_uart_port_lock_irqsave_lock_ptr(
    _T: &__SlateRecord_serial_core_h_803,
) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut uart_port) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

#[inline(always)]
fn class_uart_port_lock_irqsave_constructor(
    l: *mut uart_port,
) -> __SlateRecord_serial_core_h_803 {
    let mut _t: __SlateRecord_serial_core_h_803 = __SlateRecord_serial_core_h_803 {
        lock: l,
        ..__SlateRecord_serial_core_h_803::ZERO
    };
    let _T: *mut __SlateRecord_serial_core_h_803 = core::ptr::addr_of_mut!(_t);
    unsafe { uart_port_lock_irqsave((*_T).lock, core::ptr::addr_of_mut!((*_T).flags)) };
    return _t;
}

fn serial_port_out(up: *mut uart_port, offset: i32, value: i32) {
    unsafe { (*up).serial_out.unwrap()(up, offset as u32, value as u32) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uart_state {
    port: tty_port,
    pm_state: u32,
    refcount: __SlateRecord_types_h_188,
    remove_wait: wait_queue_head,
    uart_port: *mut uart_port,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uart_driver {
    owner: *mut module,
    driver_name: *const u8,
    dev_name: *const u8,
    major: i32,
    minor: i32,
    nr: i32,
    cons: *mut console,
    state: *mut uart_state,
    tty_driver: *mut tty_driver,
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_get_baud_rate")]
extern "C" fn uart_get_baud_rate(
    port: *mut uart_port,
    termios: *mut ktermios,
    mut old: *const ktermios,
    min: u32,
    max: u32,
) -> u32 {
    let mut baud: u32 = 0;
    let mut altbaud: u32 = 0;
    let flags: u64 = (unsafe { (*port).flags }) & UPF_SPD_MASK;
    match flags {
        16 => {
            altbaud = 57600;
        }
        32 => {
            altbaud = 115200;
        }
        4096 => {
            altbaud = 230400;
        }
        4112 => {
            altbaud = 460800;
        }
        _ => {
            altbaud = 38400;
        }
    }
    for r#try in 0u32..2u32 {
        baud = unsafe { tty_termios_baud_rate(termios as *const ktermios) };
        // The spd_hi, spd_vhi, spd_shi, spd_warp kludge...
        // Die! Die! Die!
        if r#try == 0 && baud == 38400 {
            baud = altbaud;
        }
        // Special case: B0 rate.
        if baud == 0 {
            let mut __v1: u32;
            let __UNIQUE_ID_x__727: u32 = min;
            let __UNIQUE_ID_y__728: i32 = 9600;
            if __types_ok__5!(__UNIQUE_ID_x__727, __UNIQUE_ID_y__728) == 0 {
                unsafe { __compiletime_assert_729() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_x__727 > (__UNIQUE_ID_y__728 as u32) {
                __UNIQUE_ID_x__727
            } else {
                __UNIQUE_ID_y__728 as u32
            };
            return __v1;
        }
        if baud >= min && baud <= max {
            return baud;
        }
        // If the range cannot be met then try again with
        // the old baud rate if possible.
        unsafe {
            (*termios).c_cflag &= !CBAUD as u32;
        }
        if !::slate_support::opaque_is_null(old) {
            baud = unsafe { tty_termios_baud_rate(old) };
            unsafe { tty_termios_encode_baud_rate(termios, baud, baud) };
            old = core::ptr::null::<ktermios>();
            continue;
        }
        // As a last resort, if the range cannot be met then clip to
        // the nearest chip supported rate.
        if baud <= min {
            baud = min.wrapping_add(1);
        } else {
            baud = max.wrapping_sub(1);
        }
        unsafe { tty_termios_encode_baud_rate(termios, baud, baud) };
    }
    // Should never happen
    let __ret_warn_on: i32 = true as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "730: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 730b - ., 3; .popsection\n# {0}",
                const 730i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_uart_get_baud_rate_3,
                sym __slate_asm_string_uart_get_baud_rate_4,
                const 548i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "731: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 731b - ., 4; .popsection\n# {0}",
                const 731i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    0
}

fn uart_fifo_timeout(port: *mut uart_port) -> u64 {
    let mut __v0: u32;
    if !(__native_word__4!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_540() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*port).frame_time) as *const u32,
        )
    };
    let mut fifo_timeout: u64 = (__v0 as u64)
        .wrapping_mul(unsafe { (*port).fifosize as u64 });
    // Add .02 seconds of slop
    fifo_timeout = fifo_timeout.wrapping_add(20i64.wrapping_mul(NSEC_PER_MSEC) as u64);
    let mut __v1: u64;
    let __UNIQUE_ID_x__541: u64 = unsafe { nsecs_to_jiffies(fifo_timeout) };
    let __UNIQUE_ID_y__542: u64 = 1;
    if __types_ok__2!(__UNIQUE_ID_x__541, __UNIQUE_ID_y__542) == 0 {
        unsafe { __compiletime_assert_543() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = if __UNIQUE_ID_x__541 > __UNIQUE_ID_y__542 {
        __UNIQUE_ID_x__541
    } else {
        __UNIQUE_ID_y__542
    };
    __v1
}

fn uart_console_registered_locked(port: *mut uart_port) -> bool {
    uart_console!(port)
        && console_is_registered_locked(unsafe { (*port).cons as *const console })
}

fn uart_console_registered(port: *mut uart_port) -> bool {
    uart_console!(port)
        && console_is_registered(unsafe { (*port).cons as *const console })
}

fn uart_tx_stopped(port: *mut uart_port) -> i32 {
    let tty: *mut tty_struct = unsafe { (*(*port).state).port.tty };
    if !::slate_support::opaque_is_null(tty) && unsafe { (*tty).flow.stopped }
        || unsafe { (*port).hw_stopped } {
        return 1;
    }
    0
}

fn uart_cts_enabled(uport: *mut uart_port) -> bool {
    (unsafe { (*uport).status }) & UPSTAT_CTS_ENABLE != 0
}

fn uart_softcts_mode(uport: *mut uart_port) -> bool {
    let mask: u32 = UPSTAT_CTS_ENABLE | UPSTAT_AUTOCTS;
    (unsafe { (*uport).status }) & mask == UPSTAT_CTS_ENABLE
}

fn uart_cons_flow_enabled(uport: *const uart_port) -> bool {
    unsafe { (*uport).cons_flow }
}

fn uart_console_hwflow_active(uport: *mut uart_port) -> bool {
    let __v0: bool = uart_console!(uport)
        && (unsafe { (*uport).rs485.flags as u64 }) & SER_RS485_ENABLED!() == 0
        && uart_cons_flow_enabled(uport as *const uart_port);
    __v0 && uart_cts_enabled(uport)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_try_toggle_sysrq")]
extern "C" fn uart_try_toggle_sysrq(port: *mut uart_port, ch: u8) -> bool {
    let sysrq_toggle_seq_len: i32 = unsafe {
        strlen(core::ptr::addr_of!(sysrq_toggle_seq) as *const u8) as i32
    };
    if sysrq_toggle_seq_len == 0 {
        return false;
    }
    if ARRAY_SIZE__26!() >= ((U8_MAX as i32) as u64) {
        unsafe { __compiletime_assert_831() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (sysrq_toggle_seq[unsafe { (*port).sysrq_seq as usize }] as i32) != (ch as i32) {
        unsafe {
            (*port).sysrq_seq = 0;
        }
        return false;
    }
    let __v0: u8 = unsafe { ((*port).sysrq_seq as i32).wrapping_add(1) as u8 };
    unsafe {
        (*port).sysrq_seq = __v0;
    }
    if (__v0 as i32) < sysrq_toggle_seq_len {
        unsafe {
            (*port).sysrq = core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                .wrapping_add(SYSRQ_TIMEOUT!() as u64);
        }
        return true;
    }
    schedule_work(core::ptr::addr_of_mut!(sysrq_enable_work));
    unsafe {
        (*port).sysrq = 0;
    }
    true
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
struct static_call_mod {
    next: *mut static_call_mod,
    r#mod: *mut module,
    sites: *mut static_call_site,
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
    __slate_bits_0: __slate_bits::__SlateBits858U0,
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
    __slate_bits_0: __slate_bits::__SlateBits576U0,
    fbatch: folio_batch,
    index: u64,
    saved_err: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xattr_handler {
    name: *const u8,
    prefix: *const u8,
    flags: i32,
    list: Option<unsafe extern "C" fn(*mut dentry) -> bool>,
    get: Option<unsafe extern "C" fn(*const xattr_handler, *mut dentry, *mut inode, *const u8, *mut (), u64) -> i32>,
    set: Option<unsafe extern "C" fn(*const xattr_handler, *mut mnt_idmap, *mut dentry, *mut inode, *const u8, *const (), u64, i32) -> i32>,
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

fn irqd_is_wakeup_set(d: *mut irq_data) -> bool {
    __irqd_to_state!(d) & IRQD_WAKEUP_STATE != 0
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
struct serial_ctrl_device {
    dev: device,
    port_ida: ida,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct serial_port_device {
    dev: device,
    port: *mut uart_port,
    __slate_bits_0: __slate_bits::__SlateBits815U0,
}

fn hub6_match_port(port1: *const uart_port, port2: *const uart_port) -> bool {
    false
}

// for serial_state and serial_icounter_struct
// For hub6_match_port()
/// This is used to lock changes in serial line configuration.
static mut port_mutex: mutex = mutex {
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

/// lockdep: port->lock is initialized in two places, but we
///          want only one lock-class:
static mut port_lock_key: lock_class_key = unsafe { core::mem::zeroed() };

fn uart_dcd_enabled(uport: *mut uart_port) -> i32 {
    ((unsafe { (*uport).status }) & UPSTAT_DCD_ENABLE != 0) as i32
}

fn uart_port_ref(state: *mut uart_state) -> *mut uart_port {
    if atomic_add_unless(
        unsafe { core::ptr::addr_of_mut!((*state).refcount) },
        1i32,
        0i32,
    ) {
        return unsafe { (*state).uart_port };
    }
    core::ptr::null_mut::<uart_port>()
}

fn uart_port_deref(uport: *mut uart_port) {
    if atomic_dec_and_test(
        unsafe { core::ptr::addr_of_mut!((*(*uport).state).refcount) },
    ) {
        unsafe {
            wake_up!(core::ptr::addr_of_mut!((*(*uport).state).remove_wait));
        }
    }
}

fn uart_port_ref_lock(state: *mut uart_state, flags: &mut u64) -> *mut uart_port {
    let uport: *mut uart_port = uart_port_ref(state);
    if !::slate_support::opaque_is_null(uport) {
        uart_port_lock_irqsave(uport, flags as *mut u64);
    }
    uport
}

fn uart_port_unlock_deref(uport: *mut uart_port, flags: u64) {
    if !::slate_support::opaque_is_null(uport) {
        uart_port_unlock_irqrestore(uport, flags);
        uart_port_deref(uport);
    }
}

fn uart_port_check(state: *mut uart_state) -> *mut uart_port {
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*state).port.mutex));
    }
    unsafe { (*state).uart_port }
}

/// uart_write_wakeup - schedule write processing
/// @port: port to be processed
///
/// This routine is used by the interrupt handler to schedule processing in the
/// software interrupt portion of the driver. A driver is expected to call this
/// function when the number of characters in the transmit buffer have dropped
/// below a threshold.
///
/// Locking: @port->lock should be held
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_write_wakeup")]
extern "C" fn uart_write_wakeup(port: *mut uart_port) {
    let state: *mut uart_state = unsafe { (*port).state };
    // This means you called this function _after_ the port was
    // closed.  No cookie for you.
    if unlikely!(state.is_null()) != 0 {
        unsafe {
            core::arch::asm!(
                "722: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 722b - ., 3; .popsection\n# {0}",
                const 722i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_uart_write_wakeup_0,
                sym __slate_asm_string_uart_write_wakeup_1,
                const 121i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe { tty_port_tty_wakeup(core::ptr::addr_of_mut!((*state).port)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_write_wakeup_723: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port)>, *mut ()>(
        Some(uart_write_wakeup),
    )
};

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_stop")]
extern "C" fn uart_stop(tty: *mut tty_struct) {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut port: *mut uart_port = core::ptr::null_mut();
    let mut flags: u64 = 0;
    port = uart_port_ref_lock(state, &mut flags);
    if !::slate_support::opaque_is_null(port) {
        unsafe { (*(*port).ops).stop_tx.unwrap()(port) };
    }
    uart_port_unlock_deref(port, flags);
}

fn __uart_start(state: *mut uart_state) {
    let port: *mut uart_port = unsafe { (*state).uart_port };
    let mut port_dev: *mut serial_port_device = core::ptr::null_mut();
    let mut err: i32 = 0;
    if ::slate_support::opaque_is_null(port)
        || (unsafe { (*port).flags }) & UPF_DEAD!() != 0 || uart_tx_stopped(port) != 0 {
        return;
    }
    port_dev = unsafe { (*port).port_dev };
    // Increment the runtime PM usage count for the active check below
    err = pm_runtime_get(unsafe { core::ptr::addr_of_mut!((*port_dev).dev) });
    if err < 0 && err != EINPROGRESS.wrapping_neg() {
        pm_runtime_put_noidle(unsafe { core::ptr::addr_of_mut!((*port_dev).dev) });
        return;
    }
    // Start TX if enabled, and kick runtime PM. If the device is not
    // enabled, serial_port_runtime_resume() calls start_tx() again
    // after enabling the device.
    if !pm_runtime_enabled(unsafe { (*port).dev })
        || pm_runtime_active(unsafe { core::ptr::addr_of_mut!((*port_dev).dev) }) {
        unsafe { (*(*port).ops).start_tx.unwrap()(port) };
    }
    pm_runtime_mark_last_busy(unsafe { core::ptr::addr_of_mut!((*port_dev).dev) });
    pm_runtime_put_autosuspend(unsafe { core::ptr::addr_of_mut!((*port_dev).dev) });
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_start")]
extern "C" fn uart_start(tty: *mut tty_struct) {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut port: *mut uart_port = core::ptr::null_mut();
    let mut flags: u64 = 0;
    port = uart_port_ref_lock(state, &mut flags);
    __uart_start(state);
    uart_port_unlock_deref(port, flags);
}

fn uart_update_mctrl(port: *mut uart_port, set: u32, clear: u32) {
    let mut old: u32 = 0;
    let mut __UNIQUE_ID_guard_724: __SlateRecord_serial_core_h_803 = class_uart_port_lock_irqsave_constructor(
        port,
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_724) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_uart_port_lock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    old = unsafe { (*port).mctrl };
    unsafe {
        (*port).mctrl = old & !clear | set;
    }
    if old != unsafe { (*port).mctrl }
        && (unsafe { (*port).rs485.flags as u64 }) & SER_RS485_ENABLED!() == 0 {
        unsafe { (*(*port).ops).set_mctrl.unwrap()(port, (*port).mctrl) };
    }
}

fn uart_port_dtr_rts(uport: *mut uart_port, active: bool) {
    if active {
        uart_set_mctrl!(uport, TIOCM_DTR | TIOCM_RTS);
    } else {
        uart_clear_mctrl!(uport, TIOCM_DTR | TIOCM_RTS);
    }
}

/// Caller holds port mutex
fn uart_change_line_settings(
    tty: *mut tty_struct,
    state: *mut uart_state,
    old_termios: *const ktermios,
) {
    let uport: *mut uart_port = uart_port_check(state);
    let mut termios: *mut ktermios = core::ptr::null_mut();
    let mut old_hw_stopped: bool = false;
    // If we have no tty, termios, or the port does not exist,
    // then we can't set the parameters for this port.
    if ::slate_support::opaque_is_null(tty)
        || (unsafe { (*uport).r#type }) == (PORT_UNKNOWN as u32) {
        return;
    }
    termios = unsafe { core::ptr::addr_of_mut!((*tty).termios) };
    unsafe { (*(*uport).ops).set_termios.unwrap()(uport, termios, old_termios) };
    // Set modem status enables based on termios cflag
    let mut __UNIQUE_ID_guard_725: *mut uart_port = class_uart_port_lock_irq_constructor(
        uport,
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_725) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_uart_port_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    if (unsafe { (*termios).c_cflag }) & CRTSCTS != 0 {
        unsafe {
            (*uport).status |= UPSTAT_CTS_ENABLE;
        }
    } else {
        unsafe {
            (*uport).status &= !UPSTAT_CTS_ENABLE;
        }
    }
    if (unsafe { (*termios).c_cflag }) & (CLOCAL as u32) != 0 {
        unsafe {
            (*uport).status &= !UPSTAT_DCD_ENABLE;
        }
    } else {
        unsafe {
            (*uport).status |= UPSTAT_DCD_ENABLE;
        }
    }
    // reset sw-assisted CTS flow control based on (possibly) new mode
    old_hw_stopped = unsafe { (*uport).hw_stopped };
    unsafe {
        (*uport).hw_stopped = uart_softcts_mode(uport)
            && (*(*uport).ops).get_mctrl.unwrap()(uport) & (TIOCM_CTS as u32) == 0;
    }
    if (unsafe { (*uport).hw_stopped as i32 }) != (old_hw_stopped as i32) {
        if !old_hw_stopped {
            unsafe { (*(*uport).ops).stop_tx.unwrap()(uport) };
        } else {
            __uart_start(state);
        }
    }
}

fn uart_alloc_xmit_buf(port: *mut tty_port) -> i32 {
    let state: *mut uart_state = container_of!(port, uart_state);
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut flags: u64 = 0;
    let mut page: u64 = 0;
    // Initialise and allocate the transmit and temporary
    // buffer.
    let mut __v1: u64;
    let mut __v2: u64;
    let mut _res: u64 = 0;
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = unsafe {
            get_zeroed_page_noprof(
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            )
        };
        alloc_tag_restore!();
    } else {
        _res = unsafe {
            get_zeroed_page_noprof(
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            )
        };
    }
    __v2 = _res;
    __v1 = __v2;
    page = __v1;
    if page == 0 {
        return ENOMEM.wrapping_neg();
    }
    uport = uart_port_ref_lock(state, &mut flags);
    if ::slate_support::opaque_is_null(unsafe { (*state).port.xmit_buf }) {
        unsafe {
            (*state).port.xmit_buf = page as *mut u8;
            kfifo_init!(
                core::ptr::addr_of_mut!((*state).port.xmit_fifo),
                (*state).port.xmit_buf,
                PAGE_SIZE!()
            );
        }
        uart_port_unlock_deref(uport, flags);
    } else {
        uart_port_unlock_deref(uport, flags);
        // Do not free() the page under the port lock, see
        // uart_free_xmit_buf().
        free_page!(page);
    }
    0
}

fn uart_free_xmit_buf(port: *mut tty_port) {
    let state: *mut uart_state = container_of!(port, uart_state);
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut flags: u64 = 0;
    let mut xmit_buf: *mut u8 = core::ptr::null_mut();
    // Do not free() the transmit buffer page under the port lock since
    // this can create various circular locking scenarios. For instance,
    // console driver may need to allocate/free a debug object, which
    // can end up in printk() recursion.
    uport = uart_port_ref_lock(state, &mut flags);
    xmit_buf = unsafe { (*port).xmit_buf };
    unsafe {
        (*port).xmit_buf = core::ptr::null_mut::<u8>();
        INIT_KFIFO__2!((*port).xmit_fifo);
    }
    uart_port_unlock_deref(uport, flags);
    free_page!(xmit_buf as u64);
}

/// Startup the port.  This will be called once per open.  All calls
/// will be serialised by the per-port mutex.
fn uart_port_startup(
    tty: *mut tty_struct,
    state: *mut uart_state,
    init_hw: bool,
) -> i32 {
    let uport: *mut uart_port = uart_port_check(state);
    let mut retval: i32 = 0;
    if (unsafe { (*uport).r#type }) == (PORT_UNKNOWN as u32) {
        return 1;
    }
    // Make sure the device is in D0 state.
    uart_change_pm(state, UART_PM_STATE_ON);
    retval = uart_alloc_xmit_buf(unsafe { core::ptr::addr_of_mut!((*state).port) });
    if retval != 0 {
        return retval;
    }
    retval = unsafe { (*(*uport).ops).startup.unwrap()(uport) };
    if retval == 0 {
        if uart_console!(uport) && (unsafe { (*(*uport).cons).cflag }) != 0 {
            unsafe {
                (*tty).termios.c_cflag = (*(*uport).cons).cflag as u32;
                (*tty).termios.c_ispeed = (*(*uport).cons).ispeed;
                (*tty).termios.c_ospeed = (*(*uport).cons).ospeed;
                (*(*uport).cons).cflag = 0;
                (*(*uport).cons).ispeed = 0;
                (*(*uport).cons).ospeed = 0;
            }
        }
        // Initialise the hardware port settings.
        uart_change_line_settings(tty, state, core::ptr::null::<ktermios>());
        // Setup the RTS and DTR signals once the
        // port is open and ready to respond.
        if init_hw && C_BAUD!(tty) != 0 {
            uart_port_dtr_rts(uport, true);
        }
    }
    // This is to allow setserial on this port. People may want to set
    // port/irq/type and then reconfigure the port properly if it failed
    // now.
    if retval != 0 && unsafe { capable(CAP_SYS_ADMIN) } {
        return 1;
    }
    retval
}

fn uart_startup(tty: *mut tty_struct, state: *mut uart_state, init_hw: bool) -> i32 {
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut retval: i32 = 0;
    if !tty_port_initialized(port as *const tty_port) {
        retval = uart_port_startup(tty, state, init_hw);
        if retval != 0 {
            set_bit(
                TTY_IO_ERROR as i64,
                unsafe { core::ptr::addr_of_mut!((*tty).flags) },
            );
            return retval;
        }
    }
    uport = uart_port_check(state);
    if ::slate_support::opaque_is_null(uport) {
        return EIO.wrapping_neg();
    }
    unsafe { serial_base_port_startup(uport) };
    0
}

/// This routine will shutdown a serial port; interrupts are disabled, and
/// DTR is dropped if the hangup on close termio flag is on.  Calls to
/// uart_shutdown are serialised by the per-port semaphore.
///
/// uport == NULL if uart_port has already been removed
fn uart_shutdown(tty: *mut tty_struct, state: *mut uart_state) {
    let uport: *mut uart_port = uart_port_check(state);
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    // Set the TTY IO error marker
    if !::slate_support::opaque_is_null(tty) {
        set_bit(TTY_IO_ERROR as i64, unsafe { core::ptr::addr_of_mut!((*tty).flags) });
    }
    if !::slate_support::opaque_is_null(uport) {
        unsafe { serial_base_port_shutdown(uport) };
    }
    if tty_port_initialized(port as *const tty_port) {
        tty_port_set_initialized(port, false);
        // Turn off DTR and RTS early.
        if !::slate_support::opaque_is_null(uport) {
            if uart_console!(uport) && !::slate_support::opaque_is_null(tty) {
                unsafe {
                    (*(*uport).cons).cflag = (*tty).termios.c_cflag as i32;
                    (*(*uport).cons).ispeed = (*tty).termios.c_ispeed;
                    (*(*uport).cons).ospeed = (*tty).termios.c_ospeed;
                }
            }
            if ::slate_support::opaque_is_null(tty) || C_HUPCL!(tty) != 0 {
                uart_port_dtr_rts(uport, false);
            }
        }
        uart_port_shutdown(port);
    }
    // It's possible for shutdown to be called after suspend if we get
    // a DCD drop (hangup) at just the right time.  Clear suspended bit so
    // we don't try to resume a port that has been shutdown.
    tty_port_set_suspended(port, false);
    uart_free_xmit_buf(port);
}

/// uart_update_timeout - update per-port frame timing information
/// @port: uart_port structure describing the port
/// @cflag: termios cflag value
/// @baud: speed of the port
///
/// Set the @port frame timing information from which the FIFO timeout value is
/// derived. The @cflag value should reflect the actual hardware settings as
/// number of bits, parity, stop bits and baud rate is taken into account here.
///
/// Locking: caller is expected to take @port->lock
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_update_timeout")]
extern "C" fn uart_update_timeout(port: *mut uart_port, cflag: u32, baud: u32) {
    let mut temp: u64 = unsafe { tty_get_frame_size(cflag) as u64 };
    temp = temp.wrapping_mul(NSEC_PER_SEC as u64);
    let mut __v0: u64;
    let _tmp: u64 = baud as u64;
    __v0 = div64_u64(temp.wrapping_add(_tmp).wrapping_sub(1), _tmp);
    unsafe {
        (*port).frame_time = __v0 as u32;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_update_timeout_726: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port, u32, u32)>, *mut ()>(
        Some(uart_update_timeout),
    )
};

// uart_get_baud_rate - return baud rate for a particular port
// @port: uart_port structure describing the port in question.
// @termios: desired termios settings
// @old: old termios (or %NULL)
// @min: minimum acceptable baud rate
// @max: maximum acceptable baud rate
//
// Decode the termios structure into a numeric baud rate, taking account of the
// magic 38400 baud rate (with spd_* flags), and mapping the %B0 rate to 9600
// baud or min argument, whichever is greater.
//
// If the new baud rate is invalid, try the @old termios setting. If it's still
// invalid, clip to the nearest chip supported rate.
//
// The @termios structure is updated to reflect the baud rate we're actually
// going to be using. Don't do this for the case where B0 is requested ("hang
// up").
//
// Locking: caller dependent
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_get_baud_rate_732: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port, *mut ktermios, *const ktermios, u32, u32) -> u32>, *mut ()>(
        Some(uart_get_baud_rate),
    )
};

/// uart_get_divisor - return uart clock divisor
/// @port: uart_port structure describing the port
/// @baud: desired baud rate
///
/// Calculate the divisor (baud_base / baud) for the specified @baud,
/// appropriately rounded.
///
/// If 38400 baud and custom divisor is selected, return the custom divisor
/// instead.
///
/// Locking: caller dependent
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_get_divisor")]
extern "C" fn uart_get_divisor(port: *mut uart_port, baud: u32) -> u32 {
    let mut quot: u32 = 0;
    // Old custom speed handling.
    if baud == 38400 && (unsafe { (*port).flags }) & UPF_SPD_MASK == UPF_SPD_CUST {
        quot = unsafe { (*port).custom_divisor };
    } else {
        let mut __v0: u32;
        let __x: u32 = unsafe { (*port).uartclk };
        let __d: u32 = 16u32.wrapping_mul(baud);
        __v0 = if (-1i32 as u32) > 0 || (-1i32 as u32) > 0
            || ((__x > 0) as i32) == ((__d > 0) as i32) {
            __x.wrapping_add(__d / 2) / __d
        } else {
            __x.wrapping_sub(__d / 2) / __d
        };
        quot = __v0;
    }
    quot
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_get_divisor_733: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port, u32) -> u32>, *mut ()>(
        Some(uart_get_divisor),
    )
};

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_put_char")]
extern "C" fn uart_put_char(tty: *mut tty_struct, c: u8) -> i32 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut port: *mut uart_port = core::ptr::null_mut();
    let mut flags: u64 = 0;
    let mut ret: i32 = 0;
    port = uart_port_ref_lock(state, &mut flags);
    if ::slate_support::opaque_is_null(unsafe { (*state).port.xmit_buf }) {
        uart_port_unlock_deref(port, flags);
        return 0;
    }
    if !::slate_support::opaque_is_null(port) {
        let mut __v0: u32;
        let __tmp: *mut __SlateRecord_tty_port_h_118 = unsafe {
            core::ptr::addr_of_mut!((*state).port.xmit_fifo)
        };
        let mut __val: u8 = c;
        let mut __ret: u32 = 0;
        let __recsize: u64 = core::mem::size_of::<[u8; 0]>() as u64;
        let __kfifo: *mut __kfifo = unsafe {
            core::ptr::addr_of_mut!((*__tmp).__slate_anon_0.kfifo)
        };
        if __recsize != 0 {
            __ret = unsafe {
                __kfifo_in_r(
                    __kfifo,
                    core::ptr::addr_of!(__val) as *const (),
                    core::mem::size_of::<u8>() as u32,
                    __recsize,
                )
            };
        } else {
            __ret = !kfifo_is_full!(__tmp) as u32;
            if __ret != 0 {
                unsafe {
                    *if __is_kfifo_ptr!() {
                            (*__kfifo).data as *mut u8
                        } else {
                            (*__tmp).buf.as_mut_ptr()
                        }
                        .wrapping_offset(
                            ((*__kfifo).r#in & (*__tmp).__slate_anon_0.kfifo.mask)
                                as isize,
                        ) = *(core::ptr::addr_of!(__val) as *mut u8);
                }
                kcsan_wmb!();
                unsafe {
                    core::arch::asm!("", options(nostack, att_syntax));
                    (*__kfifo).r#in = (*__kfifo).r#in.wrapping_add(1);
                }
            }
        }
        __v0 = __ret;
        ret = __v0 as i32;
    }
    uart_port_unlock_deref(port, flags);
    ret
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_flush_chars")]
extern "C" fn uart_flush_chars(tty: *mut tty_struct) {
    uart_start(tty);
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_write")]
extern "C" fn uart_write(tty: *mut tty_struct, buf: *const u8, count: u64) -> i64 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut port: *mut uart_port = core::ptr::null_mut();
    let mut flags: u64 = 0;
    let mut ret: i32 = 0;
    // This means you called this function _after_ the port was
    // closed.  No cookie for you.
    let mut __v0: i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(state) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "734: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 734b - ., 3; .popsection\n# {0}",
                const 734i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_uart_write_1,
                sym __slate_asm_string_uart_write_2,
                const 618i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "735: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 735b - ., 4; .popsection\n# {0}",
                const 735i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EL3HLT.wrapping_neg() as i64;
    }
    port = uart_port_ref_lock(state, &mut flags);
    if ::slate_support::opaque_is_null(unsafe { (*state).port.xmit_buf }) {
        uart_port_unlock_deref(port, flags);
        return 0;
    }
    if !::slate_support::opaque_is_null(port) {
        ret = unsafe {
            kfifo_in!(core::ptr::addr_of_mut!((*state).port.xmit_fifo), buf, count)
                as i32
        };
    }
    __uart_start(state);
    uart_port_unlock_deref(port, flags);
    ret as i64
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_write_room")]
extern "C" fn uart_write_room(tty: *mut tty_struct) -> u32 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut port: *mut uart_port = core::ptr::null_mut();
    let mut flags: u64 = 0;
    let mut ret: u32 = 0;
    port = uart_port_ref_lock(state, &mut flags);
    if ::slate_support::opaque_is_null(unsafe { (*state).port.xmit_buf }) {
        ret = 0;
    } else {
        ret = unsafe { kfifo_avail!(core::ptr::addr_of_mut!((*state).port.xmit_fifo)) };
    }
    uart_port_unlock_deref(port, flags);
    ret
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_chars_in_buffer")]
extern "C" fn uart_chars_in_buffer(tty: *mut tty_struct) -> u32 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut port: *mut uart_port = core::ptr::null_mut();
    let mut flags: u64 = 0;
    let mut ret: u32 = 0;
    port = uart_port_ref_lock(state, &mut flags);
    ret = unsafe { kfifo_len!(core::ptr::addr_of_mut!((*state).port.xmit_fifo)) };
    uart_port_unlock_deref(port, flags);
    ret
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_flush_buffer")]
extern "C" fn uart_flush_buffer(tty: *mut tty_struct) {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut port: *mut uart_port = core::ptr::null_mut();
    let mut flags: u64 = 0;
    // This means you called this function _after_ the port was
    // closed.  No cookie for you.
    let mut __v0: i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(state) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "736: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 736b - ., 3; .popsection\n# {0}",
                const 736i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_uart_flush_buffer_1,
                sym __slate_asm_string_uart_flush_buffer_2,
                const 674i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "737: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 737b - ., 4; .popsection\n# {0}",
                const 737i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return;
    }
    unsafe {
        no_printk!(
            c"\x017uart_flush_buffer(%d) called\n".as_ptr() as *mut u8,
            (*tty).index
        );
    }
    port = uart_port_ref_lock(state, &mut flags);
    if ::slate_support::opaque_is_null(port) {
        return;
    }
    unsafe {
        kfifo_reset!(core::ptr::addr_of_mut!((*state).port.xmit_fifo));
    }
    if (unsafe { (*(*port).ops).flush_buffer }) != None {
        unsafe { (*(*port).ops).flush_buffer.unwrap()(port) };
    }
    uart_port_unlock_deref(port, flags);
    unsafe { tty_port_tty_wakeup(core::ptr::addr_of_mut!((*state).port)) };
}

/// This function performs low-level write of high-priority XON/XOFF
/// character and accounting for it.
///
/// Requires uart_port to implement .serial_out().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_xchar_out")]
extern "C" fn uart_xchar_out(uport: *mut uart_port, offset: i32) {
    serial_port_out(uport, offset, unsafe { (*uport).x_char as i32 });
    unsafe {
        (*uport).icount.tx = (*uport).icount.tx.wrapping_add(1);
        (*uport).x_char = 0;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_xchar_out_738: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port, i32)>, *mut ()>(
        Some(uart_xchar_out),
    )
};

/// This function is used to send a high-priority XON/XOFF character to
/// the device
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_send_xchar")]
extern "C" fn uart_send_xchar(tty: *mut tty_struct, ch: u8) {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut port: *mut uart_port = core::ptr::null_mut();
    port = uart_port_ref(state);
    if ::slate_support::opaque_is_null(port) {
        return;
    }
    if (unsafe { (*(*port).ops).send_xchar }) != None {
        unsafe { (*(*port).ops).send_xchar.unwrap()(port, ch) };
    } else {
        let mut __UNIQUE_ID_guard_739: __SlateRecord_serial_core_h_803 = class_uart_port_lock_irqsave_constructor(
            port,
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_739)
            as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_uart_port_lock_irqsave_destructor(
                __slate_cleanup_ptr_0 as *mut _,
            ),
        );
        unsafe {
            (*port).x_char = ch;
        }
        if ch != 0 {
            unsafe { (*(*port).ops).start_tx.unwrap()(port) };
        }
    }
    uart_port_deref(port);
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_throttle")]
extern "C" fn uart_throttle(tty: *mut tty_struct) {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut mask: u32 = UPSTAT_SYNC_FIFO;
    let mut port: *mut uart_port = core::ptr::null_mut();
    port = uart_port_ref(state);
    if ::slate_support::opaque_is_null(port) {
        return;
    }
    if I_IXOFF!(tty) != 0 {
        mask |= UPSTAT_AUTOXOFF;
    }
    if C_CRTSCTS!(tty) != 0 {
        mask |= UPSTAT_AUTORTS;
    }
    if (unsafe { (*port).status }) & mask != 0 {
        unsafe { (*(*port).ops).throttle.unwrap()(port) };
        mask &= !unsafe { (*port).status };
    }
    if mask & UPSTAT_AUTORTS != 0 {
        uart_clear_mctrl!(port, TIOCM_RTS);
    }
    if mask & UPSTAT_AUTOXOFF != 0 {
        uart_send_xchar(tty, STOP_CHAR!(tty));
    }
    uart_port_deref(port);
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_unthrottle")]
extern "C" fn uart_unthrottle(tty: *mut tty_struct) {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut mask: u32 = UPSTAT_SYNC_FIFO;
    let mut port: *mut uart_port = core::ptr::null_mut();
    port = uart_port_ref(state);
    if ::slate_support::opaque_is_null(port) {
        return;
    }
    if I_IXOFF!(tty) != 0 {
        mask |= UPSTAT_AUTOXOFF;
    }
    if C_CRTSCTS!(tty) != 0 {
        mask |= UPSTAT_AUTORTS;
    }
    if (unsafe { (*port).status }) & mask != 0 {
        unsafe { (*(*port).ops).unthrottle.unwrap()(port) };
        mask &= !unsafe { (*port).status };
    }
    if mask & UPSTAT_AUTORTS != 0 {
        uart_set_mctrl!(port, TIOCM_RTS);
    }
    if mask & UPSTAT_AUTOXOFF != 0 {
        uart_send_xchar(tty, START_CHAR!(tty));
    }
    uart_port_deref(port);
}

fn uart_get_info(port: *mut tty_port, retinfo: *mut serial_struct) -> i32 {
    let mut __slate_compound_1: serial_struct = unsafe { core::mem::zeroed() };
    let state: *mut uart_state = container_of!(port, uart_state);
    let mut uport: *mut uart_port = core::ptr::null_mut();
    // Initialize structure in case we error out later to prevent any stack info leakage.
    unsafe {
        *retinfo = *{
            __slate_compound_1 = {
                let mut __t0: serial_struct = core::mem::zeroed();
                __t0
            };
            core::ptr::addr_of_mut!(__slate_compound_1)
        };
    }
    // Ensure the state we copy is consistent and no hardware changes
    // occur as we go
    let mut __UNIQUE_ID_guard_740: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_740) as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_2 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_741: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_741)
        as *mut _;
    let __slate_cleanup_3 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_3 as *mut _),
    );
    uport = uart_port_check(state);
    if ::slate_support::opaque_is_null(uport) {
        return ENODEV.wrapping_neg();
    }
    unsafe {
        (*retinfo).r#type = (*uport).r#type as i32;
        (*retinfo).line = (*uport).line as i32;
        (*retinfo).port = (*uport).iobase as u32;
    }
    if ((const { core::mem::size_of::<i64>() }) as u64)
        .wrapping_sub((const { core::mem::size_of::<i32>() }) as u64)
        .wrapping_mul(8) != 0 {
        unsafe {
            (*retinfo).port_high = (((*uport).iobase as i64)
                >> (core::mem::size_of::<i64>() as u64)
                    .wrapping_sub(core::mem::size_of::<i32>() as u64)
                    .wrapping_mul(8)) as u32;
        }
    }
    unsafe {
        (*retinfo).irq = (*uport).irq as i32;
        (*retinfo).flags = (*uport).flags as i32;
        (*retinfo).xmit_fifo_size = (*uport).fifosize as i32;
        (*retinfo).baud_base = ((*uport).uartclk / 16) as i32;
        (*retinfo).close_delay = (jiffies_to_msecs((*port).close_delay as u64) / 10)
            as u16;
    }
    let __v4: u32 = if (unsafe { (*port).closing_wait })
        == (ASYNC_CLOSING_WAIT_NONE as u32) {
        ASYNC_CLOSING_WAIT_NONE as u32
    } else {
        jiffies_to_msecs(unsafe { (*port).closing_wait as u64 }) / 10
    };
    unsafe {
        (*retinfo).closing_wait = __v4 as u16;
        (*retinfo).custom_divisor = (*uport).custom_divisor as i32;
        (*retinfo).hub6 = (*uport).hub6 as i32;
        (*retinfo).io_type = (*uport).iotype as u8;
        (*retinfo).iomem_reg_shift = (*uport).regshift as u16;
        (*retinfo).iomem_base = (((*uport).mapbase as u64) as *mut ()) as *mut u8;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_get_info_user")]
extern "C" fn uart_get_info_user(tty: *mut tty_struct, ss: *mut serial_struct) -> i32 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    if uart_get_info(port, ss) < 0 { EIO.wrapping_neg() } else { 0 }
}

fn uart_change_port(
    uport: *mut uart_port,
    new_info: *const serial_struct,
    new_port: u64,
) -> i32 {
    let mut old_iobase: u64 = 0;
    let mut old_mapbase: u64 = 0;
    let mut old_type: u32 = 0;
    let mut old_iotype: u32 = 0;
    let mut old_hub6: u32 = 0;
    let mut old_shift: u32 = 0;
    let mut retval: i32 = 0;
    old_iobase = unsafe { (*uport).iobase };
    old_mapbase = unsafe { (*uport).mapbase };
    old_type = unsafe { (*uport).r#type };
    old_hub6 = unsafe { (*uport).hub6 as u32 };
    old_iotype = unsafe { (*uport).iotype as u32 };
    old_shift = unsafe { (*uport).regshift as u32 };
    if old_type != (PORT_UNKNOWN as u32)
        && (unsafe { (*(*uport).ops).release_port }) != None {
        unsafe { (*(*uport).ops).release_port.unwrap()(uport) };
    }
    unsafe {
        (*uport).iobase = new_port;
        (*uport).r#type = (*new_info).r#type as u32;
        (*uport).hub6 = (*new_info).hub6 as u8;
        (*uport).iotype = (*new_info).io_type as i32;
        (*uport).regshift = (*new_info).iomem_reg_shift as u8;
        (*uport).mapbase = (*new_info).iomem_base as u64;
    }
    if (unsafe { (*uport).r#type }) == (PORT_UNKNOWN as u32)
        || (unsafe { (*(*uport).ops).request_port }) == None {
        return 0;
    }
    retval = unsafe { (*(*uport).ops).request_port.unwrap()(uport) };
    if retval == 0 {
        return 0;
    } // succeeded => done
    // If we fail to request resources for the new port, try to restore the
    // old settings.
    unsafe {
        (*uport).iobase = old_iobase;
        (*uport).r#type = old_type;
        (*uport).hub6 = old_hub6 as u8;
        (*uport).iotype = old_iotype as i32;
        (*uport).regshift = old_shift as u8;
        (*uport).mapbase = old_mapbase;
    }
    if old_type == (PORT_UNKNOWN as u32) {
        return retval;
    }
    retval = unsafe { (*(*uport).ops).request_port.unwrap()(uport) };
    // If we failed to restore the old settings, we fail like this.
    if retval != 0 {
        unsafe {
            (*uport).r#type = PORT_UNKNOWN as u32;
        }
    }
    // We failed anyway.
    EBUSY.wrapping_neg()
}

fn uart_set_info(
    tty: *mut tty_struct,
    port: *mut tty_port,
    state: *mut uart_state,
    new_info: *mut serial_struct,
) -> i32 {
    let uport: *mut uart_port = uart_port_check(state);
    let mut new_port: u64 = 0;
    let mut old_custom_divisor: u32 = 0;
    let mut close_delay: u32 = 0;
    let mut closing_wait: u32 = 0;
    let mut change_irq: bool = false;
    let mut change_port: bool = false;
    let mut old_flags: u64 = 0;
    let mut new_flags: u64 = 0;
    let mut retval: i32 = 0;
    if ::slate_support::opaque_is_null(uport) || tty_io_error(tty) {
        return EIO.wrapping_neg();
    }
    new_port = unsafe { (*new_info).port as u64 };
    if ((const { core::mem::size_of::<i64>() }) as u64)
        .wrapping_sub((const { core::mem::size_of::<i32>() }) as u64)
        .wrapping_mul(8) != 0 {
        new_port = new_port
            .wrapping_add(
                (unsafe { (*new_info).port_high as u64 })
                    << (core::mem::size_of::<i64>() as u64)
                        .wrapping_sub(core::mem::size_of::<i32>() as u64)
                        .wrapping_mul(8),
            );
    }
    unsafe {
        (*new_info).irq = irq_canonicalize((*new_info).irq);
    }
    close_delay = msecs_to_jiffies(
        unsafe { ((*new_info).close_delay as i32).wrapping_mul(10) as u32 },
    ) as u32;
    let __v0: u64 = if (unsafe { (*new_info).closing_wait as i32 })
        == ASYNC_CLOSING_WAIT_NONE {
        ASYNC_CLOSING_WAIT_NONE as u64
    } else {
        msecs_to_jiffies(
            unsafe { ((*new_info).closing_wait as i32).wrapping_mul(10) as u32 },
        )
    };
    closing_wait = __v0 as u32;
    change_irq = (unsafe { (*uport).flags }) & UPF_FIXED_PORT!() == 0
        && unsafe { ((*new_info).irq as u32) != (*uport).irq };
    // Since changing the 'type' of the port changes its resource
    // allocations, we should treat type changes the same as
    // IO port changes.
    change_port = (unsafe { (*uport).flags }) & UPF_FIXED_PORT!() == 0
        && (new_port != unsafe { (*uport).iobase }
            || unsafe { ((*new_info).iomem_base as u64) != (*uport).mapbase }
            || unsafe { (*new_info).hub6 != ((*uport).hub6 as i32) }
            || unsafe { ((*new_info).io_type as i32) != (*uport).iotype }
            || unsafe {
                ((*new_info).iomem_reg_shift as i32) != ((*uport).regshift as i32)
            } || unsafe { ((*new_info).r#type as u32) != (*uport).r#type });
    old_flags = unsafe { (*uport).flags };
    new_flags = unsafe { (*new_info).flags as u64 };
    old_custom_divisor = unsafe { (*uport).custom_divisor };
    if (unsafe { (*uport).flags }) & UPF_FIXED_PORT!() == 0 {
        let uartclk: u32 = unsafe { (*new_info).baud_base.wrapping_mul(16) as u32 };
        // check needs to be done here before other settings made
        if uartclk == 0 {
            return EINVAL.wrapping_neg();
        }
    }
    if !unsafe { capable(CAP_SYS_ADMIN) } {
        if change_irq || change_port
            || (unsafe { (*new_info).baud_base as u32 })
                != (unsafe { (*uport).uartclk }) / 16
            || close_delay != unsafe { (*port).close_delay }
            || closing_wait != unsafe { (*port).closing_wait }
            || (unsafe { (*new_info).xmit_fifo_size }) != 0
                && unsafe { ((*new_info).xmit_fifo_size as u32) != (*uport).fifosize }
            || (new_flags ^ old_flags) & !UPF_USR_MASK != 0 {
            return EPERM.wrapping_neg();
        }
        unsafe {
            (*uport).flags = (*uport).flags & !UPF_USR_MASK | new_flags & UPF_USR_MASK;
            (*uport).custom_divisor = (*new_info).custom_divisor as u32;
        }
    } else {
        if change_irq || change_port {
            retval = unsafe { security_locked_down(LOCKDOWN_TIOCSSERIAL) };
            if retval != 0 {
                return retval;
            }
        }
        // Ask the low level driver to verify the settings.
        if (unsafe { (*(*uport).ops).verify_port }) != None {
            retval = unsafe { (*(*uport).ops).verify_port.unwrap()(uport, new_info) };
            if retval != 0 {
                return retval;
            }
        }
        if (unsafe { ((*new_info).irq as u32) >= irq_get_nr_irqs() })
            || (unsafe { (*new_info).irq }) < 0
            || (unsafe { (*new_info).baud_base }) < 9600 {
            return EINVAL.wrapping_neg();
        }
        if change_port || change_irq {
            // Make sure that we are the sole user of this port.
            if tty_port_users(port) > 1 {
                return EBUSY.wrapping_neg();
            }
            // We need to shutdown the serial port at the old
            // port/type/irq combination.
            uart_shutdown(tty, state);
        }
        if change_port {
            retval = uart_change_port(uport, new_info as *const serial_struct, new_port);
            if retval != 0 {
                return retval;
            }
        }
        if change_irq {
            unsafe {
                (*uport).irq = (*new_info).irq as u32;
            }
        }
        if (unsafe { (*uport).flags }) & UPF_FIXED_PORT!() == 0 {
            unsafe {
                (*uport).uartclk = (*new_info).baud_base.wrapping_mul(16) as u32;
            }
        }
        unsafe {
            (*uport).flags = (*uport).flags & !UPF_CHANGE_MASK
                | new_flags & UPF_CHANGE_MASK;
            (*uport).custom_divisor = (*new_info).custom_divisor as u32;
            (*port).close_delay = close_delay;
            (*port).closing_wait = closing_wait;
        }
        if (unsafe { (*new_info).xmit_fifo_size }) != 0 {
            unsafe {
                (*uport).fifosize = (*new_info).xmit_fifo_size as u32;
            }
        }
    }
    if (unsafe { (*uport).r#type }) == (PORT_UNKNOWN as u32) {
        return 0;
    }
    if tty_port_initialized(port as *const tty_port) {
        if (old_flags ^ unsafe { (*uport).flags }) & UPF_SPD_MASK != 0
            || old_custom_divisor != unsafe { (*uport).custom_divisor } {
            // If they're setting up a custom divisor or speed,
            // instead of clearing it, then bitch about it.
            if (unsafe { (*uport).flags }) & UPF_SPD_MASK != 0 {
                if __ratelimit__7!(core::ptr::addr_of_mut!(_rs__1013)) != 0 {
                    unsafe {
                        dev_printk_index_wrap__6!(
                            (*uport).dev,
                            c"%s sets custom speed on %s. This is deprecated.\n".as_ptr()
                                as *mut u8,
                            (*get_current()).comm.as_mut_ptr(),
                            tty_name((*port).tty as *const tty_struct)
                        );
                    }
                }
            }
            uart_change_line_settings(tty, state, core::ptr::null::<ktermios>());
        }
        return 0;
    }
    retval = uart_startup(tty, state, true);
    if retval < 0 {
        return retval;
    }
    if retval == 0 {
        tty_port_set_initialized(port, true);
    }
    0
}

static mut _rs__1013: ratelimit_state = ratelimit_state {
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

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_set_info_user")]
extern "C" fn uart_set_info_user(tty: *mut tty_struct, ss: *mut serial_struct) -> i32 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut __UNIQUE_ID_guard_742: __SlateRecord_rwsem_h_270 = class_rwsem_write_constructor(
        unsafe { core::ptr::addr_of_mut!((*tty).termios_rwsem) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_742) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_rwsem_write_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_743: *mut __SlateRecord_rwsem_h_270 = unsafe {
        ((core::ptr::addr_of_mut!((*tty).termios_rwsem) as u64) as *mut ())
            as *mut __SlateRecord_rwsem_h_270
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_743)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_rwsem_write_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    // This semaphore protects port->count.  It is also
    // very useful to prevent opens.  Also, take the
    // port configuration semaphore to make sure that a
    // module insertion/removal doesn't change anything
    // under us.
    let mut __UNIQUE_ID_guard_744: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_744) as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_2 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_745: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_745)
        as *mut _;
    let __slate_cleanup_3 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_3 as *mut _),
    );
    uart_set_info(tty, port, state, ss)
}

/// uart_get_lsr_info - get line status register info
/// @tty: tty associated with the UART
/// @state: UART being queried
/// @value: returned modem value
fn uart_get_lsr_info(
    tty: *mut tty_struct,
    state: *mut uart_state,
    value: *mut u32,
) -> i32 {
    let uport: *mut uart_port = uart_port_check(state);
    let mut result: u32 = 0;
    result = unsafe { (*(*uport).ops).tx_empty.unwrap()(uport) };
    // If we're about to load something into the transmit
    // register, we'll pretend the transmitter isn't empty to
    // avoid a race condition (depending on when the transmit
    // interrupt happens).
    if (unsafe { (*uport).x_char }) != 0
        || {
            let mut __v0: bool;
            let __tmpq: *mut __SlateRecord_tty_port_h_118 = unsafe {
                core::ptr::addr_of_mut!((*state).port.xmit_fifo)
            };
            __v0 = unsafe {
                (*__tmpq).__slate_anon_0.kfifo.r#in == (*__tmpq).__slate_anon_0.kfifo.out
            };
            !__v0 && uart_tx_stopped(uport) == 0
        } {
        result &= !TIOCSER_TEMT as u32;
    }
    let mut __v1: i64;
    might_fault();
    let mut __v2: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: u32 = 0;
    let mut __x: u32 = result;
    let __ptr: *mut u32 = value;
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
    instrument_put_user__2!(__x, __ptr);
    __v2 = __ret_pu as i64;
    __v1 = __v2;
    __v1 as i32
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_tiocmget")]
extern "C" fn uart_tiocmget(tty: *mut tty_struct) -> i32 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut __UNIQUE_ID_guard_746: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_746) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_747: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_747)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    uport = uart_port_check(state);
    if ::slate_support::opaque_is_null(uport) || tty_io_error(tty) {
        return EIO.wrapping_neg();
    }
    let mut __UNIQUE_ID_guard_748: *mut uart_port = class_uart_port_lock_irq_constructor(
        uport,
    );
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_748) as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || class_uart_port_lock_irq_destructor(__slate_cleanup_ptr_2 as *mut _),
    );
    unsafe { ((*uport).mctrl | (*(*uport).ops).get_mctrl.unwrap()(uport)) as i32 }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_tiocmset")]
extern "C" fn uart_tiocmset(tty: *mut tty_struct, set: u32, clear: u32) -> i32 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut __UNIQUE_ID_guard_749: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_749) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_750: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_750)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    uport = uart_port_check(state);
    if ::slate_support::opaque_is_null(uport) || tty_io_error(tty) {
        return EIO.wrapping_neg();
    }
    uart_update_mctrl(uport, set, clear);
    0
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_break_ctl")]
extern "C" fn uart_break_ctl(tty: *mut tty_struct, break_state: i32) -> i32 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut __UNIQUE_ID_guard_751: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_751) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_752: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_752)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    uport = uart_port_check(state);
    if ::slate_support::opaque_is_null(uport) || tty_io_error(tty) {
        return EIO.wrapping_neg();
    }
    if (unsafe { (*uport).r#type }) != (PORT_UNKNOWN as u32)
        && (unsafe { (*(*uport).ops).break_ctl }) != None {
        unsafe { (*(*uport).ops).break_ctl.unwrap()(uport, break_state) };
    }
    0
}

fn uart_do_autoconfig(tty: *mut tty_struct, state: *mut uart_state) -> i32 {
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut flags: i32 = 0;
    let mut ret: i32 = 0;
    if !unsafe { capable(CAP_SYS_ADMIN) } {
        return EPERM.wrapping_neg();
    }
    // Take the per-port semaphore.  This prevents count from
    // changing, and hence any extra opens of the port while
    // we're auto-configuring.
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_intr_constructor(
            unsafe { core::ptr::addr_of_mut!((*port).mutex) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_intr_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_754: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
                as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_754)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_intr_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        loop {
            if ::slate_support::opaque_is_null(class_mutex_intr_lock_ptr(&scope)) {
                if !__is_cond_ptr__11!() {
                    unsafe { __compiletime_assert_755() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                return ERESTARTSYS.wrapping_neg();
                break;
            } else {
                uport = uart_port_check(state);
                if ::slate_support::opaque_is_null(uport) || tty_io_error(tty) {
                    return EIO.wrapping_neg();
                }
                if tty_port_users(port) != 1 {
                    return EBUSY.wrapping_neg();
                }
                uart_shutdown(tty, state);
                // If we already have a port type configured,
                // we must release its resources.
                if (unsafe { (*uport).r#type }) != (PORT_UNKNOWN as u32)
                    && (unsafe { (*(*uport).ops).release_port }) != None {
                    unsafe { (*(*uport).ops).release_port.unwrap()(uport) };
                }
                flags = UART_CONFIG_TYPE;
                if (unsafe { (*uport).flags }) & UPF_AUTO_IRQ != 0 {
                    flags |= UART_CONFIG_IRQ;
                }
                // This will claim the ports resources if
                // a port is found.
                unsafe { (*(*uport).ops).config_port.unwrap()(uport, flags) };
                ret = uart_startup(tty, state, true);
                if ret < 0 {
                    return ret;
                }
                if ret > 0 {
                    return 0;
                }
                tty_port_set_initialized(port, true);
            }
            break;
        }
    }
    0
}

fn uart_enable_ms(uport: *mut uart_port) {
    // Force modem status interrupts on
    if (unsafe { (*(*uport).ops).enable_ms }) != None {
        unsafe { (*(*uport).ops).enable_ms.unwrap()(uport) };
    }
}

// Wait for any of the 4 modem inputs (DCD,RI,DSR,CTS) to change
// - mask passed in arg for lines of interest
//   (use |'ed TIOCM_RNG/DSR/CD/CTS for masking)
// Caller should use TIOCGICOUNT to see which one it was
//
// FIXME: This wants extracting into a common all driver implementation
// of TIOCMWAIT using tty_port.
fn uart_wait_modem_status(
    tty: *mut tty_struct,
    state: *mut uart_state,
    arg: u64,
) -> i32 {
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut wait: wait_queue_entry = {
        let mut __t0: wait_queue_entry = unsafe { core::mem::zeroed() };
        __t0.private = get_current() as *mut ();
        __t0.func = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut wait_queue_entry, u32, i32, *mut ()) -> i32>>(
                default_wake_function as *const (),
            )
        };
        __t0.entry = list_head {
            next: core::ptr::null_mut::<list_head>(),
            prev: core::ptr::null_mut::<list_head>(),
        };
        __t0
    };
    let mut cprev: uart_icount = uart_icount::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cprev) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 44usize) };
    }
    let mut cnow: uart_icount = uart_icount::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cnow) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 44usize) };
    }
    let mut ret: i32 = 0;
    // note the counters on entry
    uport = uart_port_ref(state);
    if ::slate_support::opaque_is_null(uport) {
        return EIO.wrapping_neg();
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*port).mutex)) };
    if tty_io_error(tty) {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!((*port).mutex)) };
        ret = EIO.wrapping_neg();
    } else {
        uart_port_lock_irq(uport);
        unsafe {
            memcpy(
                core::ptr::addr_of_mut!(cprev) as *mut (),
                core::ptr::addr_of_mut!((*uport).icount) as *const (),
                core::mem::size_of::<uart_icount>() as u64,
            )
        };
        uart_enable_ms(uport);
        uart_port_unlock_irq(uport);
        unsafe { mutex_unlock(core::ptr::addr_of_mut!((*port).mutex)) };
        unsafe {
            add_wait_queue(
                core::ptr::addr_of_mut!((*port).delta_msr_wait),
                core::ptr::addr_of_mut!(wait),
            )
        };
        loop {
            debug_normal_state_change!();
            trace_set_current_state!(0x00000001i32);
            kcsan_mb!();
            let __ai_ptr: *mut u32 = unsafe {
                core::ptr::addr_of_mut!((*get_current()).__state)
            };
            kcsan_mb!();
            instrument_atomic_read_write(
                __ai_ptr as *const (),
                core::mem::size_of::<u32>() as u64,
            );
            let mut __v2: u32;
            let mut __ret: u32 = 0x00000001;
            match (const { core::mem::size_of::<u32>() }) as u64 {
                1 => {
                    unsafe {
                        core::arch::asm!(
                            "xchgb {0:l}, ({1:r})",
                            inlateout(reg) __ret => __ret,
                            in(reg) __ai_ptr,
                            options(nostack, att_syntax),
                        );
                    }
                }
                2 => {
                    unsafe {
                        core::arch::asm!(
                            "xchgw {0:x}, ({1:r})",
                            inlateout(reg) __ret => __ret,
                            in(reg) __ai_ptr,
                            options(nostack, att_syntax),
                        );
                    }
                }
                4 => {
                    unsafe {
                        core::arch::asm!(
                            "xchgl {0:e}, ({1:r})",
                            inlateout(reg) __ret => __ret,
                            in(reg) __ai_ptr,
                            options(nostack, att_syntax),
                        );
                    }
                }
                8 => {
                    unsafe {
                        core::arch::asm!(
                            "xchgq {0:r}, ({1:r})",
                            inlateout(reg) __ret => __ret,
                            in(reg) __ai_ptr,
                            options(nostack, att_syntax),
                        );
                    }
                }
                _ => {
                    unsafe { __xchg_wrong_size() };
                }
            }
            __v2 = __ret;
            uart_port_lock_irq(uport);
            unsafe {
                memcpy(
                    core::ptr::addr_of_mut!(cnow) as *mut (),
                    core::ptr::addr_of_mut!((*uport).icount) as *const (),
                    core::mem::size_of::<uart_icount>() as u64,
                )
            };
            uart_port_unlock_irq(uport);
            if arg & (TIOCM_RNG as u64) != 0 && cnow.rng != cprev.rng
                || arg & (TIOCM_DSR as u64) != 0 && cnow.dsr != cprev.dsr
                || arg & (TIOCM_CD as u64) != 0 && cnow.dcd != cprev.dcd
                || arg & (TIOCM_CTS as u64) != 0 && cnow.cts != cprev.cts {
                ret = 0;
                break;
            }
            if tty_io_error(tty) {
                ret = EIO.wrapping_neg();
                break;
            }
            unsafe { schedule() };
            // see if a signal did it
            if signal_pending(get_current()) != 0 {
                ret = ERESTARTSYS.wrapping_neg();
                break;
            }
            cprev = cnow;
        }
        debug_normal_state_change!();
        trace_set_current_state!(0x00000000i32);
        unsafe {
            __WRITE_ONCE__3!((*get_current()).__state, 0x00000000i32);
        }
        unsafe {
            remove_wait_queue(
                core::ptr::addr_of_mut!((*port).delta_msr_wait),
                core::ptr::addr_of_mut!(wait),
            )
        };
    }
    uart_port_deref(uport);
    ret
}

/// Get counter of input serial line interrupts (DCD,RI,DSR,CTS)
/// Return: write counters to the user passed counter struct
/// NB: both 1->0 and 0->1 transitions are counted except for
///     RI where only 0->1 is counted.
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_get_icount")]
extern "C" fn uart_get_icount(
    tty: *mut tty_struct,
    icount: *mut serial_icounter_struct,
) -> i32 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut cnow: uart_icount = uart_icount::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cnow) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 44usize) };
    }
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut flags: u64 = 0;
    uport = uart_port_ref_lock(state, &mut flags);
    if ::slate_support::opaque_is_null(uport) {
        return EIO.wrapping_neg();
    }
    unsafe {
        memcpy(
            core::ptr::addr_of_mut!(cnow) as *mut (),
            core::ptr::addr_of_mut!((*uport).icount) as *const (),
            core::mem::size_of::<uart_icount>() as u64,
        )
    };
    uart_port_unlock_deref(uport, flags);
    unsafe {
        (*icount).cts = cnow.cts as i32;
        (*icount).dsr = cnow.dsr as i32;
        (*icount).rng = cnow.rng as i32;
        (*icount).dcd = cnow.dcd as i32;
        (*icount).rx = cnow.rx as i32;
        (*icount).tx = cnow.tx as i32;
        (*icount).frame = cnow.frame as i32;
        (*icount).overrun = cnow.overrun as i32;
        (*icount).parity = cnow.parity as i32;
        (*icount).brk = cnow.brk as i32;
        (*icount).buf_overrun = cnow.buf_overrun as i32;
    }
    0
}

fn uart_check_rs485_flags(port: *mut uart_port, rs485: *mut serial_rs485) -> i32 {
    let mut flags: u32 = unsafe { (*rs485).flags };
    // Don't return -EINVAL for unsupported legacy flags
    flags = ((flags as u64) & !SER_RS485_LEGACY_FLAGS!()) as u32;
    // For any bit outside of the legacy ones that is not supported by
    // the driver, return -EINVAL.
    if flags & !unsafe { (*port).rs485_supported.flags } != 0 {
        return EINVAL.wrapping_neg();
    }
    // Asking for address w/o addressing mode?
    if (unsafe { (*rs485).flags as u64 }) & SER_RS485_ADDRB!() == 0
        && (unsafe { (*rs485).flags as u64 })
            & (SER_RS485_ADDR_RECV!() | SER_RS485_ADDR_DEST!()) != 0 {
        return EINVAL.wrapping_neg();
    }
    // Address given but not enabled?
    if (unsafe { (*rs485).flags as u64 }) & SER_RS485_ADDR_RECV!() == 0
        && (unsafe { (*rs485).__slate_anon_3.__slate_anon_1.addr_recv }) != 0 {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*rs485).flags as u64 }) & SER_RS485_ADDR_DEST!() == 0
        && (unsafe { (*rs485).__slate_anon_3.__slate_anon_1.addr_dest }) != 0 {
        return EINVAL.wrapping_neg();
    }
    0
}

fn uart_sanitize_serial_rs485_delays(port: *mut uart_port, rs485: *mut serial_rs485) {
    if (unsafe { (*port).rs485_supported.delay_rts_before_send }) == 0 {
        if (unsafe { (*rs485).delay_rts_before_send }) != 0 {
            if __ratelimit!(core::ptr::addr_of_mut!(_rs__1342)) != 0 {
                unsafe {
                    dev_printk_index_wrap!(
                        (*port).dev,
                        c"%s (%u): RTS delay before sending not supported\n".as_ptr()
                            as *mut u8,
                        (*port).name,
                        (*port).line
                    );
                }
            }
        }
        unsafe {
            (*rs485).delay_rts_before_send = 0;
        }
    } else {
        if (unsafe { (*rs485).delay_rts_before_send }) > (RS485_MAX_RTS_DELAY as u32) {
            unsafe {
                (*rs485).delay_rts_before_send = RS485_MAX_RTS_DELAY as u32;
            }
            if __ratelimit!(core::ptr::addr_of_mut!(_rs__1349)) != 0 {
                unsafe {
                    dev_printk_index_wrap!(
                        (*port).dev,
                        c"%s (%u): RTS delay before sending clamped to %u ms\n".as_ptr()
                            as *mut u8,
                        (*port).name,
                        (*port).line,
                        (*rs485).delay_rts_before_send
                    );
                }
            }
        }
    }
    if (unsafe { (*port).rs485_supported.delay_rts_after_send }) == 0 {
        if (unsafe { (*rs485).delay_rts_after_send }) != 0 {
            if __ratelimit!(core::ptr::addr_of_mut!(_rs__1356)) != 0 {
                unsafe {
                    dev_printk_index_wrap!(
                        (*port).dev,
                        c"%s (%u): RTS delay after sending not supported\n".as_ptr()
                            as *mut u8,
                        (*port).name,
                        (*port).line
                    );
                }
            }
        }
        unsafe {
            (*rs485).delay_rts_after_send = 0;
        }
    } else {
        if (unsafe { (*rs485).delay_rts_after_send }) > (RS485_MAX_RTS_DELAY as u32) {
            unsafe {
                (*rs485).delay_rts_after_send = RS485_MAX_RTS_DELAY as u32;
            }
            if __ratelimit!(core::ptr::addr_of_mut!(_rs__1363)) != 0 {
                unsafe {
                    dev_printk_index_wrap!(
                        (*port).dev,
                        c"%s (%u): RTS delay after sending clamped to %u ms\n".as_ptr()
                            as *mut u8,
                        (*port).name,
                        (*port).line,
                        (*rs485).delay_rts_after_send
                    );
                }
            }
        }
    }
}

static mut _rs__1342: ratelimit_state = ratelimit_state {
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

static mut _rs__1349: ratelimit_state = ratelimit_state {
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

static mut _rs__1356: ratelimit_state = ratelimit_state {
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

static mut _rs__1363: ratelimit_state = ratelimit_state {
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

fn uart_sanitize_serial_rs485(port: *mut uart_port, rs485: *mut serial_rs485) {
    let supported_flags: u32 = unsafe { (*port).rs485_supported.flags };
    if (unsafe { (*rs485).flags as u64 }) & SER_RS485_ENABLED!() == 0 {
        unsafe {
            memset(rs485 as *mut (), 0i32, core::mem::size_of::<serial_rs485>() as u64)
        };
        return;
    }
    // Clear other RS485 flags but SER_RS485_TERMINATE_BUS and return if enabling RS422
    if (unsafe { (*rs485).flags as u64 }) & SER_RS485_MODE_RS422!() != 0 {
        unsafe {
            (*rs485).flags = (((*rs485).flags as u64)
                & (SER_RS485_ENABLED!() | SER_RS485_MODE_RS422!()
                    | SER_RS485_TERMINATE_BUS!())) as u32;
        }
        return;
    }
    unsafe {
        (*rs485).flags &= supported_flags;
    }
    // Pick sane settings if the user hasn't
    if (((unsafe { (*rs485).flags as u64 }) & SER_RS485_RTS_ON_SEND!() == 0) as i32)
        == (((unsafe { (*rs485).flags as u64 }) & SER_RS485_RTS_AFTER_SEND!() == 0)
            as i32) {
        if (supported_flags as u64) & SER_RS485_RTS_ON_SEND!() != 0 {
            unsafe {
                (*rs485).flags = (((*rs485).flags as u64) | SER_RS485_RTS_ON_SEND!())
                    as u32;
                (*rs485).flags = (((*rs485).flags as u64) & !SER_RS485_RTS_AFTER_SEND!())
                    as u32;
            }
            if __ratelimit__4!(core::ptr::addr_of_mut!(_rs__1393)) != 0 {
                unsafe {
                    dev_printk_index_wrap!(
                        (*port).dev,
                        c"%s (%u): invalid RTS setting, using RTS_ON_SEND instead\n"
                            .as_ptr() as *mut u8,
                        (*port).name,
                        (*port).line
                    );
                }
            }
        } else {
            unsafe {
                (*rs485).flags = (((*rs485).flags as u64) | SER_RS485_RTS_AFTER_SEND!())
                    as u32;
                (*rs485).flags = (((*rs485).flags as u64) & !SER_RS485_RTS_ON_SEND!())
                    as u32;
            }
            if __ratelimit__4!(core::ptr::addr_of_mut!(_rs__1400)) != 0 {
                unsafe {
                    dev_printk_index_wrap!(
                        (*port).dev,
                        c"%s (%u): invalid RTS setting, using RTS_AFTER_SEND instead\n"
                            .as_ptr() as *mut u8,
                        (*port).name,
                        (*port).line
                    );
                }
            }
        }
    }
    uart_sanitize_serial_rs485_delays(port, rs485);
    // Return clean padding area to userspace
    unsafe {
        memset(
            (*rs485).__slate_anon_3.__slate_anon_1.padding0.as_mut_ptr() as *mut (),
            0i32,
            core::mem::size_of::<[u8; 2]>() as u64,
        )
    };
    unsafe {
        memset(
            (*rs485).__slate_anon_3.__slate_anon_1.padding1.as_mut_ptr() as *mut (),
            0i32,
            core::mem::size_of::<[u32; 4]>() as u64,
        )
    };
}

static mut _rs__1393: ratelimit_state = ratelimit_state {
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

static mut _rs__1400: ratelimit_state = ratelimit_state {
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

fn uart_set_rs485_termination(port: *mut uart_port, rs485: *const serial_rs485) {
    if (unsafe { (*rs485).flags as u64 }) & SER_RS485_ENABLED!() == 0 {
        return;
    }
    gpiod_set_value_cansleep(
        unsafe { (*port).rs485_term_gpio },
        ((unsafe { (*rs485).flags as u64 }) & SER_RS485_TERMINATE_BUS!() != 0) as i32,
    );
}

fn uart_set_rs485_rx_during_tx(port: *mut uart_port, rs485: *const serial_rs485) {
    if (unsafe { (*rs485).flags as u64 }) & SER_RS485_ENABLED!() == 0 {
        return;
    }
    gpiod_set_value_cansleep(
        unsafe { (*port).rs485_rx_during_tx_gpio },
        ((unsafe { (*rs485).flags as u64 }) & SER_RS485_RX_DURING_TX!() != 0) as i32,
    );
}

fn uart_rs485_config(port: *mut uart_port) -> i32 {
    let rs485: *mut serial_rs485 = unsafe { core::ptr::addr_of_mut!((*port).rs485) };
    let mut ret: i32 = 0;
    if (unsafe { (*rs485).flags as u64 }) & SER_RS485_ENABLED!() == 0 {
        return 0;
    }
    uart_sanitize_serial_rs485(port, rs485);
    uart_set_rs485_termination(port, rs485 as *const serial_rs485);
    uart_set_rs485_rx_during_tx(port, rs485 as *const serial_rs485);
    {
        let mut scope: __SlateRecord_serial_core_h_803 = class_uart_port_lock_irqsave_constructor(
            port,
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_uart_port_lock_irqsave_destructor(
                __slate_cleanup_ptr_0 as *mut _,
            ),
        );
        while !::slate_support::opaque_is_null(
            class_uart_port_lock_irqsave_lock_ptr(&scope),
        ) || !__is_cond_ptr__4!() {
            if false {
                break;
            } else {
                ret = unsafe {
                    (*port).rs485_config
                        .unwrap()(port, core::ptr::null_mut::<ktermios>(), rs485)
                };
            }
            break;
        }
    }
    if ret != 0 {
        unsafe {
            memset(rs485 as *mut (), 0i32, core::mem::size_of::<serial_rs485>() as u64)
        };
        // unset GPIOs
        gpiod_set_value_cansleep(unsafe { (*port).rs485_term_gpio }, 0i32);
        gpiod_set_value_cansleep(unsafe { (*port).rs485_rx_during_tx_gpio }, 0i32);
    }
    ret
}

fn uart_get_rs485_config(port: *mut uart_port, rs485: *mut serial_rs485) -> i32 {
    let mut aux: serial_rs485 = serial_rs485::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(aux) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    {
        let mut scope: __SlateRecord_serial_core_h_803 = class_uart_port_lock_irqsave_constructor(
            port,
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_uart_port_lock_irqsave_destructor(
                __slate_cleanup_ptr_0 as *mut _,
            ),
        );
        while !::slate_support::opaque_is_null(
            class_uart_port_lock_irqsave_lock_ptr(&scope),
        ) || !__is_cond_ptr__4!() {
            if false {
                break;
            } else {
                aux = unsafe { (*port).rs485 };
            }
            break;
        }
    }
    if copy_to_user(
        rs485 as *mut (),
        core::ptr::addr_of_mut!(aux) as *const (),
        core::mem::size_of::<serial_rs485>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn uart_set_rs485_config(
    tty: *mut tty_struct,
    port: *mut uart_port,
    rs485_user: *mut serial_rs485,
) -> i32 {
    let mut rs485: serial_rs485 = serial_rs485::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(rs485) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut ret: i32 = 0;
    if (unsafe { (*port).rs485_supported.flags as u64 }) & SER_RS485_ENABLED!() == 0 {
        return ENOTTY.wrapping_neg();
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(rs485) as *mut (),
        rs485_user as *const (),
        core::mem::size_of::<serial_rs485>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    ret = uart_check_rs485_flags(port, core::ptr::addr_of_mut!(rs485));
    if ret != 0 {
        return ret;
    }
    uart_sanitize_serial_rs485(port, core::ptr::addr_of_mut!(rs485));
    uart_set_rs485_termination(
        port,
        core::ptr::addr_of_mut!(rs485) as *const serial_rs485,
    );
    uart_set_rs485_rx_during_tx(
        port,
        core::ptr::addr_of_mut!(rs485) as *const serial_rs485,
    );
    {
        let mut scope: __SlateRecord_serial_core_h_803 = class_uart_port_lock_irqsave_constructor(
            port,
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_uart_port_lock_irqsave_destructor(
                __slate_cleanup_ptr_0 as *mut _,
            ),
        );
        while !::slate_support::opaque_is_null(
            class_uart_port_lock_irqsave_lock_ptr(&scope),
        ) || !__is_cond_ptr__4!() {
            if false {
                break;
            } else {
                ret = unsafe {
                    (*port).rs485_config
                        .unwrap()(
                        port,
                        core::ptr::addr_of_mut!((*tty).termios),
                        core::ptr::addr_of_mut!(rs485),
                    )
                };
                if ret == 0 {
                    unsafe {
                        (*port).rs485 = rs485;
                    }
                    // Reset RTS and other mctrl lines when disabling RS485
                    if (rs485.flags as u64) & SER_RS485_ENABLED!() == 0 {
                        unsafe {
                            (*(*port).ops).set_mctrl.unwrap()(port, (*port).mctrl)
                        };
                    }
                }
            }
            break;
        }
    }
    if ret != 0 {
        // restore old GPIO settings
        gpiod_set_value_cansleep(
            unsafe { (*port).rs485_term_gpio },
            ((unsafe { (*port).rs485.flags as u64 }) & SER_RS485_TERMINATE_BUS!() != 0)
                as i32,
        );
        gpiod_set_value_cansleep(
            unsafe { (*port).rs485_rx_during_tx_gpio },
            ((unsafe { (*port).rs485.flags as u64 }) & SER_RS485_RX_DURING_TX!() != 0)
                as i32,
        );
        return ret;
    }
    if copy_to_user(
        rs485_user as *mut (),
        unsafe { core::ptr::addr_of_mut!((*port).rs485) as *const () },
        core::mem::size_of::<serial_rs485>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn uart_get_iso7816_config(port: *mut uart_port, iso7816: *mut serial_iso7816) -> i32 {
    let mut aux: serial_iso7816 = serial_iso7816::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(aux) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    if (unsafe { (*port).iso7816_config }) == None {
        return ENOTTY.wrapping_neg();
    }
    {
        let mut scope: __SlateRecord_serial_core_h_803 = class_uart_port_lock_irqsave_constructor(
            port,
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_uart_port_lock_irqsave_destructor(
                __slate_cleanup_ptr_0 as *mut _,
            ),
        );
        while !::slate_support::opaque_is_null(
            class_uart_port_lock_irqsave_lock_ptr(&scope),
        ) || !__is_cond_ptr__4!() {
            if false {
                break;
            } else {
                aux = unsafe { (*port).iso7816 };
            }
            break;
        }
    }
    if copy_to_user(
        iso7816 as *mut (),
        core::ptr::addr_of_mut!(aux) as *const (),
        core::mem::size_of::<serial_iso7816>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn uart_set_iso7816_config(
    port: *mut uart_port,
    iso7816_user: *mut serial_iso7816,
) -> i32 {
    let mut iso7816: serial_iso7816 = serial_iso7816::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(iso7816) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let mut i: i32 = 0;
    if (unsafe { (*port).iso7816_config }) == None {
        return ENOTTY.wrapping_neg();
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(iso7816) as *mut (),
        iso7816_user as *const (),
        core::mem::size_of::<serial_iso7816>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    // There are 5 words reserved for future use. Check that userspace
    // doesn't put stuff in there to prevent breakages in the future.
    i = 0;
    while (i as u64) < ARRAY_SIZE__27!() {
        if iso7816.reserved[i as usize] != 0 {
            return EINVAL.wrapping_neg();
        }
        i = i.wrapping_add(1);
    }
    {
        let mut scope: __SlateRecord_serial_core_h_803 = class_uart_port_lock_irqsave_constructor(
            port,
        );
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || class_uart_port_lock_irqsave_destructor(
                __slate_cleanup_ptr_1 as *mut _,
            ),
        );
        while !::slate_support::opaque_is_null(
            class_uart_port_lock_irqsave_lock_ptr(&scope),
        ) || !__is_cond_ptr__4!() {
            if false {
                break;
            } else {
                let ret: i32 = unsafe {
                    (*port).iso7816_config
                        .unwrap()(port, core::ptr::addr_of_mut!(iso7816))
                };
                if ret != 0 {
                    return ret;
                }
            }
            break;
        }
    }
    if copy_to_user(
        iso7816_user as *mut (),
        unsafe { core::ptr::addr_of_mut!((*port).iso7816) as *const () },
        core::mem::size_of::<serial_iso7816>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

/// Called via sys_ioctl.  We can use spin_lock_irq() here.
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_ioctl")]
extern "C" fn uart_ioctl(tty: *mut tty_struct, cmd: u32, arg: u64) -> i32 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let uarg: *mut () = arg as *mut ();
    let mut ret: i32 = ENOIOCTLCMD.wrapping_neg();
    // This ioctl doesn't rely on the hardware to be present.
    if cmd == (TIOCSERCONFIG as u32) {
        let mut __UNIQUE_ID_guard_762: __SlateRecord_rwsem_h_270 = class_rwsem_write_constructor(
            unsafe { core::ptr::addr_of_mut!((*tty).termios_rwsem) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_762)
            as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_rwsem_write_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_763: *mut __SlateRecord_rwsem_h_270 = unsafe {
            ((core::ptr::addr_of_mut!((*tty).termios_rwsem) as u64) as *mut ())
                as *mut __SlateRecord_rwsem_h_270
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_763)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_rwsem_write_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        return uart_do_autoconfig(tty, state);
    }
    if tty_io_error(tty) {
        return EIO.wrapping_neg();
    }
    // This should only be used when the hardware is present.
    if cmd == (TIOCMIWAIT as u32) {
        return uart_wait_modem_status(tty, state, arg);
    }
    // rs485_config requires more locking than others
    if cmd == (TIOCSRS485 as u32) {
        unsafe { down_write(core::ptr::addr_of_mut!((*tty).termios_rwsem)) };
    }
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_constructor(
            unsafe { core::ptr::addr_of_mut!((*port).mutex) },
        );
        let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_2 = ::slate_support::Guard(
            &mut || class_mutex_destructor(__slate_cleanup_ptr_2 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_765: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
                as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_765)
            as *mut _;
        let __slate_cleanup_3 = ::slate_support::Guard(
            &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_3 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_mutex_lock_ptr(&scope))
            || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                uport = uart_port_check(state);
                if ::slate_support::opaque_is_null(uport) || tty_io_error(tty) {
                    ret = EIO.wrapping_neg();
                    break;
                }
                // All these rely on hardware being present and need to be
                // protected against the tty being hung up.
                match cmd {
                    0x5459 => {
                        ret = uart_get_lsr_info(
                            tty,
                            state,
                            uarg as *mut u32,
                        ); // Get line status register
                    }
                    0x542e => {
                        ret = uart_get_rs485_config(uport, uarg as *mut serial_rs485);
                    }
                    0x542f => {
                        ret = uart_set_rs485_config(
                            tty,
                            uport,
                            uarg as *mut serial_rs485,
                        );
                    }
                    3223868483 => {
                        ret = uart_set_iso7816_config(
                            unsafe { (*state).uart_port },
                            uarg as *mut serial_iso7816,
                        );
                    }
                    2150126658 => {
                        ret = uart_get_iso7816_config(
                            unsafe { (*state).uart_port },
                            uarg as *mut serial_iso7816,
                        );
                    }
                    _ => {
                        if (unsafe { (*(*uport).ops).ioctl }) != None {
                            ret = unsafe {
                                (*(*uport).ops).ioctl.unwrap()(uport, cmd, arg)
                            };
                        }
                    }
                }
            }
            break;
        }
    }
    if cmd == (TIOCSRS485 as u32) {
        unsafe { up_write(core::ptr::addr_of_mut!((*tty).termios_rwsem)) };
    }
    ret
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_set_ldisc")]
extern "C" fn uart_set_ldisc(tty: *mut tty_struct) {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut __UNIQUE_ID_guard_766: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*state).port.mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_766) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_767: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*state).port.mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_767)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    uport = uart_port_check(state);
    if ::slate_support::opaque_is_null(uport) || tty_io_error(tty) {
        return;
    }
    if (unsafe { (*(*uport).ops).set_ldisc }) != None {
        unsafe {
            (*(*uport).ops).set_ldisc
                .unwrap()(uport, core::ptr::addr_of_mut!((*tty).termios))
        };
    }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_set_termios")]
extern "C" fn uart_set_termios(tty: *mut tty_struct, old_termios: *const ktermios) {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut cflag: u32 = unsafe { (*tty).termios.c_cflag };
    let mut iflag_mask: u32 = (IGNBRK | BRKINT | IGNPAR | PARMRK | INPCK) as u32;
    let mut sw_changed: bool = false;
    let mut __UNIQUE_ID_guard_768: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*state).port.mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_768) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_769: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*state).port.mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_769)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    uport = uart_port_check(state);
    if ::slate_support::opaque_is_null(uport) || tty_io_error(tty) {
        return;
    }
    // Drivers doing software flow control also need to know
    // about changes to these input settings.
    if (unsafe { (*uport).flags }) & UPF_SOFT_FLOW!() != 0 {
        iflag_mask |= (IXANY | IXON | IXOFF) as u32;
        sw_changed = unsafe {
            (*(*tty).termios.c_cc.as_mut_ptr().wrapping_offset(VSTART as isize) as i32)
                != (*(*old_termios).c_cc.as_ptr().wrapping_offset(VSTART as isize)
                    as i32)
                || (*(*tty).termios.c_cc.as_mut_ptr().wrapping_offset(VSTOP as isize)
                    as i32)
                    != (*(*old_termios).c_cc.as_ptr().wrapping_offset(VSTOP as isize)
                        as i32)
        };
    }
    // These are the bits that are used to setup various
    // flags in the low level driver. We can ignore the Bfoo
    // bits in c_cflag; c_[io]speed will always be set
    // appropriately by set_termios() in tty_ioctl.c
    if cflag ^ unsafe { (*old_termios).c_cflag } == 0
        && unsafe { (*tty).termios.c_ospeed == (*old_termios).c_ospeed }
        && unsafe { (*tty).termios.c_ispeed == (*old_termios).c_ispeed }
        && (unsafe { (*tty).termios.c_iflag ^ (*old_termios).c_iflag }) & iflag_mask == 0
        && !sw_changed {
        return;
    }
    uart_change_line_settings(tty, state, old_termios);
    // reload cflag from termios; port driver may have overridden flags
    cflag = unsafe { (*tty).termios.c_cflag };
    // Handle transition to B0 status
    if (unsafe { (*old_termios).c_cflag }) & (CBAUD as u32) != (B0 as u32)
        && cflag & (CBAUD as u32) == (B0 as u32) {
        uart_clear_mctrl!(uport, TIOCM_RTS | TIOCM_DTR);
    } else {
        if (unsafe { (*old_termios).c_cflag }) & (CBAUD as u32) == (B0 as u32)
            && cflag & (CBAUD as u32) != (B0 as u32) {
            let mut mask: u32 = TIOCM_DTR as u32;
            if cflag & CRTSCTS == 0 || !tty_throttled(tty) {
                mask |= TIOCM_RTS as u32;
            }
            uart_set_mctrl__2!(uport, mask);
        }
    } // Handle transition away from B0 status
}

/// Calls to uart_close() are serialised via the tty_lock in
///   drivers/tty/tty_io.c:tty_release()
///   drivers/tty/tty_io.c:do_tty_hangup()
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_close")]
extern "C" fn uart_close(tty: *mut tty_struct, filp: *mut file) {
    let mut state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    if ::slate_support::opaque_is_null(state) {
        let drv: *mut uart_driver = unsafe {
            (*(*tty).driver).driver_state as *mut uart_driver
        };
        let mut port: *mut tty_port = core::ptr::null_mut();
        state = unsafe { (*drv).state.wrapping_offset((*tty).index as isize) };
        port = unsafe { core::ptr::addr_of_mut!((*state).port) };
        let mut __UNIQUE_ID_guard_770: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
            unsafe { core::ptr::addr_of_mut!((*port).lock) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_770)
            as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_771: *mut __SlateRecord_spinlock_h_620 = unsafe {
            ((core::ptr::addr_of_mut!((*port).lock) as u64) as *mut ())
                as *mut __SlateRecord_spinlock_h_620
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_771)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        unsafe {
            (*port).count = (*port).count.wrapping_sub(1);
        }
        return;
    }
    unsafe {
        no_printk!(c"\x017uart_close(%d) called\n".as_ptr() as *mut u8, (*tty).index);
    }
    unsafe { tty_port_close((*tty).port, tty, filp) };
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_tty_port_shutdown")]
extern "C" fn uart_tty_port_shutdown(port: *mut tty_port) {
    let state: *mut uart_state = container_of!(port, uart_state);
    let uport: *mut uart_port = uart_port_check(state);
    // At this point, we stop accepting input.  To do this, we
    // disable the receive line status interrupts.
    let mut __v1: i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(uport) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"detached port still initialized!\n".as_ptr() as *const u8,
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
                sym __slate_asm_string_uart_tty_port_shutdown_4,
                sym __slate_asm_string_uart_tty_port_shutdown_5,
                const 1743i32,
                const 2321i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v3 = bug;
        unsafe { __v2.unwrap()(__v3) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __v1 = (__ret_warn_on != 0) as i64;
    if __v1 != 0 {
        return;
    }
    {
        let mut scope: *mut uart_port = class_uart_port_lock_irq_constructor(uport);
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_uart_port_lock_irq_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_uart_port_lock_irq_lock_ptr(&scope))
            || !__is_cond_ptr__5!() {
            if false {
                break;
            } else {
                unsafe { (*(*uport).ops).stop_rx.unwrap()(uport) };
            }
            break;
        }
    }
    unsafe { serial_base_port_shutdown(uport) };
    uart_port_shutdown(port);
    // It's possible for shutdown to be called after suspend if we get
    // a DCD drop (hangup) at just the right time.  Clear suspended bit so
    // we don't try to resume a port that has been shutdown.
    tty_port_set_suspended(port, false);
    uart_free_xmit_buf(port);
    uart_change_pm(state, UART_PM_STATE_OFF);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_772: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_wait_until_sent")]
extern "C" fn uart_wait_until_sent(tty: *mut tty_struct, mut timeout: i32) {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut port: *mut uart_port = core::ptr::null_mut();
    let mut char_time: u64 = 0;
    let mut expire: u64 = 0;
    let mut fifo_timeout: u64 = 0;
    port = uart_port_ref(state);
    if ::slate_support::opaque_is_null(port) {
        return;
    }
    if (unsafe { (*port).r#type }) == (PORT_UNKNOWN as u32)
        || (unsafe { (*port).fifosize }) == 0 {
        uart_port_deref(port);
        return;
    }
    // Set the check interval to be 1/5 of the estimated time to
    // send a single character, and make it at least 1.  The check
    // interval should also be less than the timeout.
    //
    // Note: we have to use pretty tight timings here to satisfy
    // the NIST-PCTS.
    let mut __v0: u64;
    let __UNIQUE_ID_x__774: u64 = unsafe {
        nsecs_to_jiffies(((*port).frame_time / 5) as u64)
    };
    let __UNIQUE_ID_y__775: u64 = 1;
    if __types_ok__2!(__UNIQUE_ID_x__774, __UNIQUE_ID_y__775) == 0 {
        unsafe { __compiletime_assert_776() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_x__774 > __UNIQUE_ID_y__775 {
        __UNIQUE_ID_x__774
    } else {
        __UNIQUE_ID_y__775
    };
    char_time = __v0;
    if timeout != 0 && (timeout as u64) < char_time {
        char_time = timeout as u64;
    }
    if !uart_cts_enabled(port) {
        // If the transmitter hasn't cleared in twice the approximate
        // amount of time to send the entire FIFO, it probably won't
        // ever clear.  This assumes the UART isn't doing flow
        // control, which is currently the case.  Hence, if it ever
        // takes longer than FIFO timeout, this is probably due to a
        // UART bug of some kind.  So, we clamp the timeout parameter at
        // 2 * FIFO timeout.
        fifo_timeout = uart_fifo_timeout(port);
        if timeout == 0 || (timeout as u64) > 2u64.wrapping_mul(fifo_timeout) {
            timeout = 2u64.wrapping_mul(fifo_timeout) as i32;
        }
    }
    expire = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
            .wrapping_add(timeout as u64)
    };
    unsafe {
        no_printk!(
            c"\x017uart_wait_until_sent(%u), jiffies=%lu, expire=%lu...\n".as_ptr()
                as *mut u8,
            (*port).line,
            core::ptr::read_volatile(core::ptr::addr_of!(jiffies)),
            expire
        );
    }
    // Check whether the transmitter is empty every 'char_time'.
    // 'timeout' / 'expire' give us the maximum amount of time
    // we wait.
    loop {
        unsafe { mutex_lock(core::ptr::addr_of_mut!((*state).port.mutex)) };
        if tty_io_error(tty)
            || (unsafe { (*(*port).ops).tx_empty.unwrap()(port) }) != 0 {
            unsafe { mutex_unlock(core::ptr::addr_of_mut!((*state).port.mutex)) };
            break;
        }
        unsafe { mutex_unlock(core::ptr::addr_of_mut!((*state).port.mutex)) };
        unsafe { msleep_interruptible(jiffies_to_msecs(char_time)) };
        if signal_pending(get_current()) != 0 {
            break;
        }
        let __v3: bool = if timeout != 0 {
            unsafe {
                time_after!(
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies)),
                    expire
                )
            }
        } else {
            false
        };
        if __v3 {
            break;
        }
    }
    uart_port_deref(port);
}

/// Calls to uart_hangup() are serialised by the tty_lock in
///   drivers/tty/tty_io.c:do_tty_hangup()
/// This runs from a workqueue and can sleep for a _short_ time only.
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_hangup")]
extern "C" fn uart_hangup(tty: *mut tty_struct) {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut uport: *mut uart_port = core::ptr::null_mut();
    unsafe {
        no_printk!(c"\x017uart_hangup(%d)\n".as_ptr() as *mut u8, (*tty).index);
    }
    let mut __UNIQUE_ID_guard_777: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_777) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_778: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_778)
        as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_2 as *mut _),
    );
    uport = uart_port_check(state);
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(uport) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(c"hangup of detached port!\n".as_ptr() as *const u8)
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
                sym __slate_asm_string_uart_hangup_5,
                sym __slate_asm_string_uart_hangup_6,
                const 1849i32,
                const 2321i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v4 = bug;
        unsafe { __v3.unwrap()(__v4) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    (__ret_warn_on != 0) as i64;
    if tty_port_active(port as *const tty_port) {
        uart_flush_buffer(tty);
        uart_shutdown(tty, state);
        {
            let mut scope: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
                unsafe { core::ptr::addr_of_mut!((*port).lock) },
            );
            let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(scope) as *mut _;
            let __slate_cleanup_7 = ::slate_support::Guard(
                &mut || class_spinlock_irqsave_destructor(
                    __slate_cleanup_ptr_7 as *mut _,
                ),
            );
            let mut __UNIQUE_ID_unlock_781: *mut __SlateRecord_spinlock_h_642 = unsafe {
                ((core::ptr::addr_of_mut!((*port).lock) as u64) as *mut ())
                    as *mut __SlateRecord_spinlock_h_642
            };
            let __slate_cleanup_ptr_8 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_781)
                as *mut _;
            let __slate_cleanup_8 = ::slate_support::Guard(
                &mut || __class_spinlock_irqsave_cleanup_ctx(
                    __slate_cleanup_ptr_8 as *mut _,
                ),
            );
            while !::slate_support::opaque_is_null(
                class_spinlock_irqsave_lock_ptr(&scope),
            ) || !__is_cond_ptr__2!() {
                if false {
                    break;
                } else {
                    unsafe {
                        (*port).count = 0;
                    }
                }
                break;
            }
        }
        tty_port_set_active(port, false);
        unsafe { tty_port_tty_set(port, core::ptr::null_mut::<tty_struct>()) };
        if !::slate_support::opaque_is_null(uport) && !uart_console!(uport) {
            uart_change_pm(state, UART_PM_STATE_OFF);
        }
        unsafe {
            wake_up_interruptible!(core::ptr::addr_of_mut!((*port).open_wait));
            wake_up_interruptible!(core::ptr::addr_of_mut!((*port).delta_msr_wait));
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_779: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

/// uport == NULL if uart_port has already been removed
fn uart_port_shutdown(port: *mut tty_port) {
    let state: *mut uart_state = container_of!(port, uart_state);
    let uport: *mut uart_port = uart_port_check(state);
    // clear delta_msr_wait queue to avoid mem leaks: we may free
    // the irq here so the queue might never be woken up.  Note
    // that we won't end up waiting on delta_msr_wait again since
    // any outstanding file descriptors should be pointing at
    // hung_up_tty_fops now.
    unsafe {
        wake_up_interruptible!(core::ptr::addr_of_mut!((*port).delta_msr_wait));
    }
    if !::slate_support::opaque_is_null(uport) {
        // Free the IRQ and disable the port.
        unsafe { (*(*uport).ops).shutdown.unwrap()(uport) };
        // Ensure that the IRQ handler isn't running on another CPU.
        unsafe { synchronize_irq((*uport).irq) };
    }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_carrier_raised")]
extern "C" fn uart_carrier_raised(port: *mut tty_port) -> bool {
    let state: *mut uart_state = container_of!(port, uart_state);
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut flags: u64 = 0;
    let mut mctrl: i32 = 0;
    uport = uart_port_ref_lock(state, &mut flags);
    // Should never observe uport == NULL since checks for hangup should
    // abort the tty_port_block_til_ready() loop before checking for carrier
    // raised -- but report carrier raised if it does anyway so open will
    // continue and not sleep
    let mut __v1: i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(uport) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "782: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 782b - ., 3; .popsection\n# {0}",
                const 782i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_uart_carrier_raised_2,
                sym __slate_asm_string_uart_carrier_raised_3,
                const 1903i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "783: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 783b - ., 4; .popsection\n# {0}",
                const 783i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v1 = (__ret_warn_on != 0) as i64;
    if __v1 != 0 {
        return true;
    }
    uart_enable_ms(uport);
    mctrl = unsafe { (*(*uport).ops).get_mctrl.unwrap()(uport) as i32 };
    uart_port_unlock_deref(uport, flags);
    mctrl & TIOCM_CAR != 0
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_dtr_rts")]
extern "C" fn uart_dtr_rts(port: *mut tty_port, active: bool) {
    let state: *mut uart_state = container_of!(port, uart_state);
    let mut uport: *mut uart_port = core::ptr::null_mut();
    uport = uart_port_ref(state);
    if ::slate_support::opaque_is_null(uport) {
        return;
    }
    uart_port_dtr_rts(uport, active);
    uart_port_deref(uport);
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_install")]
extern "C" fn uart_install(driver: *mut tty_driver, tty: *mut tty_struct) -> i32 {
    let drv: *mut uart_driver = unsafe { (*driver).driver_state as *mut uart_driver };
    let state: *mut uart_state = unsafe {
        (*drv).state.wrapping_offset((*tty).index as isize)
    };
    unsafe {
        (*tty).driver_data = state as *mut ();
    }
    unsafe { tty_standard_install(driver, tty) }
}

/// Calls to uart_open are serialised by the tty_lock in
///   drivers/tty/tty_io.c:tty_open()
/// Note that if this fails, then uart_close() _will_ be called.
///
/// In time, we want to scrap the "opening nonpresent ports"
/// behaviour and implement an alternative way for setserial
/// to set base addresses/ports/types.  This will allow us to
/// get rid of a certain amount of extra tests.
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_open")]
extern "C" fn uart_open(tty: *mut tty_struct, filp: *mut file) -> i32 {
    let state: *mut uart_state = unsafe { (*tty).driver_data as *mut uart_state };
    let mut retval: i32 = 0;
    retval = unsafe { tty_port_open(core::ptr::addr_of_mut!((*state).port), tty, filp) };
    if retval > 0 {
        retval = 0;
    }
    retval
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_port_activate")]
extern "C" fn uart_port_activate(port: *mut tty_port, tty: *mut tty_struct) -> i32 {
    let state: *mut uart_state = container_of!(port, uart_state);
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut ret: i32 = 0;
    uport = uart_port_check(state);
    if ::slate_support::opaque_is_null(uport)
        || (unsafe { (*uport).flags }) & UPF_DEAD!() != 0 {
        return ENXIO.wrapping_neg();
    }
    // Start up the serial port.
    ret = uart_startup(tty, state, false);
    if ret > 0 {
        tty_port_set_active(port, true);
    }
    ret
}

fn uart_type(port: *mut uart_port) -> *const u8 {
    let mut str: *const u8 = core::ptr::null::<u8>();
    if (unsafe { (*(*port).ops).r#type }) != None {
        str = unsafe { (*(*port).ops).r#type.unwrap()(port) };
    }
    if ::slate_support::opaque_is_null(str) {
        str = c"unknown".as_ptr() as *const u8;
    }
    str
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_iotype_mmio")]
extern "C" fn uart_iotype_mmio(iotype: i32) -> bool {
    match iotype {
        UPIO_MEM | UPIO_MEM32 | UPIO_AU | UPIO_TSI | UPIO_MEM32BE | UPIO_MEM16 => {
            return true;
        }
        _ => {
            return false;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_iotype_mmio_784: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(i32) -> bool>, *mut ()>(
        Some(uart_iotype_mmio),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_iotype_io")]
extern "C" fn uart_iotype_io(iotype: i32) -> bool {
    match iotype {
        UPIO_PORT | UPIO_HUB6 => {
            return true;
        }
        _ => {
            return false;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_iotype_io_785: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(i32) -> bool>, *mut ()>(
        Some(uart_iotype_io),
    )
};

fn uart_line_info(m: *mut seq_file, state: *mut uart_state) {
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut pm_state: u32 = 0;
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut ioinfos: __SlateAlign16<[u8; 64]> = __SlateAlign16([0u8; 64]);
    let mut stat_buf: __SlateAlign16<[u8; 32]> = __SlateAlign16([0u8; 32]);
    let mut status: u32 = 0;
    let mut __UNIQUE_ID_guard_786: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_786) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_787: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_787)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    uport = uart_port_check(state);
    if ::slate_support::opaque_is_null(uport) {
        return;
    }
    unsafe {
        seq_printf(
            m,
            c"%u: uart:%s".as_ptr() as *const u8,
            (*uport).line,
            uart_type(uport),
        )
    };
    uart_get_ioinfos(
        uport,
        ioinfos.0.as_mut_ptr(),
        core::mem::size_of::<[u8; 64]>() as u64,
    );
    unsafe { seq_printf(m, c"%s".as_ptr() as *const u8, ioinfos.0.as_mut_ptr()) };
    unsafe { seq_printf(m, c" irq:%u".as_ptr() as *const u8, (*uport).irq) };
    if (unsafe { (*uport).r#type }) == (PORT_UNKNOWN as u32) {
        unsafe { seq_putc(m, b'\n') };
        return;
    }
    if unsafe { capable(CAP_SYS_ADMIN) } {
        pm_state = unsafe { (*state).pm_state };
        if pm_state != UART_PM_STATE_ON {
            uart_change_pm(state, UART_PM_STATE_ON);
        }
        {
            let mut scope: *mut uart_port = class_uart_port_lock_irq_constructor(uport);
            let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(scope) as *mut _;
            let __slate_cleanup_2 = ::slate_support::Guard(
                &mut || class_uart_port_lock_irq_destructor(
                    __slate_cleanup_ptr_2 as *mut _,
                ),
            );
            while !::slate_support::opaque_is_null(
                class_uart_port_lock_irq_lock_ptr(&scope),
            ) || !__is_cond_ptr__5!() {
                if false {
                    break;
                } else {
                    status = unsafe { (*(*uport).ops).get_mctrl.unwrap()(uport) };
                }
                break;
            }
        }
        if pm_state != UART_PM_STATE_ON {
            uart_change_pm(state, pm_state);
        }
        unsafe {
            seq_printf(
                m,
                c" tx:%u rx:%u".as_ptr() as *const u8,
                (*uport).icount.tx,
                (*uport).icount.rx,
            )
        };
        if (unsafe { (*uport).icount.frame }) != 0 {
            unsafe {
                seq_printf(m, c" fe:%u".as_ptr() as *const u8, (*uport).icount.frame)
            };
        }
        if (unsafe { (*uport).icount.parity }) != 0 {
            unsafe {
                seq_printf(m, c" pe:%u".as_ptr() as *const u8, (*uport).icount.parity)
            };
        }
        if (unsafe { (*uport).icount.brk }) != 0 {
            unsafe {
                seq_printf(m, c" brk:%u".as_ptr() as *const u8, (*uport).icount.brk)
            };
        }
        if (unsafe { (*uport).icount.overrun }) != 0 {
            unsafe {
                seq_printf(m, c" oe:%u".as_ptr() as *const u8, (*uport).icount.overrun)
            };
        }
        if (unsafe { (*uport).icount.buf_overrun }) != 0 {
            unsafe {
                seq_printf(
                    m,
                    c" bo:%u".as_ptr() as *const u8,
                    (*uport).icount.buf_overrun,
                )
            };
        }
        stat_buf.0[0] = b'\0';
        stat_buf.0[1] = b'\0';
        INFOBIT!(TIOCM_RTS, c"|RTS".as_ptr() as *mut u8, uport, stat_buf.0);
        STATBIT!(TIOCM_CTS, c"|CTS".as_ptr() as *mut u8, status, stat_buf.0);
        INFOBIT!(TIOCM_DTR, c"|DTR".as_ptr() as *mut u8, uport, stat_buf.0);
        STATBIT!(TIOCM_DSR, c"|DSR".as_ptr() as *mut u8, status, stat_buf.0);
        STATBIT!(TIOCM_CAR, c"|CD".as_ptr() as *mut u8, status, stat_buf.0);
        STATBIT!(TIOCM_RNG, c"|RI".as_ptr() as *mut u8, status, stat_buf.0);
        if stat_buf.0[0] != 0 {
            stat_buf.0[0] = b' ';
        }
        seq_puts(m, stat_buf.0.as_mut_ptr() as *const u8);
    }
    unsafe { seq_putc(m, b'\n') };
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_proc_show")]
extern "C" fn uart_proc_show(m: *mut seq_file, v: *mut ()) -> i32 {
    let ttydrv: *mut tty_driver = unsafe { (*m).private as *mut tty_driver };
    let drv: *mut uart_driver = unsafe { (*ttydrv).driver_state as *mut uart_driver };
    let mut i: i32 = 0;
    unsafe {
        seq_printf(
            m,
            c"serinfo:1.0 driver%s%s revision:%s\n".as_ptr() as *const u8,
            c"".as_ptr() as *mut u8,
            c"".as_ptr() as *mut u8,
            c"".as_ptr() as *mut u8,
        )
    };
    i = 0;
    while i < unsafe { (*drv).nr } {
        uart_line_info(m, unsafe { (*drv).state.wrapping_offset(i as isize) });
        i = i.wrapping_add(1);
    }
    0
}

fn uart_port_spin_lock_init(port: *mut uart_port) {
    let mut __slate_compound_0: spinlock = unsafe { core::mem::zeroed() };
    spinlock_check(unsafe { core::ptr::addr_of_mut!((*port).lock) });
    unsafe {
        *core::ptr::addr_of_mut!((*port).lock) = *{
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
    lockdep_set_class!(core::ptr::addr_of_mut!(port_lock_key));
}

/// uart_console_write - write a console message to a serial port
/// @port: the port to write the message
/// @s: array of characters
/// @count: number of characters in string to write
/// @putchar: function to write character to port
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_console_write")]
extern "C" fn uart_console_write(
    port: *mut uart_port,
    mut s: *const u8,
    count: u32,
    putchar: Option<unsafe extern "C" fn(*mut uart_port, u8)>,
) {
    let mut i: u32 = 0;
    i = 0;
    while i < count {
        if (unsafe { *s as i32 }) == (b'\n' as i32) {
            unsafe { putchar.unwrap()(port, b'\r') };
        }
        unsafe { putchar.unwrap()(port, *s) };
        i = i.wrapping_add(1);
        s = s.wrapping_offset(1 as isize);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_console_write_789: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port, *const u8, u32, Option<unsafe extern "C" fn(*mut uart_port, u8)>)>, *mut ()>(
        Some(uart_console_write),
    )
};

/// uart_parse_earlycon - Parse earlycon options
/// @p:	     ptr to 2nd field (ie., just beyond '<name>,')
/// @iotype:  ptr for decoded iotype (out)
/// @addr:    ptr for decoded mapbase/iobase (out)
/// @options: ptr for <options> field; %NULL if not present (out)
///
/// Decodes earlycon kernel command line parameters of the form:
///  * earlycon=<name>,io|mmio|mmio16|mmio32|mmio32be|mmio32native,<addr>,<options>
///  * console=<name>,io|mmio|mmio16|mmio32|mmio32be|mmio32native,<addr>,<options>
///
/// The optional form:
///  * earlycon=<name>,0x<addr>,<options>
///  * console=<name>,0x<addr>,<options>
///
/// is also accepted; the returned @iotype will be %UPIO_MEM.
///
/// Returns: 0 on success or -%EINVAL on failure
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_parse_earlycon")]
extern "C" fn uart_parse_earlycon(
    mut p: *mut u8,
    iotype: *mut i32,
    addr: *mut u64,
    options: *mut *mut u8,
) -> i32 {
    if (unsafe { strncmp(p as *const u8, c"mmio,".as_ptr() as *const u8, 5u64) }) == 0 {
        unsafe {
            *iotype = UPIO_MEM;
        }
        p = p.wrapping_offset(5 as isize);
    } else {
        if (unsafe { strncmp(p as *const u8, c"mmio16,".as_ptr() as *const u8, 7u64) })
            == 0 {
            unsafe {
                *iotype = UPIO_MEM16;
            }
            p = p.wrapping_offset(7 as isize);
        } else {
            if (unsafe {
                strncmp(p as *const u8, c"mmio32,".as_ptr() as *const u8, 7u64)
            }) == 0 {
                unsafe {
                    *iotype = UPIO_MEM32;
                }
                p = p.wrapping_offset(7 as isize);
            } else {
                if (unsafe {
                    strncmp(p as *const u8, c"mmio32be,".as_ptr() as *const u8, 9u64)
                }) == 0 {
                    unsafe {
                        *iotype = UPIO_MEM32BE;
                    }
                    p = p.wrapping_offset(9 as isize);
                } else {
                    if (unsafe {
                        strncmp(
                            p as *const u8,
                            c"mmio32native,".as_ptr() as *const u8,
                            13u64,
                        )
                    }) == 0 {
                        unsafe {
                            *iotype = if IS_ENABLED!() != 0 {
                                UPIO_MEM32BE
                            } else {
                                UPIO_MEM32
                            };
                        }
                        p = p.wrapping_offset(13 as isize);
                    } else {
                        if (unsafe {
                            strncmp(p as *const u8, c"io,".as_ptr() as *const u8, 3u64)
                        }) == 0 {
                            unsafe {
                                *iotype = UPIO_PORT;
                            }
                            p = p.wrapping_offset(3 as isize);
                        } else {
                            if (unsafe {
                                strncmp(p as *const u8, c"0x".as_ptr() as *const u8, 2u64)
                            }) == 0 {
                                unsafe {
                                    *iotype = UPIO_MEM;
                                }
                            } else {
                                return EINVAL.wrapping_neg();
                            }
                        }
                    }
                }
            }
        }
    }
    // Before you replace it with kstrtoull(), think about options separator
    // (',') it will not tolerate
    unsafe {
        *addr = simple_strtoull(p as *const u8, core::ptr::null_mut::<*mut u8>(), 0u32);
    }
    p = unsafe { strchr(p as *const u8, b',' as i32) };
    if !::slate_support::opaque_is_null(p) {
        p = p.wrapping_offset(1 as isize);
    }
    unsafe {
        *options = p;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_parse_earlycon_790: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *mut i32, *mut u64, *mut *mut u8) -> i32>, *mut ()>(
        Some(uart_parse_earlycon),
    )
};

/// uart_parse_options - Parse serial port baud/parity/bits/flow control.
/// @options: pointer to option string
/// @baud: pointer to an 'int' variable for the baud rate.
/// @parity: pointer to an 'int' variable for the parity.
/// @bits: pointer to an 'int' variable for the number of data bits.
/// @flow: pointer to an 'int' variable for the flow control character.
///
/// uart_parse_options() decodes a string containing the serial console
/// options. The format of the string is <baud><parity><bits><flow>,
/// eg: 115200n8r
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_parse_options")]
extern "C" fn uart_parse_options(
    options: *const u8,
    baud: *mut i32,
    parity: *mut i32,
    bits: *mut i32,
    flow: *mut i32,
) {
    let mut s: *const u8 = options;
    unsafe {
        *baud = simple_strtoul(s, core::ptr::null_mut::<*mut u8>(), 10u32) as i32;
    }
    while (unsafe { *s as i32 }) >= (b'0' as i32)
        && (unsafe { *s as i32 }) <= (b'9' as i32) {
        s = s.wrapping_offset(1 as isize);
    }
    if (unsafe { *s }) != 0 {
        let __v1: *const u8 = s;
        s = __v1.wrapping_offset(1 as isize);
        unsafe {
            *parity = *__v1 as i32;
        }
    }
    if (unsafe { *s }) != 0 {
        let __v2: *const u8 = s;
        s = __v2.wrapping_offset(1 as isize);
        unsafe {
            *bits = (*__v2 as i32).wrapping_sub(b'0' as i32);
        }
    }
    if (unsafe { *s }) != 0 {
        unsafe {
            *flow = *s as i32;
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_parse_options_791: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u8, *mut i32, *mut i32, *mut i32, *mut i32)>, *mut ()>(
        Some(uart_parse_options),
    )
};

/// uart_set_options - setup the serial console parameters
/// @port: pointer to the serial ports uart_port structure
/// @co: console pointer
/// @baud: baud rate
/// @parity: parity character - 'n' (none), 'o' (odd), 'e' (even)
/// @bits: number of data bits
/// @flow: flow control character - 'r' (rts)
///
/// Locking: Caller must hold console_list_lock in order to serialize
/// early initialization of the serial-console lock.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_set_options")]
extern "C" fn uart_set_options(
    port: *mut uart_port,
    co: *mut console,
    baud: i32,
    parity: i32,
    bits: i32,
    flow: i32,
) -> i32 {
    let mut termios: ktermios = ktermios::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(termios) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 44usize) };
    }
    // Ensure that the serial-console lock is initialised early.
    //
    // Note that the console-registered check is needed because
    // kgdboc can call uart_set_options() for an already registered
    // console via tty_find_polling_driver() and uart_poll_init().
    if !uart_console_registered_locked(port)
        && (unsafe { (*port).console_reinit }) == 0 {
        uart_port_spin_lock_init(port);
    }
    unsafe {
        memset(
            core::ptr::addr_of_mut!(termios) as *mut (),
            0i32,
            core::mem::size_of::<ktermios>() as u64,
        )
    };
    termios.c_cflag |= (CREAD | HUPCL | CLOCAL) as u32;
    unsafe {
        tty_termios_encode_baud_rate(
            core::ptr::addr_of_mut!(termios),
            baud as u32,
            baud as u32,
        )
    };
    if bits == 7 {
        termios.c_cflag |= CS7 as u32;
    } else {
        termios.c_cflag |= CS8 as u32;
    }
    match parity {
        79 | 111 => {
            termios.c_cflag |= PARODD as u32;
            termios.c_cflag |= PARENB as u32;
        }
        69 | 101 => {
            termios.c_cflag |= PARENB as u32;
        }
        _ => {}
    }
    if flow == (b'r' as i32) {
        termios.c_cflag |= CRTSCTS;
    }
    // some uarts on other side don't support no flow control.
    // So we set * DTR in host uart to make them happy
    unsafe {
        (*port).mctrl |= TIOCM_DTR as u32;
    }
    unsafe {
        (*(*port).ops).set_termios
            .unwrap()(
            port,
            core::ptr::addr_of_mut!(termios),
            core::ptr::addr_of_mut!(dummy) as *const ktermios,
        )
    };
    // If console hardware flow control was specified and is supported,
    // the related policy UPSTAT_CTS_ENABLE must be set to allow console
    // drivers to identify if CTS should be used for polling.
    if flow == (b'r' as i32) && termios.c_cflag & CRTSCTS != 0 {
        // Synchronize @status RMW update against the console.
        let mut __UNIQUE_ID_guard_792: __SlateRecord_serial_core_h_803 = class_uart_port_lock_irqsave_constructor(
            port,
        );
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_792)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || class_uart_port_lock_irqsave_destructor(
                __slate_cleanup_ptr_1 as *mut _,
            ),
        );
        unsafe {
            (*port).status |= UPSTAT_CTS_ENABLE;
        }
    }
    // Allow the setting of the UART parameters with a NULL console
    // too:
    if !::slate_support::opaque_is_null(co) {
        unsafe {
            (*co).cflag = termios.c_cflag as i32;
            (*co).ispeed = termios.c_ispeed;
            (*co).ospeed = termios.c_ospeed;
        }
    }
    0
}

static mut dummy: ktermios = unsafe { core::mem::zeroed() };

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_set_options_793: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port, *mut console, i32, i32, i32, i32) -> i32>, *mut ()>(
        Some(uart_set_options),
    )
};

/// uart_change_pm - set power state of the port
///
/// @state: port descriptor
/// @pm_state: new state
///
/// Locking: port->mutex has to be held
fn uart_change_pm(state: *mut uart_state, pm_state: u32) {
    let port: *mut uart_port = uart_port_check(state);
    if (unsafe { (*state).pm_state }) != pm_state {
        if !::slate_support::opaque_is_null(port)
            && (unsafe { (*(*port).ops).pm }) != None {
            unsafe { (*(*port).ops).pm.unwrap()(port, pm_state, (*state).pm_state) };
        }
        unsafe {
            (*state).pm_state = pm_state;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uart_match {
    port: *mut uart_port,
    driver: *mut uart_driver,
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.serial_match_port")]
extern "C" fn serial_match_port(dev: *mut device, data: *const ()) -> i32 {
    let r#match: *const uart_match = data as *const uart_match;
    let tty_drv: *mut tty_driver = unsafe { (*(*r#match).driver).tty_driver };
    let devt: u32 = unsafe {
        (MKDEV!((*tty_drv).major, (*tty_drv).minor_start) as u32)
            .wrapping_add((*(*r#match).port).line)
    };
    return ((unsafe { (*dev).devt }) == devt) as i32; // Actually, only one tty per port
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_suspend_port")]
extern "C" fn uart_suspend_port(drv: *mut uart_driver, uport: *mut uart_port) -> i32 {
    let state: *mut uart_state = unsafe {
        (*drv).state.wrapping_offset((*uport).line as isize)
    };
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut tty_dev: *mut device = core::ptr::null_mut();
    let mut r#match: uart_match = uart_match {
        port: uport,
        driver: drv,
    };
    let mut __UNIQUE_ID_guard_794: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_794) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_795: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_795)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    tty_dev = unsafe {
        device_find_child(
            core::ptr::addr_of_mut!((*(*uport).port_dev).dev),
            core::ptr::addr_of_mut!(r#match) as *const (),
            Some(serial_match_port),
        )
    };
    if !::slate_support::opaque_is_null(tty_dev) && device_may_wakeup(tty_dev) {
        enable_irq_wake(unsafe { (*uport).irq });
        unsafe { put_device(tty_dev) };
        return 0;
    }
    unsafe { put_device(tty_dev) };
    // Nothing to do if the console is not suspending
    // except stop_rx to prevent any asynchronous data
    // over RX line. However ensure that we will be
    // able to Re-start_rx later.
    if !unsafe { console_suspend_enabled } && uart_console!(uport) {
        if (unsafe { (*(*uport).ops).start_rx }) != None {
            let mut __UNIQUE_ID_guard_796: *mut uart_port = class_uart_port_lock_irq_constructor(
                uport,
            );
            let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_796)
                as *mut _;
            let __slate_cleanup_2 = ::slate_support::Guard(
                &mut || class_uart_port_lock_irq_destructor(
                    __slate_cleanup_ptr_2 as *mut _,
                ),
            );
            unsafe { (*(*uport).ops).stop_rx.unwrap()(uport) };
        }
        device_set_awake_path(unsafe { (*uport).dev });
        return 0;
    }
    unsafe {
        (*uport).suspended = 1;
    }
    if tty_port_initialized(port as *const tty_port) {
        let ops: *const uart_ops = unsafe { (*uport).ops };
        let mut tries: i32 = 0;
        let mut mctrl: u32 = 0;
        tty_port_set_suspended(port, true);
        tty_port_set_initialized(port, false);
        {
            let mut scope: *mut uart_port = class_uart_port_lock_irq_constructor(uport);
            let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(scope) as *mut _;
            let __slate_cleanup_3 = ::slate_support::Guard(
                &mut || class_uart_port_lock_irq_destructor(
                    __slate_cleanup_ptr_3 as *mut _,
                ),
            );
            while !::slate_support::opaque_is_null(
                class_uart_port_lock_irq_lock_ptr(&scope),
            ) || !__is_cond_ptr__5!() {
                if false {
                    break;
                } else {
                    unsafe { (*ops).stop_tx.unwrap()(uport) };
                    if (unsafe { (*uport).rs485.flags as u64 }) & SER_RS485_ENABLED!()
                        == 0 {
                        unsafe { (*ops).set_mctrl.unwrap()(uport, 0u32) };
                    }
                    // save mctrl so it can be restored on resume
                    mctrl = unsafe { (*uport).mctrl };
                    unsafe {
                        (*uport).mctrl = 0;
                    }
                    unsafe { (*ops).stop_rx.unwrap()(uport) };
                }
                break;
            }
        }
        // Wait for the transmitter to empty.
        tries = 3;
        while (unsafe { (*ops).tx_empty.unwrap()(uport) }) == 0 && tries != 0 {
            unsafe { msleep(10u32) };
            tries = tries.wrapping_sub(1);
        }
        if tries == 0 {
            unsafe {
                dev_err!(
                    (*uport).dev,
                    c"%s: Unable to drain transmitter\n".as_ptr() as *mut u8,
                    (*uport).name
                );
            }
        }
        unsafe { (*ops).shutdown.unwrap()(uport) };
        unsafe {
            (*uport).mctrl = mctrl;
        }
    }
    // Suspend the console device before suspending the port.
    if uart_console!(uport) {
        unsafe { console_suspend((*uport).cons) };
    }
    uart_change_pm(state, UART_PM_STATE_OFF);
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_suspend_port_798: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_driver, *mut uart_port) -> i32>, *mut ()>(
        Some(uart_suspend_port),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_resume_port")]
extern "C" fn uart_resume_port(drv: *mut uart_driver, uport: *mut uart_port) -> i32 {
    let state: *mut uart_state = unsafe {
        (*drv).state.wrapping_offset((*uport).line as isize)
    };
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut tty_dev: *mut device = core::ptr::null_mut();
    let mut r#match: uart_match = uart_match {
        port: uport,
        driver: drv,
    };
    let mut termios: ktermios = ktermios::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(termios) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 44usize) };
    }
    let mut __UNIQUE_ID_guard_799: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_799) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_800: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_800)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    tty_dev = unsafe {
        device_find_child(
            core::ptr::addr_of_mut!((*(*uport).port_dev).dev),
            core::ptr::addr_of_mut!(r#match) as *const (),
            Some(serial_match_port),
        )
    };
    if (unsafe { (*uport).suspended }) == 0 && device_may_wakeup(tty_dev) {
        if irqd_is_wakeup_set(unsafe { irq_get_irq_data((*uport).irq) }) {
            disable_irq_wake(unsafe { (*uport).irq });
        }
        unsafe { put_device(tty_dev) };
        return 0;
    }
    unsafe { put_device(tty_dev) };
    unsafe {
        (*uport).suspended = 0;
    }
    // Re-enable the console device after suspending.
    if uart_console!(uport) {
        // First try to use the console cflag setting.
        unsafe {
            memset(
                core::ptr::addr_of_mut!(termios) as *mut (),
                0i32,
                core::mem::size_of::<ktermios>() as u64,
            )
        };
        termios.c_cflag = unsafe { (*(*uport).cons).cflag as u32 };
        termios.c_ispeed = unsafe { (*(*uport).cons).ispeed };
        termios.c_ospeed = unsafe { (*(*uport).cons).ospeed };
        // If that's unset, use the tty termios setting.
        if !::slate_support::opaque_is_null(unsafe { (*port).tty })
            && termios.c_cflag == 0 {
            termios = unsafe { (*(*port).tty).termios };
        }
        if unsafe { console_suspend_enabled } {
            uart_change_pm(state, UART_PM_STATE_ON);
        }
        unsafe {
            (*(*uport).ops).set_termios
                .unwrap()(
                uport,
                core::ptr::addr_of_mut!(termios),
                core::ptr::null::<ktermios>(),
            )
        };
        if !unsafe { console_suspend_enabled }
            && (unsafe { (*(*uport).ops).start_rx }) != None {
            let mut __UNIQUE_ID_guard_801: *mut uart_port = class_uart_port_lock_irq_constructor(
                uport,
            );
            let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_801)
                as *mut _;
            let __slate_cleanup_2 = ::slate_support::Guard(
                &mut || class_uart_port_lock_irq_destructor(
                    __slate_cleanup_ptr_2 as *mut _,
                ),
            );
            unsafe { (*(*uport).ops).start_rx.unwrap()(uport) };
        }
        if unsafe { console_suspend_enabled } {
            unsafe { console_resume((*uport).cons) };
        }
    }
    if tty_port_suspended(port as *const tty_port) {
        let ops: *const uart_ops = unsafe { (*uport).ops };
        let mut ret: i32 = 0;
        uart_change_pm(state, UART_PM_STATE_ON);
        {
            let mut scope: *mut uart_port = class_uart_port_lock_irq_constructor(uport);
            let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(scope) as *mut _;
            let __slate_cleanup_3 = ::slate_support::Guard(
                &mut || class_uart_port_lock_irq_destructor(
                    __slate_cleanup_ptr_3 as *mut _,
                ),
            );
            while !::slate_support::opaque_is_null(
                class_uart_port_lock_irq_lock_ptr(&scope),
            ) || !__is_cond_ptr__5!() {
                if false {
                    break;
                } else {
                    if (unsafe { (*uport).rs485.flags as u64 }) & SER_RS485_ENABLED!()
                        == 0 {
                        unsafe { (*ops).set_mctrl.unwrap()(uport, 0u32) };
                    }
                }
                break;
            }
        }
        if (unsafe { console_suspend_enabled }) || !uart_console!(uport) {
            // Protected by port mutex for now
            let tty: *mut tty_struct = unsafe { (*port).tty };
            ret = unsafe { (*ops).startup.unwrap()(uport) };
            if ret == 0 {
                if !::slate_support::opaque_is_null(tty) {
                    uart_change_line_settings(tty, state, core::ptr::null::<ktermios>());
                }
                uart_rs485_config(uport);
                {
                    let mut scope: *mut uart_port = class_uart_port_lock_irq_constructor(
                        uport,
                    );
                    let __slate_cleanup_ptr_5 = core::ptr::addr_of_mut!(scope) as *mut _;
                    let __slate_cleanup_5 = ::slate_support::Guard(
                        &mut || class_uart_port_lock_irq_destructor(
                            __slate_cleanup_ptr_5 as *mut _,
                        ),
                    );
                    while !::slate_support::opaque_is_null(
                        class_uart_port_lock_irq_lock_ptr(&scope),
                    ) || !__is_cond_ptr__5!() {
                        if false {
                            break;
                        } else {
                            if (unsafe { (*uport).rs485.flags as u64 })
                                & SER_RS485_ENABLED!() == 0 {
                                unsafe { (*ops).set_mctrl.unwrap()(uport, (*uport).mctrl) };
                            }
                            unsafe { (*ops).start_tx.unwrap()(uport) };
                        }
                        break;
                    }
                }
                tty_port_set_initialized(port, true);
            } else {
                // Failed to resume - maybe hardware went away?
                // Clear the "initialized" flag so we won't try
                // to call the low level drivers shutdown method.
                uart_shutdown(tty, state);
            }
        }
        tty_port_set_suspended(port, false);
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_resume_port_804: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_driver, *mut uart_port) -> i32>, *mut ()>(
        Some(uart_resume_port),
    )
};

fn uart_get_mmio_width(port: *mut uart_port) -> *const u8 {
    match unsafe { (*port).iotype } {
        UPIO_MEM16 => {
            return c"16".as_ptr() as *const u8;
        }
        UPIO_MEM32 | UPIO_MEM32BE => {
            return c"32".as_ptr() as *const u8;
        }
        _ => {
            return c"".as_ptr() as *const u8;
        }
    }
    unsafe { core::mem::zeroed() }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_get_ioinfos")]
extern "C" fn uart_get_ioinfos(port: *mut uart_port, buf: *mut u8, size: u64) {
    unsafe {
        *buf.wrapping_offset(0 as isize) = b'\0';
    }
    if uart_iotype_mmio(unsafe { (*port).iotype }) {
        unsafe {
            scnprintf(
                buf,
                size,
                c" MMIO%s:%pa".as_ptr() as *const u8,
                uart_get_mmio_width(port),
                core::ptr::addr_of_mut!((*port).mapbase),
            )
        };
    } else {
        if uart_iotype_io(unsafe { (*port).iotype }) {
            if (unsafe { (*port).iotype }) == UPIO_PORT {
                unsafe {
                    scnprintf(
                        buf,
                        size,
                        c" I/O:0x%lx".as_ptr() as *const u8,
                        (*port).iobase,
                    )
                };
            } else {
                if (unsafe { (*port).iotype }) == UPIO_HUB6 {
                    unsafe {
                        scnprintf(
                            buf,
                            size,
                            c" I/O:0x%lx, offset 0x%x".as_ptr() as *const u8,
                            (*port).iobase,
                            (*port).hub6 as i32,
                        )
                    };
                }
            }
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_get_ioinfos_805: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port, *mut u8, u64)>, *mut ()>(
        Some(uart_get_ioinfos),
    )
};

fn uart_report_port(drv: *mut uart_driver, port: *mut uart_port) {
    let mut ioinfos: __SlateAlign16<[u8; 64]> = __SlateAlign16([0u8; 64]);
    uart_get_ioinfos(
        port,
        ioinfos.0.as_mut_ptr(),
        core::mem::size_of::<[u8; 64]>() as u64,
    );
    __printk_index_emit!();
    let __v0: *const u8 = if !::slate_support::opaque_is_null(unsafe { (*port).dev }) {
        dev_name(unsafe { (*port).dev as *const device })
    } else {
        c"".as_ptr() as *const u8
    };
    unsafe {
        _printk(
            c"\x016%s%s%s%s (irq = %u, base_baud = %u) is a %s\n".as_ptr() as *const u8,
            __v0,
            if !::slate_support::opaque_is_null((*port).dev) {
                c": ".as_ptr() as *mut u8
            } else {
                c"".as_ptr() as *mut u8
            },
            (*port).name,
            ioinfos.0.as_mut_ptr(),
            (*port).irq,
            (*port).uartclk / 16,
            uart_type(port),
        )
    };
    // The magic multiplier feature is a bit obscure, so report it too.
    if (unsafe { (*port).flags }) & UPF_MAGIC_MULTIPLIER != 0 {
        __printk_index_emit!();
        let __v1: *const u8 = if !::slate_support::opaque_is_null(
            unsafe { (*port).dev },
        ) {
            dev_name(unsafe { (*port).dev as *const device })
        } else {
            c"".as_ptr() as *const u8
        };
        unsafe {
            _printk(
                c"\x016%s%s%s extra baud rates supported: %u, %u".as_ptr() as *const u8,
                __v1,
                if !::slate_support::opaque_is_null((*port).dev) {
                    c": ".as_ptr() as *mut u8
                } else {
                    c"".as_ptr() as *mut u8
                },
                (*port).name,
                (*port).uartclk / 8,
                (*port).uartclk / 4,
            )
        };
    }
}

fn uart_configure_port(
    drv: *mut uart_driver,
    state: *mut uart_state,
    port: *mut uart_port,
) {
    let mut flags: u32 = 0;
    // If there isn't a port here, don't do anything further.
    if uart_iotype_mmio(unsafe { (*port).iotype })
        || uart_iotype_io(unsafe { (*port).iotype }) {
        if (unsafe { (*port).iobase }) == 0 && (unsafe { (*port).mapbase }) == 0
            && ::slate_support::opaque_is_null(unsafe { (*port).membase }) {
            return;
        }
    }
    // Now do the auto configuration stuff.  Note that config_port
    // is expected to claim the resources and map the port for us.
    flags = 0;
    if (unsafe { (*port).flags }) & UPF_AUTO_IRQ != 0 {
        flags |= UART_CONFIG_IRQ as u32;
    }
    if (unsafe { (*port).flags }) & UPF_BOOT_AUTOCONF!() != 0 {
        if (unsafe { (*port).flags }) & UPF_FIXED_TYPE!() == 0 {
            unsafe {
                (*port).r#type = PORT_UNKNOWN as u32;
            }
            flags |= UART_CONFIG_TYPE as u32;
        }
        // Synchronize with possible boot console.
        if uart_console!(port) {
            unsafe { console_lock() };
        }
        unsafe { (*(*port).ops).config_port.unwrap()(port, flags as i32) };
        if uart_console!(port) {
            unsafe { console_unlock() };
        }
    }
    if (unsafe { (*port).r#type }) != (PORT_UNKNOWN as u32) {
        uart_report_port(drv, port);
        // Synchronize with possible boot console.
        if uart_console!(port) {
            unsafe { console_lock() };
        }
        // Power up port for set_mctrl()
        uart_change_pm(state, UART_PM_STATE_ON);
        // Ensure that the modem control lines are de-activated.
        // keep the DTR setting that is set in uart_set_options()
        // We probably don't need a spinlock around this, but
        {
            let mut scope: __SlateRecord_serial_core_h_803 = class_uart_port_lock_irqsave_constructor(
                port,
            );
            let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
            let __slate_cleanup_0 = ::slate_support::Guard(
                &mut || class_uart_port_lock_irqsave_destructor(
                    __slate_cleanup_ptr_0 as *mut _,
                ),
            );
            while !::slate_support::opaque_is_null(
                class_uart_port_lock_irqsave_lock_ptr(&scope),
            ) || !__is_cond_ptr__4!() {
                if false {
                    break;
                } else {
                    let mut mask: u32 = TIOCM_DTR as u32;
                    // Console hardware flow control polls CTS.
                    if uart_console_hwflow_active(port) {
                        mask |= TIOCM_RTS as u32;
                    }
                    unsafe {
                        (*port).mctrl &= mask;
                    }
                    if (unsafe { (*port).rs485.flags as u64 }) & SER_RS485_ENABLED!()
                        == 0 {
                        unsafe {
                            (*(*port).ops).set_mctrl.unwrap()(port, (*port).mctrl)
                        };
                    }
                }
                break;
            }
        }
        uart_rs485_config(port);
        if uart_console!(port) {
            unsafe { console_unlock() };
        }
        // If this driver supports console, and it hasn't been
        // successfully registered yet, try to re-register it.
        // It may be that the port was not available.
        if !::slate_support::opaque_is_null(unsafe { (*port).cons })
            && !console_is_registered(unsafe { (*port).cons as *const console }) {
            unsafe { register_console((*port).cons) };
        }
        // Power down all ports by default, except the
        // console if we have one.
        if !uart_console!(port) {
            uart_change_pm(state, UART_PM_STATE_OFF);
        }
    }
}

static uart_ops: __SlateConst<tty_operations> = __SlateConst(
    tty_operations {
        install: Some(uart_install),
        open: Some(uart_open),
        close: Some(uart_close),
        write: Some(uart_write),
        put_char: Some(uart_put_char),
        flush_chars: Some(uart_flush_chars),
        write_room: Some(uart_write_room),
        chars_in_buffer: Some(uart_chars_in_buffer),
        ioctl: Some(uart_ioctl),
        set_termios: Some(uart_set_termios),
        throttle: Some(uart_throttle),
        unthrottle: Some(uart_unthrottle),
        stop: Some(uart_stop),
        start: Some(uart_start),
        hangup: Some(uart_hangup),
        break_ctl: Some(uart_break_ctl),
        flush_buffer: Some(uart_flush_buffer),
        set_ldisc: Some(uart_set_ldisc),
        wait_until_sent: Some(uart_wait_until_sent),
        send_xchar: Some(uart_send_xchar),
        tiocmget: Some(uart_tiocmget),
        tiocmset: Some(uart_tiocmset),
        get_icount: Some(uart_get_icount),
        get_serial: Some(uart_get_info_user),
        set_serial: Some(uart_set_info_user),
        proc_show: Some(uart_proc_show),
        ..tty_operations::ZERO
    },
);

static uart_port_ops: __SlateConst<tty_port_operations> = __SlateConst(
    tty_port_operations {
        carrier_raised: Some(uart_carrier_raised),
        dtr_rts: Some(uart_dtr_rts),
        shutdown: Some(uart_tty_port_shutdown),
        activate: Some(uart_port_activate),
        ..tty_port_operations::ZERO
    },
);

/// uart_register_driver - register a driver with the uart core layer
/// @drv: low level driver structure
///
/// Register a uart driver with the core driver. We in turn register with the
/// tty layer, and initialise the core driver per-port state.
///
/// We have a proc file in /proc/tty/driver which is named after the normal
/// driver.
///
/// @drv->port should be %NULL, and the per-port structures should be registered
/// using uart_add_one_port() after this call has succeeded.
///
/// Locking: none, Interrupts: enabled
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_register_driver")]
extern "C" fn uart_register_driver(drv: *mut uart_driver) -> i32 {
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_6: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut normal: *mut tty_driver = core::ptr::null_mut();
    let mut i: i32 = 0;
    let mut retval: i32 = ENOMEM.wrapping_neg();
    if (unsafe { unlikely__3!((*drv).state) }) != 0 {
        unsafe {
            core::arch::asm!(
                "807: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 807b - ., 3; .popsection\n# {0}",
                const 807i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_uart_register_driver_0,
                sym __slate_asm_string_uart_register_driver_1,
                const 2788i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    // Maybe we should be using a slab cache for this, especially if
    // we have a large number of ports to handle.
    let mut __v2: *mut uart_state;
    let __obj_size: u64 = size_mul(400u64, unsafe { (*drv).nr as u64 });
    let mut __v3: *mut ();
    let mut __v4: *mut ();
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
                    __slate_compound_5 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_5)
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
                    __slate_compound_6 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_6)
                }
            },
        );
    }
    __v4 = _res;
    __v3 = __v4;
    __v2 = __v3 as *mut uart_state;
    unsafe {
        (*drv).state = __v2;
    }
    if !::slate_support::opaque_is_null(unsafe { (*drv).state }) {
        normal = unsafe {
            tty_alloc_driver!(
                (*drv).nr,
                (TTY_DRIVER_REAL_RAW as i32) | (TTY_DRIVER_DYNAMIC_DEV as i32)
            )
        };
        if IS_ERR(normal as *const ()) {
            retval = PTR_ERR(normal as *const ()) as i32;
        } else {
            unsafe {
                (*drv).tty_driver = normal;
                (*normal).driver_name = (*drv).driver_name;
                (*normal).name = (*drv).dev_name;
                (*normal).major = (*drv).major;
                (*normal).minor_start = (*drv).minor;
                (*normal).r#type = TTY_DRIVER_TYPE_SERIAL;
                (*normal).subtype = SERIAL_TYPE_NORMAL;
                (*normal).init_termios = tty_std_termios;
                (*normal).init_termios.c_cflag = (B9600 | CS8 | CREAD | HUPCL | CLOCAL)
                    as u32;
                (*normal).init_termios.c_ospeed = 9600;
                (*normal).init_termios.c_ispeed = 9600;
                (*normal).driver_state = drv as *mut ();
            }
            tty_set_operations(normal, core::ptr::addr_of!(uart_ops.0));
            // Initialise the UART state(s).
            i = 0;
            while i < unsafe { (*drv).nr } {
                let state: *mut uart_state = unsafe {
                    (*drv).state.wrapping_offset(i as isize)
                };
                let port: *mut tty_port = unsafe {
                    core::ptr::addr_of_mut!((*state).port)
                };
                unsafe { tty_port_init(port) };
                unsafe {
                    (*port).ops = core::ptr::addr_of!(uart_port_ops.0);
                }
                i = i.wrapping_add(1);
            }
            retval = unsafe { tty_register_driver(normal) };
            if retval >= 0 {
                return retval;
            }
            i = 0;
            while i < unsafe { (*drv).nr } {
                unsafe {
                    tty_port_destroy(
                        core::ptr::addr_of_mut!((*(*drv).state
                            .wrapping_offset(i as isize)).port),
                    )
                };
                i = i.wrapping_add(1);
            }
            unsafe { tty_driver_kref_put(normal) };
            unsafe {
                (*drv).tty_driver = core::ptr::null_mut::<tty_driver>();
            }
        }
        unsafe { kfree((*drv).state as *const ()) };
        unsafe {
            (*drv).state = core::ptr::null_mut::<uart_state>();
        }
    }
    retval
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_register_driver_808: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_driver) -> i32>, *mut ()>(
        Some(uart_register_driver),
    )
};

/// uart_unregister_driver - remove a driver from the uart core layer
/// @drv: low level driver structure
///
/// Remove all references to a driver from the core driver. The low level
/// driver must have removed all its ports via the uart_remove_one_port() if it
/// registered them with uart_add_one_port(). (I.e. @drv->port is %NULL.)
///
/// Locking: none, Interrupts: enabled
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_unregister_driver")]
extern "C" fn uart_unregister_driver(drv: *mut uart_driver) {
    let p: *mut tty_driver = unsafe { (*drv).tty_driver };
    let mut i: u32 = 0;
    unsafe { tty_unregister_driver(p) };
    unsafe { tty_driver_kref_put(p) };
    i = 0;
    while i < unsafe { (*drv).nr as u32 } {
        unsafe {
            tty_port_destroy(
                core::ptr::addr_of_mut!((*(*drv).state.wrapping_offset(i as isize)).port),
            )
        };
        i = i.wrapping_add(1);
    }
    unsafe { kfree((*drv).state as *const ()) };
    unsafe {
        (*drv).state = core::ptr::null_mut::<uart_state>();
        (*drv).tty_driver = core::ptr::null_mut::<tty_driver>();
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_unregister_driver_809: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_driver)>, *mut ()>(
        Some(uart_unregister_driver),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_console_device")]
extern "C" fn uart_console_device(co: *mut console, index: *mut i32) -> *mut tty_driver {
    let p: *mut uart_driver = unsafe { (*co).data as *mut uart_driver };
    unsafe {
        *index = (*co).index as i32;
    }
    unsafe { (*p).tty_driver }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_console_device_810: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut console, *mut i32) -> *mut tty_driver>, *mut ()>(
        Some(uart_console_device),
    )
};

#[unsafe(link_section = ".text.slate_distinct.serial_core.uartclk_show")]
extern "C" fn uartclk_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe {
        sprintf(buf, c"%d\n".as_ptr() as *const u8, tmp.baud_base.wrapping_mul(16))
            as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.type_show")]
extern "C" fn type_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe { sprintf(buf, c"%d\n".as_ptr() as *const u8, tmp.r#type) as i64 }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.line_show")]
extern "C" fn line_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe { sprintf(buf, c"%d\n".as_ptr() as *const u8, tmp.line) as i64 }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.port_show")]
extern "C" fn port_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    let mut ioaddr: u64 = 0;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    ioaddr = tmp.port as u64;
    if ((const { core::mem::size_of::<i64>() }) as u64)
        .wrapping_sub((const { core::mem::size_of::<i32>() }) as u64)
        .wrapping_mul(8) != 0 {
        ioaddr |= (tmp.port_high as u64)
            << (core::mem::size_of::<i64>() as u64)
                .wrapping_sub(core::mem::size_of::<i32>() as u64)
                .wrapping_mul(8);
    }
    unsafe { sprintf(buf, c"0x%lX\n".as_ptr() as *const u8, ioaddr) as i64 }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.irq_show")]
extern "C" fn irq_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe { sprintf(buf, c"%d\n".as_ptr() as *const u8, tmp.irq) as i64 }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.flags_show")]
extern "C" fn flags_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe { sprintf(buf, c"0x%X\n".as_ptr() as *const u8, tmp.flags) as i64 }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.xmit_fifo_size_show")]
extern "C" fn xmit_fifo_size_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe { sprintf(buf, c"%d\n".as_ptr() as *const u8, tmp.xmit_fifo_size) as i64 }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.close_delay_show")]
extern "C" fn close_delay_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe { sprintf(buf, c"%u\n".as_ptr() as *const u8, tmp.close_delay as i32) as i64 }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.closing_wait_show")]
extern "C" fn closing_wait_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe {
        sprintf(buf, c"%u\n".as_ptr() as *const u8, tmp.closing_wait as i32) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.custom_divisor_show")]
extern "C" fn custom_divisor_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe { sprintf(buf, c"%d\n".as_ptr() as *const u8, tmp.custom_divisor) as i64 }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.io_type_show")]
extern "C" fn io_type_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe { sprintf(buf, c"%u\n".as_ptr() as *const u8, tmp.io_type as i32) as i64 }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.iomem_base_show")]
extern "C" fn iomem_base_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe {
        sprintf(buf, c"0x%lX\n".as_ptr() as *const u8, tmp.iomem_base as u64) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.iomem_reg_shift_show")]
extern "C" fn iomem_reg_shift_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let mut tmp: serial_struct = serial_struct::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 72usize) };
    }
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    uart_get_info(port, core::ptr::addr_of_mut!(tmp));
    unsafe {
        sprintf(buf, c"%u\n".as_ptr() as *const u8, tmp.iomem_reg_shift as i32) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.console_show")]
extern "C" fn console_show(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    let state: *mut uart_state = container_of!(port, uart_state);
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut console: bool = false;
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_constructor(
            unsafe { core::ptr::addr_of_mut!((*port).mutex) },
        );
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || class_mutex_destructor(__slate_cleanup_ptr_1 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_812: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
                as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_812)
            as *mut _;
        let __slate_cleanup_2 = ::slate_support::Guard(
            &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_2 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_mutex_lock_ptr(&scope))
            || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                uport = uart_port_check(state);
                if !::slate_support::opaque_is_null(uport) {
                    console = uart_console_registered(uport);
                }
            }
            break;
        }
    }
    unsafe {
        sprintf(
            buf,
            c"%c\n".as_ptr() as *const u8,
            if console { b'Y' as i32 } else { b'N' as i32 },
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.serial_core.console_store")]
extern "C" fn console_store(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let port: *mut tty_port = dev_get_drvdata(dev as *const device) as *mut tty_port;
    let state: *mut uart_state = container_of!(port, uart_state);
    let mut uport: *mut uart_port = core::ptr::null_mut();
    let mut oldconsole: bool = false;
    let mut newconsole: bool = false;
    let mut ret: i32 = 0;
    ret = unsafe { kstrtobool(buf, core::ptr::addr_of_mut!(newconsole)) };
    if ret != 0 {
        return ret as i64;
    }
    let mut __UNIQUE_ID_guard_813: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_813) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_814: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_814)
        as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_2 as *mut _),
    );
    uport = uart_port_check(state);
    if ::slate_support::opaque_is_null(uport) {
        return ENXIO.wrapping_neg() as i64;
    }
    oldconsole = uart_console_registered(uport);
    if oldconsole && !newconsole {
        ret = unsafe { unregister_console((*uport).cons) };
        if ret < 0 {
            return ret as i64;
        }
    } else {
        if !oldconsole && newconsole {
            if !uart_console!(uport) {
                return ENOENT.wrapping_neg() as i64;
            }
            unsafe {
                (*uport).console_reinit = 1;
            }
            unsafe { register_console((*uport).cons) };
        }
    }
    count as i64
}

static mut dev_attr_uartclk: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"uartclk".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3064>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3064_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3064_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3064_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3064_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3064_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(uartclk_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_type: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"type".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3065>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3065_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3065_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3065_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3065_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3065_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(type_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_line: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"line".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3066>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3066_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3066_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3066_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3066_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3066_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(line_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_port: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"port".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3067>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3067_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3067_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3067_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3067_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3067_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(port_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_irq: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"irq".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3068>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3068_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3068_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3068_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3068_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3068_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(irq_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_flags: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"flags".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3069>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3069_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3069_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3069_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3069_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3069_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(flags_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_xmit_fifo_size: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"xmit_fifo_size".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3070>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3070_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3070_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3070_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3070_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3070_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(xmit_fifo_size_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_close_delay: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"close_delay".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3071>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3071_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3071_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3071_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3071_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3071_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(close_delay_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_closing_wait: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"closing_wait".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3072>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3072_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3072_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3072_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3072_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3072_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(closing_wait_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_custom_divisor: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"custom_divisor".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3073>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3073_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3073_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3073_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3073_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3073_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(custom_divisor_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_io_type: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"io_type".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3074>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3074_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3074_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3074_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3074_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3074_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(io_type_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_iomem_base: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"iomem_base".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3075>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3075_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3075_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3075_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3075_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3075_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(iomem_base_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_iomem_reg_shift: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"iomem_reg_shift".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3076>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3076_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3076_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3076_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3076_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3076_6>() as i32,
            )
            .wrapping_add(0o444i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(iomem_reg_shift_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut dev_attr_console: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"console".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_serial_core_c_3077>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3077_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3077_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3077_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3077_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_serial_core_c_3077_6>() as i32,
            )
            .wrapping_add(0o644i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(console_show),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(console_store),
    },
};

static mut tty_dev_attrs: __SlateAlign16<[*mut attribute; 15]> = __SlateAlign16(
    unsafe {
        [
            core::ptr::addr_of_mut!(dev_attr_uartclk.attr),
            core::ptr::addr_of_mut!(dev_attr_type.attr),
            core::ptr::addr_of_mut!(dev_attr_line.attr),
            core::ptr::addr_of_mut!(dev_attr_port.attr),
            core::ptr::addr_of_mut!(dev_attr_irq.attr),
            core::ptr::addr_of_mut!(dev_attr_flags.attr),
            core::ptr::addr_of_mut!(dev_attr_xmit_fifo_size.attr),
            core::ptr::addr_of_mut!(dev_attr_close_delay.attr),
            core::ptr::addr_of_mut!(dev_attr_closing_wait.attr),
            core::ptr::addr_of_mut!(dev_attr_custom_divisor.attr),
            core::ptr::addr_of_mut!(dev_attr_io_type.attr),
            core::ptr::addr_of_mut!(dev_attr_iomem_base.attr),
            core::ptr::addr_of_mut!(dev_attr_iomem_reg_shift.attr),
            core::ptr::addr_of_mut!(dev_attr_console.attr),
            core::ptr::null_mut::<attribute>(),
        ]
    },
);

static tty_dev_attr_group: __SlateConst<attribute_group> = __SlateConst(
    {
        let mut __t0: attribute_group = unsafe { core::mem::zeroed() };
        __t0.__slate_anon_4 = __SlateRecord_sysfs_h_118 {
            attrs: unsafe {
                core::ptr::addr_of_mut!(tty_dev_attrs.0) as *mut *mut attribute
            },
        };
        __t0
    },
);

/// serial_core_add_one_port - attach a driver-defined port structure
/// @drv: pointer to the uart low level driver structure for this port
/// @uport: uart port structure to use for this port.
///
/// Context: task context, might sleep
///
/// This allows the driver @drv to register its own uart_port structure with the
/// core driver. The main purpose is to allow the low level uart drivers to
/// expand uart_port, rather than having yet more levels of structures.
/// Caller must hold port_mutex.
fn serial_core_add_one_port(drv: *mut uart_driver, uport: *mut uart_port) -> i32 {
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_6: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut state: *mut uart_state = core::ptr::null_mut();
    let mut port: *mut tty_port = core::ptr::null_mut();
    let mut tty_dev: *mut device = core::ptr::null_mut();
    if unsafe { (*uport).line >= ((*drv).nr as u32) } {
        return EINVAL.wrapping_neg();
    }
    state = unsafe { (*drv).state.wrapping_offset((*uport).line as isize) };
    port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut __UNIQUE_ID_guard_815: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_815) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_816: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_816)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    if !::slate_support::opaque_is_null(unsafe { (*state).uart_port }) {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        (*uport).name = kasprintf(
            GFP_KERNEL!(),
            c"%s%u".as_ptr() as *const u8,
            (*drv).dev_name,
            ((*(*drv).tty_driver).name_base as u32).wrapping_add((*uport).line),
        ) as *const u8;
    }
    if ::slate_support::opaque_is_null(unsafe { (*uport).name }) {
        return ENOMEM.wrapping_neg();
    }
    // uart_configure_port() may set uport->attr_group and register the
    // console. Allocate room for both groups and a NULL terminator first.
    let mut __v2: *mut *const attribute_group;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<*const attribute_group>() as u64,
        3u64,
    );
    let mut __v3: *mut ();
    let mut __v4: *mut ();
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
                    __slate_compound_5 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_5)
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
                    __slate_compound_6 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_6)
                }
            },
        );
    }
    __v4 = _res;
    __v3 = __v4;
    __v2 = __v3 as *mut *const attribute_group;
    unsafe {
        (*uport).tty_groups = __v2;
    }
    if ::slate_support::opaque_is_null(unsafe { (*uport).tty_groups }) {
        unsafe { kfree((*uport).name as *const ()) };
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        *(*uport).tty_groups.wrapping_offset(0 as isize) = core::ptr::addr_of!(tty_dev_attr_group.0);
    }
    // Link the port to the driver state table and vice versa
    atomic_set(unsafe { core::ptr::addr_of_mut!((*state).refcount) }, 1i32);
    unsafe {
        __init_waitqueue_head(
            core::ptr::addr_of_mut!((*state).remove_wait),
            c"&state->remove_wait".as_ptr() as *const u8,
            core::ptr::addr_of_mut!(__key),
        )
    };
    unsafe {
        (*state).uart_port = uport;
        (*uport).state = state;
    }
    // If this port is in use as a console then the spinlock is already
    // initialised.
    if !uart_console_registered(uport) {
        uart_port_spin_lock_init(uport);
    }
    unsafe {
        (*state).pm_state = UART_PM_STATE_UNDEFINED;
    }
    uart_port_set_cons(uport, unsafe { (*drv).cons });
    unsafe {
        (*uport).minor = ((*(*drv).tty_driver).minor_start as u32)
            .wrapping_add((*uport).line);
    }
    if !::slate_support::opaque_is_null(unsafe { (*uport).cons })
        && !::slate_support::opaque_is_null(unsafe { (*uport).dev }) {
        unsafe {
            of_console_check(
                (*(*uport).dev).of_node as *const device_node,
                (*(*uport).cons).name.as_mut_ptr() as *const u8,
                (*uport).line as i32,
            )
        };
    }
    // TTY port has to be linked with the driver before register_console()
    // in uart_configure_port(), because user-space could open the console
    // immediately after.
    unsafe { tty_port_link_device(port, (*drv).tty_driver, (*uport).line) };
    uart_configure_port(drv, state, uport);
    let __t0 = uart_console!(uport) as u8;
    unsafe { (*port).__slate_bits_0.__set_console(__t0) };
    if !::slate_support::opaque_is_null(unsafe { (*uport).attr_group }) {
        unsafe {
            *(*uport).tty_groups.wrapping_offset(1 as isize) = (*uport).attr_group
                as *const attribute_group;
        }
    }
    // Ensure serdev drivers can call serdev_device_open() right away
    unsafe {
        (*uport).flags &= !UPF_DEAD!();
    }
    // Register the port whether it's detected or not.  This allows
    // setserial to be used to alter this port's parameters.
    tty_dev = unsafe {
        tty_port_register_device_attr_serdev(
            port,
            (*drv).tty_driver,
            (*uport).line,
            (*uport).dev,
            core::ptr::addr_of_mut!((*(*uport).port_dev).dev),
            port as *mut (),
            (*uport).tty_groups,
        )
    };
    if !IS_ERR(tty_dev as *const ()) {
        unsafe { device_set_wakeup_capable(tty_dev, true) };
    } else {
        unsafe {
            (*uport).flags |= UPF_DEAD!();
            dev_err!(
                (*uport).dev,
                c"Cannot register tty device on line %u\n".as_ptr() as *mut u8,
                (*uport).line
            );
        }
    }
    0
}

static mut __key: lock_class_key = unsafe { core::mem::zeroed() };

/// serial_core_remove_one_port - detach a driver defined port structure
/// @drv: pointer to the uart low level driver structure for this port
/// @uport: uart port structure for this port
///
/// Context: task context, might sleep
///
/// This unhooks (and hangs up) the specified port structure from the core
/// driver. No further calls will be made to the low-level code for this port.
/// Caller must hold port_mutex.
fn serial_core_remove_one_port(drv: *mut uart_driver, uport: *mut uart_port) {
    let state: *mut uart_state = unsafe {
        (*drv).state.wrapping_offset((*uport).line as isize)
    };
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*state).port) };
    let mut uart_port: *mut uart_port = core::ptr::null_mut();
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_constructor(
            unsafe { core::ptr::addr_of_mut!((*port).mutex) },
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_818: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
                as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_818)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_mutex_lock_ptr(&scope))
            || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                uart_port = uart_port_check(state);
                if uart_port != uport {
                    unsafe {
                        dev_alert!(
                            (*uport).dev,
                            c"Removing wrong port: %p != %p\n".as_ptr() as *mut u8,
                            uart_port,
                            uport
                        );
                    }
                }
                if ::slate_support::opaque_is_null(uart_port) {
                    return;
                }
            }
            break;
        }
    }
    // Remove the devices from the tty layer
    unsafe { tty_port_unregister_device(port, (*drv).tty_driver, (*uport).line) };
    unsafe { tty_port_tty_vhangup(port) };
    // If the port is used as a console, unregister it
    if uart_console!(uport) {
        unsafe { unregister_console((*uport).cons) };
    }
    // Free the port IO and memory resources, if any.
    if (unsafe { (*uport).r#type }) != (PORT_UNKNOWN as u32)
        && (unsafe { (*(*uport).ops).release_port }) != None {
        unsafe { (*(*uport).ops).release_port.unwrap()(uport) };
    }
    unsafe { kfree((*uport).tty_groups as *const ()) };
    unsafe { kfree((*uport).name as *const ()) };
    // Indicate that there isn't a port here anymore.
    unsafe {
        (*uport).r#type = PORT_UNKNOWN as u32;
        (*uport).port_dev = core::ptr::null_mut::<serial_port_device>();
    }
    let mut __UNIQUE_ID_guard_819: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*port).mutex) },
    );
    let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_819) as *mut _;
    let __slate_cleanup_3 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_3 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_820: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*port).mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_4 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_820)
        as *mut _;
    let __slate_cleanup_4 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_4 as *mut _),
    );
    let __ret_warn_on: i32 = (atomic_dec_return(
        unsafe { core::ptr::addr_of_mut!((*state).refcount) },
    ) < 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "821: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 821b - ., 3; .popsection\n# {0}",
                const 821i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_serial_core_remove_one_port_5,
                sym __slate_asm_string_serial_core_remove_one_port_6,
                const 3254i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "822: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 822b - ., 4; .popsection\n# {0}",
                const 822i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    might_sleep!();
    if atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*state).refcount)
                as *const __SlateRecord_types_h_188
        },
    ) != 0 {
        let mut __wq_entry: wait_queue_entry = wait_queue_entry::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(__wq_entry) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize)
            };
        }
        let mut __ret: i64 = 0;
        unsafe { init_wait_entry(core::ptr::addr_of_mut!(__wq_entry), false as i32) };
        '__slate_break_7: {
            loop {
                let __int: i64 = unsafe {
                    prepare_to_wait_event(
                        core::ptr::addr_of_mut!((*state).remove_wait),
                        core::ptr::addr_of_mut!(__wq_entry),
                        0x00000002i32,
                    )
                };
                if atomic_read(
                    unsafe {
                        core::ptr::addr_of_mut!((*state).refcount)
                            as *const __SlateRecord_types_h_188
                    },
                ) == 0 {
                    break;
                }
                if ___wait_is_interruptible!(0x00000002i32) && __int != 0 {
                    __ret = __int;
                    break '__slate_break_7;
                }
                unsafe { schedule() };
                if atomic_read(
                    unsafe {
                        core::ptr::addr_of_mut!((*state).refcount)
                            as *const __SlateRecord_types_h_188
                    },
                ) == 0 {
                    break;
                }
            }
            unsafe {
                finish_wait(
                    core::ptr::addr_of_mut!((*state).remove_wait),
                    core::ptr::addr_of_mut!(__wq_entry),
                )
            };
        }
        __ret;
    }
    unsafe {
        (*state).uart_port = core::ptr::null_mut::<uart_port>();
    }
}

/// uart_match_port - are the two ports equivalent?
/// @port1: first port
/// @port2: second port
///
/// This utility function can be used to determine whether two uart_port
/// structures describe the same port.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_match_port")]
extern "C" fn uart_match_port(port1: *const uart_port, port2: *const uart_port) -> bool {
    if unsafe { (*port1).iotype != (*port2).iotype } {
        return false;
    } else {
        if (unsafe { (*port1).iotype }) == UPIO_PORT {
            return unsafe { (*port1).iobase == (*port2).iobase };
        } else {
            if (unsafe { (*port1).iotype }) == UPIO_HUB6 {
                return hub6_match_port(port1, port2);
            } else {
                if uart_iotype_mmio(unsafe { (*port1).iotype }) {
                    return unsafe { (*port1).mapbase == (*port2).mapbase };
                } else {
                    if (unsafe { (*port1).iotype }) == UPIO_BUS {
                        return true;
                    } else {
                        return false;
                    }
                }
            }
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_match_port_823: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const uart_port, *const uart_port) -> bool>, *mut ()>(
        Some(uart_match_port),
    )
};

fn serial_core_get_ctrl_dev(
    port_dev: *mut serial_port_device,
) -> *mut serial_ctrl_device {
    let dev: *mut device = unsafe { core::ptr::addr_of_mut!((*port_dev).dev) };
    unsafe { to_serial_base_ctrl_device!((*dev).parent) }
}

/// Find a registered serial core controller device if one exists. Returns
/// the first device matching the ctrl_id. Caller must hold port_mutex.
fn serial_core_ctrl_find(
    drv: *mut uart_driver,
    phys_dev: *mut device,
    ctrl_id: i32,
) -> *mut serial_ctrl_device {
    let mut state: *mut uart_state = core::ptr::null_mut();
    let mut i: i32 = 0;
    lockdep_assert_held!(core::ptr::addr_of_mut!(port_mutex));
    i = 0;
    while i < unsafe { (*drv).nr } {
        state = unsafe { (*drv).state.wrapping_offset(i as isize) };
        if !(::slate_support::opaque_is_null(unsafe { (*state).uart_port })
            || ::slate_support::opaque_is_null(
                unsafe { (*(*state).uart_port).port_dev },
            )) {
            if (unsafe { (*(*state).uart_port).dev }) == phys_dev
                && (unsafe { (*(*state).uart_port).ctrl_id }) == (ctrl_id as u32) {
                return serial_core_get_ctrl_dev(
                    unsafe { (*(*state).uart_port).port_dev },
                );
            }
        }
        i = i.wrapping_add(1);
    }
    core::ptr::null_mut::<serial_ctrl_device>()
}

fn serial_core_ctrl_device_add(port: *mut uart_port) -> *mut serial_ctrl_device {
    unsafe { serial_base_ctrl_add(port, (*port).dev) }
}

fn serial_core_port_device_add(
    ctrl_dev: *mut serial_ctrl_device,
    port: *mut uart_port,
) -> i32 {
    let mut port_dev: *mut serial_port_device = core::ptr::null_mut();
    port_dev = unsafe { serial_base_port_add(port, ctrl_dev) };
    if IS_ERR(port_dev as *const ()) {
        return PTR_ERR(port_dev as *const ()) as i32;
    }
    unsafe {
        (*port).port_dev = port_dev;
    }
    0
}

/// Initialize a serial core port device, and a controller device if needed.
#[unsafe(no_mangle)]
extern "C" fn serial_core_register_port(
    drv: *mut uart_driver,
    port: *mut uart_port,
) -> i32 {
    let mut ctrl_dev: *mut serial_ctrl_device = core::ptr::null_mut();
    let mut new_ctrl_dev: *mut serial_ctrl_device = core::ptr::null_mut::<serial_ctrl_device>();
    let mut ret: i32 = 0;
    let mut __UNIQUE_ID_guard_824: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        core::ptr::addr_of_mut!(port_mutex),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_824) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_825: *mut __SlateRecord_mutex_h_253 = ((core::ptr::addr_of_mut!(port_mutex)
        as u64) as *mut ()) as *mut __SlateRecord_mutex_h_253;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_825)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    // Prevent serial_port_runtime_resume() from trying to use the port
    // until serial_core_add_one_port() has completed
    unsafe {
        (*port).flags |= UPF_DEAD!();
    }
    // Inititalize a serial core controller device if needed
    ctrl_dev = unsafe {
        serial_core_ctrl_find(drv, (*port).dev, (*port).ctrl_id as i32)
    };
    if ::slate_support::opaque_is_null(ctrl_dev) {
        new_ctrl_dev = serial_core_ctrl_device_add(port);
        if IS_ERR(new_ctrl_dev as *const ()) {
            return PTR_ERR(new_ctrl_dev as *const ()) as i32;
        }
        ctrl_dev = new_ctrl_dev;
    }
    // Initialize a serial core port device. Tag the port dead to prevent
    // serial_port_runtime_resume() trying to do anything until port has
    // been registered. It gets cleared by serial_core_add_one_port().
    ret = serial_core_port_device_add(ctrl_dev, port);
    if ret == 0 {
        ret = unsafe { serial_base_match_and_update_preferred_console(drv, port) };
        if ret == 0 {
            ret = serial_core_add_one_port(drv, port);
            if ret == 0 {
                return 0;
            }
        }
        unsafe { serial_base_port_device_remove((*port).port_dev) };
        unsafe {
            (*port).port_dev = core::ptr::null_mut::<serial_port_device>();
        }
    }
    unsafe { serial_base_ctrl_device_remove(new_ctrl_dev) };
    ret
}

/// Removes a serial core port device, and the related serial core controller
/// device if the last instance.
#[unsafe(no_mangle)]
extern "C" fn serial_core_unregister_port(drv: *mut uart_driver, port: *mut uart_port) {
    let phys_dev: *mut device = unsafe { (*port).dev };
    let mut port_dev: *mut serial_port_device = core::ptr::null_mut();
    let mut ctrl_dev: *mut serial_ctrl_device = core::ptr::null_mut();
    let ctrl_id: i32 = unsafe { (*port).ctrl_id as i32 };
    let mut __UNIQUE_ID_guard_826: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        core::ptr::addr_of_mut!(port_mutex),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_826) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_827: *mut __SlateRecord_mutex_h_253 = ((core::ptr::addr_of_mut!(port_mutex)
        as u64) as *mut ()) as *mut __SlateRecord_mutex_h_253;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_827)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    // A NULL port device means there is no registered port device to
    // remove: serial_core_remove_one_port() clears port_dev on
    // teardown, and it is never set if registration failed before
    // serial_core_port_device_add().
    port_dev = unsafe { (*port).port_dev };
    if ::slate_support::opaque_is_null(port_dev) {
        return;
    }
    ctrl_dev = serial_core_get_ctrl_dev(port_dev);
    unsafe {
        (*port).flags |= UPF_DEAD!();
    }
    serial_core_remove_one_port(drv, port);
    // Note that struct uart_port *port is no longer valid at this point
    unsafe { serial_base_port_device_remove(port_dev) };
    // Drop the serial core controller device if no ports are using it
    if ::slate_support::opaque_is_null(serial_core_ctrl_find(drv, phys_dev, ctrl_id)) {
        unsafe { serial_base_ctrl_device_remove(ctrl_dev) };
    }
}

/// uart_handle_dcd_change - handle a change of carrier detect state
/// @uport: uart_port structure for the open port
/// @active: new carrier detect status
///
/// Caller must hold uport->lock.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_handle_dcd_change")]
extern "C" fn uart_handle_dcd_change(uport: *mut uart_port, active: bool) {
    let port: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*(*uport).state).port) };
    let tty: *mut tty_struct = unsafe { (*port).tty };
    let mut ld: *mut tty_ldisc = core::ptr::null_mut();
    unsafe {
        lockdep_assert_held_once!(core::ptr::addr_of_mut!((*uport).lock));
    }
    if !::slate_support::opaque_is_null(tty) {
        ld = unsafe { tty_ldisc_ref(tty) };
        if !::slate_support::opaque_is_null(ld) {
            if (unsafe { (*(*ld).ops).dcd_change }) != None {
                unsafe { (*(*ld).ops).dcd_change.unwrap()(tty, active) };
            }
            unsafe { tty_ldisc_deref(ld) };
        }
    }
    unsafe {
        (*uport).icount.dcd = (*uport).icount.dcd.wrapping_add(1);
    }
    if uart_dcd_enabled(uport) != 0 {
        if active {
            unsafe {
                wake_up_interruptible!(core::ptr::addr_of_mut!((*port).open_wait));
            }
        } else {
            if !::slate_support::opaque_is_null(tty) {
                unsafe { tty_hangup(tty) };
            }
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_handle_dcd_change_828: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port, bool)>, *mut ()>(
        Some(uart_handle_dcd_change),
    )
};

/// uart_handle_cts_change - handle a change of clear-to-send state
/// @uport: uart_port structure for the open port
/// @active: new clear-to-send status
///
/// Caller must hold uport->lock.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_handle_cts_change")]
extern "C" fn uart_handle_cts_change(uport: *mut uart_port, active: bool) {
    unsafe {
        lockdep_assert_held_once!(core::ptr::addr_of_mut!((*uport).lock));
        (*uport).icount.cts = (*uport).icount.cts.wrapping_add(1);
    }
    if uart_softcts_mode(uport) {
        if unsafe { (*uport).hw_stopped } {
            if active {
                unsafe {
                    (*uport).hw_stopped = false;
                }
                unsafe { (*(*uport).ops).start_tx.unwrap()(uport) };
                uart_write_wakeup(uport);
            }
        } else {
            if !active {
                unsafe {
                    (*uport).hw_stopped = true;
                }
                unsafe { (*(*uport).ops).stop_tx.unwrap()(uport) };
            }
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_handle_cts_change_829: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port, bool)>, *mut ()>(
        Some(uart_handle_cts_change),
    )
};

/// uart_insert_char - push a char to the uart layer
///
/// User is responsible to call tty_flip_buffer_push when they are done with
/// insertion.
///
/// @port: corresponding port
/// @status: state of the serial port RX buffer (LSR for 8250)
/// @overrun: mask of overrun bits in @status
/// @ch: character to push
/// @flag: flag for the character (see TTY_NORMAL and friends)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_insert_char")]
extern "C" fn uart_insert_char(
    port: *mut uart_port,
    status: u32,
    overrun: u32,
    ch: u8,
    flag: u8,
) {
    let tport: *mut tty_port = unsafe { core::ptr::addr_of_mut!((*(*port).state).port) };
    if status & unsafe { (*port).ignore_status_mask } & !overrun == 0 {
        if tty_insert_flip_char(tport, ch, flag) == 0 {
            unsafe {
                (*port).icount.buf_overrun = (*port).icount.buf_overrun.wrapping_add(1);
            }
        }
    }
    // Overrun is special.  Since it's reported immediately,
    // it doesn't affect the current character.
    if status & !unsafe { (*port).ignore_status_mask } & overrun != 0 {
        if tty_insert_flip_char(tport, 0u8, TTY_OVERRUN as u8) == 0 {
            unsafe {
                (*port).icount.buf_overrun = (*port).icount.buf_overrun.wrapping_add(1);
            }
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_insert_char_830: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port, u32, u32, u8, u8)>, *mut ()>(
        Some(uart_insert_char),
    )
};

static sysrq_toggle_seq: [u8; 1] = *b"\0";

#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_sysrq_on")]
extern "C" fn uart_sysrq_on(w: *mut work_struct) {
    let sysrq_toggle_seq_len: i32 = unsafe {
        strlen(core::ptr::addr_of!(sysrq_toggle_seq) as *const u8) as i32
    };
    unsafe { sysrq_toggle_support(1i32) };
    printk__3!(
        c"\x016SysRq is enabled by magic sequence '%*pE' on serial\n".as_ptr()
            as *mut u8,
        sysrq_toggle_seq_len,
        core::ptr::addr_of!(sysrq_toggle_seq) as *const u8
    );
}

static mut sysrq_enable_work: work_struct = work_struct {
    data: __SlateRecord_types_h_195 {
        counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32)).wrapping_sub(1u64)
            << (WORK_OFFQ_POOL_SHIFT as i32) | (WORK_STRUCT_STATIC as u64)) as i64,
    },
    entry: unsafe {
        list_head {
            next: core::ptr::addr_of_mut!(sysrq_enable_work.entry),
            prev: core::ptr::addr_of_mut!(sysrq_enable_work.entry),
        }
    },
    func: Some(uart_sysrq_on),
};

// uart_try_toggle_sysrq - Enables SysRq from serial line
// @port: uart_port structure where char(s) after BREAK met
// @ch: new character in the sequence after received BREAK
//
// Enables magic SysRq when the required sequence is met on port
// (see CONFIG_MAGIC_SYSRQ_SERIAL_SEQUENCE).
//
// Returns: %false if @ch is out of enabling sequence and should be
// handled some other way, %true if @ch was consumed.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_try_toggle_sysrq_832: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port, u8) -> bool>, *mut ()>(
        Some(uart_try_toggle_sysrq),
    )
};

/// uart_get_rs485_mode() - retrieve rs485 properties for given uart
/// @port: uart device's target port
///
/// This function implements the device tree binding described in
/// Documentation/devicetree/bindings/serial/rs485.yaml.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.serial_core.uart_get_rs485_mode")]
extern "C" fn uart_get_rs485_mode(port: *mut uart_port) -> i32 {
    let rs485conf: *mut serial_rs485 = unsafe { core::ptr::addr_of_mut!((*port).rs485) };
    let dev: *mut device = unsafe { (*port).dev };
    let mut dflags: u32 = 0;
    let mut desc: *mut gpio_desc = core::ptr::null_mut();
    let mut rs485_delay: [u32; 2] = [0u32; 2];
    let mut ret: i32 = 0;
    if (unsafe { (*port).rs485_supported.flags as u64 }) & SER_RS485_ENABLED!() == 0 {
        return 0;
    }
    // Retrieve properties only if a firmware node exists. If no firmware
    // node exists, then don't touch rs485 config and keep initial rs485
    // properties set by driver.
    if ::slate_support::opaque_is_null(dev_fwnode!(dev)) {
        return 0;
    }
    ret = unsafe {
        device_property_read_u32_array(
            dev as *const device,
            c"rs485-rts-delay".as_ptr() as *const u8,
            rs485_delay.as_mut_ptr(),
            2u64,
        )
    };
    if ret == 0 {
        unsafe {
            (*rs485conf).delay_rts_before_send = rs485_delay[0];
            (*rs485conf).delay_rts_after_send = rs485_delay[1];
        }
    } else {
        unsafe {
            (*rs485conf).delay_rts_before_send = 0;
            (*rs485conf).delay_rts_after_send = 0;
        }
    }
    uart_sanitize_serial_rs485_delays(port, rs485conf);
    // Clear full-duplex and enabled flags, set RTS polarity to active high
    // to get to a defined state with the following properties:
    unsafe {
        (*rs485conf).flags = (((*rs485conf).flags as u64)
            & !(SER_RS485_RX_DURING_TX!() | SER_RS485_ENABLED!()
                | SER_RS485_TERMINATE_BUS!() | SER_RS485_RTS_AFTER_SEND!())) as u32;
        (*rs485conf).flags = (((*rs485conf).flags as u64) | SER_RS485_RTS_ON_SEND!())
            as u32;
    }
    if unsafe {
        device_property_read_bool(
            dev as *const device,
            c"rs485-rx-during-tx".as_ptr() as *const u8,
        )
    } {
        unsafe {
            (*rs485conf).flags = (((*rs485conf).flags as u64)
                | SER_RS485_RX_DURING_TX!()) as u32;
        }
    }
    if unsafe {
        device_property_read_bool(
            dev as *const device,
            c"linux,rs485-enabled-at-boot-time".as_ptr() as *const u8,
        )
    } {
        unsafe {
            (*rs485conf).flags = (((*rs485conf).flags as u64) | SER_RS485_ENABLED!())
                as u32;
        }
    }
    if unsafe {
        device_property_read_bool(
            dev as *const device,
            c"rs485-rts-active-low".as_ptr() as *const u8,
        )
    } {
        unsafe {
            (*rs485conf).flags = (((*rs485conf).flags as u64)
                & !SER_RS485_RTS_ON_SEND!()) as u32;
            (*rs485conf).flags = (((*rs485conf).flags as u64)
                | SER_RS485_RTS_AFTER_SEND!()) as u32;
        }
    }
    // Disabling termination by default is the safe choice:  Else if many
    // bus participants enable it, no communication is possible at all.
    // Works fine for short cables and users may enable for longer cables.
    desc = devm_gpiod_get_optional(
        dev,
        c"rs485-term".as_ptr() as *const u8,
        GPIOD_OUT_LOW,
    );
    if IS_ERR(desc as *const ()) {
        return unsafe {
            dev_err_probe(
                dev as *const device,
                PTR_ERR(desc as *const ()) as i32,
                c"Cannot get rs485-term-gpios\n".as_ptr() as *const u8,
            )
        };
    }
    unsafe {
        (*port).rs485_term_gpio = desc;
    }
    if !::slate_support::opaque_is_null(unsafe { (*port).rs485_term_gpio }) {
        unsafe {
            (*port).rs485_supported.flags = (((*port).rs485_supported.flags as u64)
                | SER_RS485_TERMINATE_BUS!()) as u32;
        }
    }
    dflags = (if (unsafe { (*rs485conf).flags as u64 }) & SER_RS485_RX_DURING_TX!()
        != 0 {
        GPIOD_OUT_HIGH as i32
    } else {
        GPIOD_OUT_LOW as i32
    }) as u32;
    desc = devm_gpiod_get_optional(
        dev,
        c"rs485-rx-during-tx".as_ptr() as *const u8,
        dflags,
    );
    if IS_ERR(desc as *const ()) {
        return unsafe {
            dev_err_probe(
                dev as *const device,
                PTR_ERR(desc as *const ()) as i32,
                c"Cannot get rs485-rx-during-tx-gpios\n".as_ptr() as *const u8,
            )
        };
    }
    unsafe {
        (*port).rs485_rx_during_tx_gpio = desc;
    }
    if !::slate_support::opaque_is_null(unsafe { (*port).rs485_rx_during_tx_gpio }) {
        unsafe {
            (*port).rs485_supported.flags = (((*port).rs485_supported.flags as u64)
                | SER_RS485_RX_DURING_TX!()) as u32;
        }
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_uart_get_rs485_mode_833: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut uart_port) -> i32>, *mut ()>(
        Some(uart_get_rs485_mode),
    )
};

/// Compile-time assertions for serial_rs485 layout
#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_834: [u8; 43] = *b"serial_base.description=Serial driver core\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_835: [u8; 48] = *b"serial_base.file=drivers/tty/serial/serial_base\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_836: [u8; 24] = *b"serial_base.license=GPL\0";

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_check_copy_size_1: [u8; 1] = *b"\0";

static __slate_asm_string_check_copy_size_2: [u8; 55] = *b"/home/takashi/c-corpus/linux/include/linux/ucopysize.h\0";

static __slate_asm_string_gpiod_set_value_cansleep_0: [u8; 1] = *b"\0";

static __slate_asm_string_gpiod_set_value_cansleep_1: [u8; 59] = *b"/home/takashi/c-corpus/linux/include/linux/gpio/consumer.h\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_serial_core_remove_one_port_5: [u8; 1] = *b"\0";

static __slate_asm_string_serial_core_remove_one_port_6: [u8; 62] = *b"/home/takashi/c-corpus/linux/drivers/tty/serial/serial_core.c\0";

static __slate_asm_string_uart_carrier_raised_2: [u8; 1] = *b"\0";

static __slate_asm_string_uart_carrier_raised_3: [u8; 62] = *b"/home/takashi/c-corpus/linux/drivers/tty/serial/serial_core.c\0";

static __slate_asm_string_uart_flush_buffer_1: [u8; 1] = *b"\0";

static __slate_asm_string_uart_flush_buffer_2: [u8; 62] = *b"/home/takashi/c-corpus/linux/drivers/tty/serial/serial_core.c\0";

static __slate_asm_string_uart_get_baud_rate_3: [u8; 1] = *b"\0";

static __slate_asm_string_uart_get_baud_rate_4: [u8; 62] = *b"/home/takashi/c-corpus/linux/drivers/tty/serial/serial_core.c\0";

static __slate_asm_string_uart_hangup_5: [u8; 26] = *b"hangup of detached port!\n\0";

static __slate_asm_string_uart_hangup_6: [u8; 62] = *b"/home/takashi/c-corpus/linux/drivers/tty/serial/serial_core.c\0";

static __slate_asm_string_uart_register_driver_0: [u8; 1] = *b"\0";

static __slate_asm_string_uart_register_driver_1: [u8; 62] = *b"/home/takashi/c-corpus/linux/drivers/tty/serial/serial_core.c\0";

static __slate_asm_string_uart_tty_port_shutdown_4: [u8; 34] = *b"detached port still initialized!\n\0";

static __slate_asm_string_uart_tty_port_shutdown_5: [u8; 62] = *b"/home/takashi/c-corpus/linux/drivers/tty/serial/serial_core.c\0";

static __slate_asm_string_uart_write_1: [u8; 1] = *b"\0";

static __slate_asm_string_uart_write_2: [u8; 62] = *b"/home/takashi/c-corpus/linux/drivers/tty/serial/serial_core.c\0";

static __slate_asm_string_uart_write_wakeup_0: [u8; 1] = *b"\0";

static __slate_asm_string_uart_write_wakeup_1: [u8; 62] = *b"/home/takashi/c-corpus/linux/drivers/tty/serial/serial_core.c\0";
