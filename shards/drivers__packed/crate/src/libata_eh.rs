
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
//! libata-eh.c - libata error handling
//!
//! Copyright 2006 Tejun Heo <htejun@gmail.com>
//!
//! libata documentation is available via 'make {ps|pdf}docs',
//! as Documentation/driver-api/libata.rst
//!
//! Hardware documentation available from http://www.t13.org/ and
//! http://www.sata-io.org/
//! @a is a power of 2 value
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
//! ARRAY_SIZE - get the number of elements in array @arr
//! @arr: array to be sized
//! LLVM integrated assembler cam merge adjacent string literals (like
//! C and GNU-as) passed to '.ascii', but not to '.asciz' and chokes on:
//!
//!   .asciz "MODULE_" "kvm" ;
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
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
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
//! Begin/end of an instrumentation safe region
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! warning conditions
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! issue num suppressed message on exit
//! strlen("ratelimit") + 1
//! label
//! Prevent speculative execution past this barrier.
//! const_*() definitions provide good compile-time optimizations when
//! the passed arguments can be resolved at compile time.
//! This counts to 15. Any more, it will return 16th argument.
//! We do the locked ops that don't return the old value as
//! a mask operation on a byte.
//! Defines x86 CPU feature bits
//! Compile time versions of __arch_hweightN()
//! ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
//! @n: parameter
//!
//! constant-capable log of base 2 calculation
//! - this can be used to initialise global variables from constant data, hence
//! the massive ternary operator construction
//!
//! selects the appropriately-sized optimised version depending on sizeof(n)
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
//! lower_32_bits - return bits 0-31 of a number
//! @n: the number we're accessing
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
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! LIST_HEAD_INIT - initialize a &struct list_head's links to point to itself
//! @name: name of the list_head
//! used to decode ioctl numbers..
//! The inline keyword gives the compiler room to decide to inline, or
//! not inline a function as it sees best.  However, as these functions
//! are called in both __init and non-__init functions, if they are not
//! inlined we will end up with a section mismatch error (of the type of
//! freeable items not being freed).  So we must use __always_inline here
//! to fix the problem.  If other functions in the future also end up in
//! this situation they will also need to be annotated as __always_inline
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
//! no-op
//! per-IO O_SYNC
//! File supports atomic writes
//! Must be a compile-time constant, so implement it as a macro
//! Bits set in the VMA until the stack is in its final location
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
//! number of env pointers
//! kunmap_local - Unmap a page mapped via kmap_local_page().
//! @__addr: An address within the page mapped
//!
//! @__addr can be any address within the mapped page.  Commonly it is the
//! address return from kmap_local_page(), but it can also include offsets.
//!
//! Unmapping should be done in the reverse order of the mapping.  See
//! kmap_local_page() for details.
//! Dummy dev_printk for disabled debugging statements to use whilst maintaining
//! gcc's format checking.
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
//! iterate over multi-page bvec
//! Maximum number of blkcg policies allowed to be registered concurrently.
//! Defined here to simplify include dependency.
//! See the comment in asm-generic/io.h about ioremap_np().
//! Number of standard BARs
//! Number of reset methods used in pci_reset_fn_methods array in pci.c
//! DMA_ATTR_WRITE_COMBINE: Specifies that writes to the mapping may be
//! buffered to improve performance.
//! The Well Known LUNS (SAM-3) in our int representation of a LUN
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
// The below are used to annotate code being checked. Internal only.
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
// The following macros are non-atomic versions of their non-underscored
// counterparts.
// Concatenate two parameters, but allow them to be expanded beforehand.
// N 32-bit words worth of info
// N 32-bit bug flags
// "tsc" Time Stamp Counter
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
// min_t - return minimum of two values, using the specified type
// @type: data type to use
// @x: first value
// @y: second value
// max_t - return maximum of two values, using the specified type
// @type: data type to use
// @x: first value
// @y: second value
// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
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
// No such device or address
// Argument list too long
// Out of memory
// Bad address
// Device or resource busy
// Not a typewriter
// Text file busy
// No space left on device
// Math result not representable
// Invalid system call number
// Value too large for defined data type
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
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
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
// __alloc_objs - Allocate objects of a given type using
// @KMALLOC: which size-based kmalloc wrapper to allocate with.
// @GFP: GFP flags for the allocation.
// @TYPE: type to allocate space for.
// @COUNT: how many @TYPE objects to allocate.
//
// Returns: Newly allocated pointer to (first) @TYPE of @COUNT-many
// allocated @TYPE objects, or NULL on failure.
// All kzalloc aliases for kmalloc_(obj|objs|flex).
// per-IO, return -EAGAIN if operation would block
// per-IO O_APPEND
// per-IO negation of O_APPEND
// Atomic Write
// buffered IO that drops the cache after reading or writing data
// mask of flags supported by the kernel
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// Set the IDR flag and the IDR_FREE tag
// Generate SD flag bits
// Implementation specific max size
// Device/Port type
// Root Port
// Link Control
// Root Control
// Link Control 2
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
// The maximum constant udelay/ndelay value picked out of thin air to prevent
// too long constant udelays/ndelays.
// Flexible array members are not allowed to be part of a union under
// C99, but this is not for any technical reason. Work around the
// limitation.
// DWORD 5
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
const ABORTED_COMMAND: i32 = 0x0bi32;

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

const EAGAIN: i32 = 11i32;

const EINVAL: i32 = 22i32;

const EIO: i32 = 5i32;

const ENODEV: i32 = 19i32;

const ENOENT: i32 = 2i32;

const EOPNOTSUPP: i32 = 95i32;

const EPIPE: i32 = 32i32;

const ERESTART: i32 = 85i32;

const HZ: i32 = 1000i32;

const IORESOURCE_IO: i32 = 0x00000100i32;

const IORESOURCE_MEM: i32 = 0x00000200i32;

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

const MSEC_PER_SEC: i64 = 1000i64;

macro_rules! PMSG_IS_AUTO {
    ($msg:expr) => {
        $msg.event & 0x0400 != 0
    };
}

const PM_EVENT_FREEZE: i32 = 0x0001i32;

const PM_EVENT_RESUME: i32 = 0x0010i32;

const REQUEST_SENSE: i32 = 0x03i32;

macro_rules! RQF_QUIET {
    () => {
        (1i32 << (__RQF_QUIET as i32)) as u32
    };
}

const SCSI_SENSE_BUFFERSIZE: i32 = 96i32;

const SRCU_READ_FLAVOR_FAST: i32 = 0x4i32;

const TASK_UNINTERRUPTIBLE: i32 = 0x00000002i32;

macro_rules! TP_ARGS__6 {
    ($ap:expr) => {
        $ap
    };
}

macro_rules! TP_ARGS__4 {
    ($qc:expr) => {
        $qc
    };
}

const UINT_MAX: u32 = !0u32;

macro_rules! UL {
    () => {
        _UL!()
    };
}

const UNIT_ATTENTION: i32 = 0x06i32;

macro_rules! _AC {
    () => {
        __AC!()
    };
}

const _BITOPS_LONG_SHIFT: i32 = 6i32;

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
        __acquire_shared_ctx_lock__8(($x) as *const srcu_struct);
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
macro_rules! __native_word__10 {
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

/// __release() - function to release context lock exclusively
/// @x: context lock instance pointer
///
/// No-op function that releases the given context lock instance @x.
macro_rules! __release__2 {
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
        __release_shared_ctx_lock__8(($x) as *const srcu_struct);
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
macro_rules! __sign_use__2 {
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

macro_rules! __types_ok {
    ($ux:expr, $uy:expr) => {
        __sign_use__2!($ux) & __sign_use__2!($uy)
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
macro_rules! __verify_pcpu_ptr__3 {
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
macro_rules! __verify_pcpu_ptr__4 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<i64>() as *const ();
        __vpp_verify;
    };
}

macro_rules! ata_id_has_dipm {
    ($id:expr) => {
        (unsafe {
            *$id.as_mut_ptr().wrapping_offset(ATA_ID_SATA_CAPABILITY as isize) as i32
        }) != 0x0000
            && (unsafe {
                *$id.as_mut_ptr().wrapping_offset(ATA_ID_SATA_CAPABILITY as isize) as i32
            }) != 0xffff
            && (unsafe {
                *$id.as_mut_ptr().wrapping_offset(ATA_ID_FEATURE_SUPP as isize) as i32
            }) & 1i32 << 3i32 != 0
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

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of__38 {
    ($ptr:expr) => {
        {
            let mut __v: *mut ata_port;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__133!() as isize)) as *mut ())
                    as *mut ata_port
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
macro_rules! container_of__82 {
    ($ptr:expr) => {
        {
            let mut __v: *mut scsi_cmnd;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__99!() as isize)) as *mut ())
                    as *mut scsi_cmnd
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

/// Subtract two ktime_t variables. rem = lhs -rhs:
macro_rules! ktime_sub {
    ($lhs:expr, $rhs:expr) => {
        $lhs.wrapping_sub($rhs)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__25 {
    ($ptr:expr) => {
        container_of__82!($ptr)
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
macro_rules! list_first_entry__29 {
    ($ptr:expr) => {
        unsafe { list_entry__25!((*$ptr).next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__19 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__25!((*$pos).$member.next) }
    };
}

/// Dummy printk for disabled debugging statements to use whilst maintaining
/// gcc's format checking.
macro_rules! no_printk__3 {
    () => {
        let mut __v: i32;
        __v = 0;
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
    () => {
        40u64
    };
}

macro_rules! offsetof {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, dev) as u64
    };
}

macro_rules! offsetof__99 {
    () => {
        core::mem::offset_of!(scsi_cmnd, eh_entry) as u64
    };
}

macro_rules! offsetof__133 {
    () => {
        core::mem::offset_of!(ata_port, fastdrain_timer) as u64
    };
}

macro_rules! pci_resource_end {
    ($dev:expr, $bar:expr) => {
        unsafe { (*pci_resource_n!($dev, $bar)).end }
    };
}

macro_rules! pci_resource_flags {
    ($dev:expr, $bar:expr) => {
        unsafe { (*pci_resource_n!($dev, $bar)).flags }
    };
}

macro_rules! pci_resource_len {
    ($dev:expr, $bar:expr) => {
        {
            let __v: u64 = if pci_resource_end!($dev, $bar) != 0 {
                resource_size(pci_resource_n!($dev, $bar) as *const resource)
            } else {
                0u64
            };
            __v
        }
    };
}

/// These helpers provide future and backwards compatibility
/// for accessing popular PCI BAR info
macro_rules! pci_resource_n {
    ($dev:expr, $bar:expr) => {
        unsafe { (*$dev).resource.as_mut_ptr().wrapping_offset(($bar) as isize) }
    };
}

macro_rules! pci_resource_start {
    ($dev:expr, $bar:expr) => {
        unsafe { (*pci_resource_n!($dev, $bar)).start }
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
macro_rules! printk__12 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr, $__VA_ARGS____6:expr, $__VA_ARGS____7:expr, $__VA_ARGS____8:expr, $__VA_ARGS____9:expr, $__VA_ARGS____10:expr, $__VA_ARGS____11:expr, $__VA_ARGS____12:expr, $__VA_ARGS____13:expr, $__VA_ARGS____14:expr, $__VA_ARGS____15:expr, $__VA_ARGS____16:expr, $__VA_ARGS____17:expr) => {
        printk_index_wrap!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3,
            $__VA_ARGS____4,
            $__VA_ARGS____5,
            $__VA_ARGS____6,
            $__VA_ARGS____7,
            $__VA_ARGS____8,
            $__VA_ARGS____9,
            $__VA_ARGS____10,
            $__VA_ARGS____11,
            $__VA_ARGS____12,
            $__VA_ARGS____13,
            $__VA_ARGS____14,
            $__VA_ARGS____15,
            $__VA_ARGS____16,
            $__VA_ARGS____17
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
macro_rules! printk__15 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr, $__VA_ARGS____6:expr, $__VA_ARGS____7:expr, $__VA_ARGS____8:expr, $__VA_ARGS____9:expr, $__VA_ARGS____10:expr, $__VA_ARGS____11:expr, $__VA_ARGS____12:expr, $__VA_ARGS____13:expr, $__VA_ARGS____14:expr, $__VA_ARGS____15:expr, $__VA_ARGS____16:expr, $__VA_ARGS____17:expr, $__VA_ARGS____18:expr, $__VA_ARGS____19:expr, $__VA_ARGS____20:expr, $__VA_ARGS____21:expr, $__VA_ARGS____22:expr, $__VA_ARGS____23:expr, $__VA_ARGS____24:expr, $__VA_ARGS____25:expr, $__VA_ARGS____26:expr, $__VA_ARGS____27:expr, $__VA_ARGS____28:expr, $__VA_ARGS____29:expr, $__VA_ARGS____30:expr, $__VA_ARGS____31:expr) => {
        printk_index_wrap!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3,
            $__VA_ARGS____4,
            $__VA_ARGS____5,
            $__VA_ARGS____6,
            $__VA_ARGS____7,
            $__VA_ARGS____8,
            $__VA_ARGS____9,
            $__VA_ARGS____10,
            $__VA_ARGS____11,
            $__VA_ARGS____12,
            $__VA_ARGS____13,
            $__VA_ARGS____14,
            $__VA_ARGS____15,
            $__VA_ARGS____16,
            $__VA_ARGS____17,
            $__VA_ARGS____18,
            $__VA_ARGS____19,
            $__VA_ARGS____20,
            $__VA_ARGS____21,
            $__VA_ARGS____22,
            $__VA_ARGS____23,
            $__VA_ARGS____24,
            $__VA_ARGS____25,
            $__VA_ARGS____26,
            $__VA_ARGS____27,
            $__VA_ARGS____28,
            $__VA_ARGS____29,
            $__VA_ARGS____30,
            $__VA_ARGS____31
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
macro_rules! printk__16 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr, $__VA_ARGS____6:expr, $__VA_ARGS____7:expr, $__VA_ARGS____8:expr, $__VA_ARGS____9:expr, $__VA_ARGS____10:expr, $__VA_ARGS____11:expr, $__VA_ARGS____12:expr, $__VA_ARGS____13:expr, $__VA_ARGS____14:expr, $__VA_ARGS____15:expr, $__VA_ARGS____16:expr, $__VA_ARGS____17:expr, $__VA_ARGS____18:expr) => {
        printk_index_wrap!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3,
            $__VA_ARGS____4,
            $__VA_ARGS____5,
            $__VA_ARGS____6,
            $__VA_ARGS____7,
            $__VA_ARGS____8,
            $__VA_ARGS____9,
            $__VA_ARGS____10,
            $__VA_ARGS____11,
            $__VA_ARGS____12,
            $__VA_ARGS____13,
            $__VA_ARGS____14,
            $__VA_ARGS____15,
            $__VA_ARGS____16,
            $__VA_ARGS____17,
            $__VA_ARGS____18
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
macro_rules! printk__8 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr, $__VA_ARGS____6:expr, $__VA_ARGS____7:expr) => {
        printk_index_wrap!(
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
macro_rules! printk {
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
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr, $__VA_ARGS____6:expr) => {
        printk_index_wrap!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3,
            $__VA_ARGS____4,
            $__VA_ARGS____5,
            $__VA_ARGS____6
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

macro_rules! raw_spin_lock_irqsave {
    ($lock:expr, $flags:expr) => {
        typecheck!(u64);
        $flags = unsafe { _raw_spin_lock_irqsave($lock) };
    };
}

macro_rules! raw_spin_unlock_irqrestore {
    ($lock:expr, $flags:expr) => {
        typecheck!(u64);
        unsafe { _raw_spin_unlock_irqrestore($lock, $flags) };
    };
}

const small_cpumask_bits: u32 = 64i32 as u32;

macro_rules! spin_lock_irqsave {
    ($lock:expr, $flags:expr) => {
        raw_spin_lock_irqsave!(spinlock_check($lock), $flags);
        __release__2!(spinlock_check($lock));
        __acquire__2!($lock);
    };
}

macro_rules! static_branch_unlikely__14 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const14(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                0i32 != 0i32,
            );
            __v = !(!branch) as i64;
            __v
        }
    };
}

macro_rules! static_branch_unlikely__15 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const15(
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
            branch = arch_static_branch__const6(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                0i32 != 0i32,
            );
            __v = !(!branch) as i64;
            __v
        }
    };
}

macro_rules! static_branch_unlikely__9 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const9(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                0i32 != 0i32,
            );
            __v = !(!branch) as i64;
            __v
        }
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

macro_rules! static_branch_unlikely__10 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const11(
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

macro_rules! static_branch_unlikely__11 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const12(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                0i32 != 0i32,
            );
            __v = !(!branch) as i64;
            __v
        }
    };
}

macro_rules! static_branch_unlikely__8 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const8(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                0i32 != 0i32,
            );
            __v = !(!branch) as i64;
            __v
        }
    };
}

macro_rules! static_branch_unlikely__5 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const5(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                0i32 != 0i32,
            );
            __v = !(!branch) as i64;
            __v
        }
    };
}

macro_rules! static_branch_unlikely__12 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const10(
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

macro_rules! static_branch_unlikely__6 {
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

macro_rules! static_branch_unlikely__13 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const13(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                0i32 != 0i32,
            );
            __v = !(!branch) as i64;
            __v
        }
    };
}

macro_rules! static_branch_unlikely__4 {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const4(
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

macro_rules! test_bit__2 {
    ($nr:expr, $addr:expr) => {
        bitop!($nr, $addr)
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

/// time_after_eq - returns true if the time a is after or the same as time b.
/// @a: first comparable as unsigned long
/// @b: second comparable as unsigned long
///
/// Return: %true is time a is after or the same as time b, otherwise %false.
macro_rules! time_after_eq {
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
            __v2 && ($a.wrapping_sub($b) as i64) >= 0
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

/// time_before_eq - returns true if the time a is before or the same as time b.
/// @a: first comparable as unsigned long
/// @b: second comparable as unsigned long
///
/// Return: %true is time a is before or the same as time b, otherwise %false.
macro_rules! time_before_eq {
    ($a:expr, $b:expr) => {
        time_after_eq!($b, $a)
    };
}

macro_rules! timer_container_of__3 {
    ($callback_timer:expr) => {
        container_of__38!($callback_timer)
    };
}

macro_rules! to_pci_dev {
    ($n:expr) => {
        {
            let mut __v: *mut pci_dev;
            __v = unsafe {
                (((($n) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof!(pci_dev) as isize)) as *mut ())
                    as *mut pci_dev
            };
            __v
        }
    };
}

macro_rules! to_scsi_target {
    ($d:expr) => {
        {
            let mut __v: *mut scsi_target;
            __v = unsafe {
                (((($d) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__2!() as isize)) as *mut ())
                    as *mut scsi_target
            };
            __v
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

macro_rules! va_end {
    () => {};
}

macro_rules! wake_up_all {
    ($x:expr) => {
        unsafe {
            __wake_up(
                $x,
                (0x00000001i32 | 0x00000002i32) as u32,
                0i32,
                core::ptr::null_mut::<()>(),
            )
        };
    };
}

unsafe extern "C" {
    static mut __SCK__WARN_trap: static_call_key;
    static kmsg_fops: file_operations;
    static mut system_state: u32;
    static mut this_cpu_off: u64;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut __cpu_online_mask: cpumask;
    static cpuinfo_op: seq_operations;
    static mut cpu_number: i32;
    static mut jiffies: u64;
    static mut system_percpu_wq: *mut workqueue_struct;
    static mut system_dfl_long_wq: *mut workqueue_struct;
    static mut sighand_cachep: *mut kmem_cache;
    static mut tracepoint_srcu: srcu_struct;
    static mut __SCK__tp_func_ata_eh_link_autopsy: static_call_key;
    static mut __tracepoint_ata_eh_link_autopsy: tracepoint;
    static mut __SCK__tp_func_ata_eh_link_autopsy_qc: static_call_key;
    static mut __tracepoint_ata_eh_link_autopsy_qc: tracepoint;
    static mut __SCK__tp_func_ata_eh_about_to_do: static_call_key;
    static mut __tracepoint_ata_eh_about_to_do: tracepoint;
    static mut __SCK__tp_func_ata_eh_done: static_call_key;
    static mut __tracepoint_ata_eh_done: tracepoint;
    static mut __SCK__tp_func_ata_link_hardreset_begin: static_call_key;
    static mut __tracepoint_ata_link_hardreset_begin: tracepoint;
    static mut __SCK__tp_func_ata_slave_hardreset_begin: static_call_key;
    static mut __tracepoint_ata_slave_hardreset_begin: tracepoint;
    static mut __SCK__tp_func_ata_link_softreset_begin: static_call_key;
    static mut __tracepoint_ata_link_softreset_begin: tracepoint;
    static mut __SCK__tp_func_ata_link_hardreset_end: static_call_key;
    static mut __tracepoint_ata_link_hardreset_end: tracepoint;
    static mut __SCK__tp_func_ata_slave_hardreset_end: static_call_key;
    static mut __tracepoint_ata_slave_hardreset_end: tracepoint;
    static mut __SCK__tp_func_ata_link_softreset_end: static_call_key;
    static mut __tracepoint_ata_link_softreset_end: tracepoint;
    static mut __SCK__tp_func_ata_link_postreset: static_call_key;
    static mut __tracepoint_ata_link_postreset: tracepoint;
    static mut __SCK__tp_func_ata_slave_postreset: static_call_key;
    static mut __tracepoint_ata_slave_postreset: tracepoint;
    static mut __SCK__tp_func_ata_std_sched_eh: static_call_key;
    static mut __tracepoint_ata_std_sched_eh: tracepoint;
    static mut __SCK__tp_func_ata_port_freeze: static_call_key;
    static mut __tracepoint_ata_port_freeze: tracepoint;
    static mut __SCK__tp_func_ata_port_thaw: static_call_key;
    static mut __tracepoint_ata_port_thaw: tracepoint;
    fn __WARN_trap(arg0: *mut bug_entry, ...);
    fn __SCT__WARN_trap(arg0: *mut bug_entry, ...);
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn snprintf(arg0: *mut u8, arg1: u64, arg2: *const u8, ...) -> i32;
    fn vscnprintf(
        arg0: *mut u8,
        arg1: u64,
        arg2: *const u8,
        arg3: core::ffi::VaList<'static>,
    ) -> i32;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_5();
    fn ____wrong_branch_error() -> bool;
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn __compiletime_assert_14();
    fn __compiletime_assert_15();
    fn __compiletime_assert_20();
    fn _raw_spin_lock_irqsave(arg0: *mut raw_spinlock) -> u64;
    fn _raw_spin_unlock_irqrestore(arg0: *mut raw_spinlock, arg1: u64);
    fn schedule_timeout_uninterruptible(arg0: i64) -> i64;
    fn schedule();
    fn __wake_up(arg0: *mut wait_queue_head, arg1: u32, arg2: i32, arg3: *mut ()) -> i32;
    fn prepare_to_wait(
        arg0: *mut wait_queue_head,
        arg1: *mut wait_queue_entry,
        arg2: i32,
    );
    fn finish_wait(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn autoremove_wake_function(
        arg0: *mut wait_queue_entry,
        arg1: u32,
        arg2: i32,
        arg3: *mut (),
    ) -> i32;
    fn wait_for_completion_timeout(arg0: *mut completion, arg1: u64) -> u64;
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_unlock(arg0: *mut mutex);
    fn rcu_is_watching() -> bool;
    fn __msecs_to_jiffies(arg0: u32) -> u64;
    fn add_timer(arg0: *mut timer_list);
    fn timer_delete_sync(arg0: *mut timer_list) -> i32;
    fn queue_delayed_work_on(
        arg0: i32,
        arg1: *mut workqueue_struct,
        arg2: *mut delayed_work,
        arg3: u64,
    ) -> bool;
    fn __compiletime_assert_167();
    fn __srcu_check_read_flavor(arg0: *mut srcu_struct, arg1: i32);
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_359();
    fn __compiletime_assert_384();
    fn cache_get_priv_group(arg0: *mut cacheinfo) -> *const attribute_group;
    fn scsi_build_sense_buffer(arg0: i32, arg1: *mut u8, arg2: u8, arg3: u8, arg4: u8);
    fn blk_abort_request(arg0: *mut request);
    fn __compiletime_assert_592();
    fn scsi_eh_finish_cmd(arg0: *mut scsi_cmnd, arg1: *mut list_head);
    fn scsi_eh_flush_done_q(arg0: *mut list_head);
    fn scsi_check_sense(arg0: *mut scsi_cmnd) -> u32;
    fn __scsi_format_command(
        arg0: *mut u8,
        arg1: u64,
        arg2: *const u8,
        arg3: u64,
    ) -> u64;
    fn scsi_schedule_eh(arg0: *mut Scsi_Host);
    fn cdrom_multisession(
        arg0: *mut cdrom_device_info,
        arg1: *mut cdrom_multisession,
    ) -> i32;
    fn ata_link_offline(arg0: *mut ata_link) -> bool;
    fn ata_msleep(arg0: *mut ata_port, arg1: u32);
    fn ata_qc_complete(arg0: *mut ata_queued_cmd);
    fn ata_set_mode(arg0: *mut ata_link, arg1: *mut *mut ata_device) -> i32;
    fn sata_scr_valid(arg0: *mut ata_link) -> i32;
    fn sata_scr_read(arg0: *mut ata_link, arg1: i32, arg2: *mut u32) -> i32;
    fn sata_scr_write(arg0: *mut ata_link, arg1: i32, arg2: u32) -> i32;
    fn sata_std_hardreset(arg0: *mut ata_link, arg1: *mut u32, arg2: u64) -> i32;
    fn ata_eh_analyze_ncq_error(arg0: *mut ata_link);
    fn ata_acpi_gtm(arg0: *mut ata_port, arg1: *mut ata_acpi_gtm) -> i32;
    fn ata_link_next(
        arg0: *mut ata_link,
        arg1: *mut ata_port,
        arg2: u32,
    ) -> *mut ata_link;
    fn ata_dev_next(
        arg0: *mut ata_device,
        arg1: *mut ata_link,
        arg2: u32,
    ) -> *mut ata_device;
    fn sata_sff_hardreset(arg0: *mut ata_link, arg1: *mut u32, arg2: u64) -> i32;
    fn __traceiter_ata_eh_link_autopsy(
        arg0: *mut (),
        arg1: *mut ata_device,
        arg2: u32,
        arg3: u32,
    ) -> i32;
    fn __SCT__tp_func_ata_eh_link_autopsy(
        arg0: *mut (),
        arg1: *mut ata_device,
        arg2: u32,
        arg3: u32,
    ) -> i32;
    fn __compiletime_assert_696();
    fn __traceiter_ata_eh_link_autopsy_qc(
        arg0: *mut (),
        arg1: *mut ata_queued_cmd,
    ) -> i32;
    fn __SCT__tp_func_ata_eh_link_autopsy_qc(
        arg0: *mut (),
        arg1: *mut ata_queued_cmd,
    ) -> i32;
    fn __compiletime_assert_703();
    fn __traceiter_ata_eh_about_to_do(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: u32,
        arg3: u32,
    ) -> i32;
    fn __SCT__tp_func_ata_eh_about_to_do(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: u32,
        arg3: u32,
    ) -> i32;
    fn __compiletime_assert_710();
    fn __traceiter_ata_eh_done(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: u32,
        arg3: u32,
    ) -> i32;
    fn __SCT__tp_func_ata_eh_done(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: u32,
        arg3: u32,
    ) -> i32;
    fn __compiletime_assert_717();
    fn __traceiter_ata_link_hardreset_begin(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: u64,
    ) -> i32;
    fn __SCT__tp_func_ata_link_hardreset_begin(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: u64,
    ) -> i32;
    fn __compiletime_assert_724();
    fn __traceiter_ata_slave_hardreset_begin(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: u64,
    ) -> i32;
    fn __SCT__tp_func_ata_slave_hardreset_begin(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: u64,
    ) -> i32;
    fn __compiletime_assert_731();
    fn __traceiter_ata_link_softreset_begin(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: u64,
    ) -> i32;
    fn __SCT__tp_func_ata_link_softreset_begin(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: u64,
    ) -> i32;
    fn __compiletime_assert_738();
    fn __traceiter_ata_link_hardreset_end(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: i32,
    ) -> i32;
    fn __SCT__tp_func_ata_link_hardreset_end(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: i32,
    ) -> i32;
    fn __compiletime_assert_745();
    fn __traceiter_ata_slave_hardreset_end(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: i32,
    ) -> i32;
    fn __SCT__tp_func_ata_slave_hardreset_end(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: i32,
    ) -> i32;
    fn __compiletime_assert_752();
    fn __traceiter_ata_link_softreset_end(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: i32,
    ) -> i32;
    fn __SCT__tp_func_ata_link_softreset_end(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: i32,
    ) -> i32;
    fn __compiletime_assert_759();
    fn __traceiter_ata_link_postreset(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: i32,
    ) -> i32;
    fn __SCT__tp_func_ata_link_postreset(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: i32,
    ) -> i32;
    fn __compiletime_assert_766();
    fn __traceiter_ata_slave_postreset(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: i32,
    ) -> i32;
    fn __SCT__tp_func_ata_slave_postreset(
        arg0: *mut (),
        arg1: *mut ata_link,
        arg2: *mut u32,
        arg3: i32,
    ) -> i32;
    fn __compiletime_assert_773();
    fn __traceiter_ata_std_sched_eh(arg0: *mut (), arg1: *mut ata_port) -> i32;
    fn __SCT__tp_func_ata_std_sched_eh(arg0: *mut (), arg1: *mut ata_port) -> i32;
    fn __compiletime_assert_780();
    fn __traceiter_ata_port_freeze(arg0: *mut (), arg1: *mut ata_port) -> i32;
    fn __SCT__tp_func_ata_port_freeze(arg0: *mut (), arg1: *mut ata_port) -> i32;
    fn __compiletime_assert_787();
    fn __traceiter_ata_port_thaw(arg0: *mut (), arg1: *mut ata_port) -> i32;
    fn __SCT__tp_func_ata_port_thaw(arg0: *mut (), arg1: *mut ata_port) -> i32;
    fn __compiletime_assert_794();
    fn ata_dev_phys_link(arg0: *mut ata_device) -> *mut ata_link;
    fn ata_force_cbl(arg0: *mut ata_port);
    fn ata_exec_internal(
        arg0: *mut ata_device,
        arg1: *mut ata_taskfile,
        arg2: *const u8,
        arg3: u32,
        arg4: *mut (),
        arg5: u32,
        arg6: u32,
    ) -> u32;
    fn ata_dev_read_id(
        arg0: *mut ata_device,
        arg1: *mut u32,
        arg2: u32,
        arg3: *mut u16,
    ) -> i32;
    fn ata_dev_revalidate(arg0: *mut ata_device, arg1: u32, arg2: u32) -> i32;
    fn ata_dev_configure(arg0: *mut ata_device) -> i32;
    fn ata_dev_power_set_standby(arg0: *mut ata_device);
    fn ata_dev_power_set_active(arg0: *mut ata_device);
    fn ata_dev_free_resources(arg0: *mut ata_device);
    fn ata_down_xfermask_limit(arg0: *mut ata_device, arg1: u32) -> i32;
    fn ata_dev_set_feature(arg0: *mut ata_device, arg1: u8, arg2: u8) -> u32;
    fn __ata_qc_complete(arg0: *mut ata_queued_cmd);
    fn ata_phys_link_online(arg0: *mut ata_link) -> bool;
    fn ata_phys_link_offline(arg0: *mut ata_link) -> bool;
    fn ata_adapter_is_online(arg0: *mut ata_port) -> bool;
    fn ata_dev_init(arg0: *mut ata_device);
    fn sata_down_spd_limit(arg0: *mut ata_link, arg1: u32) -> i32;
    fn ata_eh_get_ncq_success_sense(arg0: *mut ata_link) -> i32;
    fn ata_acpi_on_resume(arg0: *mut ata_port);
    fn ata_acpi_on_disable(arg0: *mut ata_device);
    fn ata_acpi_set_state(arg0: *mut ata_port, arg1: pm_message);
    fn ata_scsi_offline_dev(arg0: *mut ata_device) -> bool;
    fn ata_scsi_sense_is_valid(arg0: u8, arg1: u8, arg2: u8) -> bool;
    fn ata_scsi_set_sense(
        arg0: *mut ata_device,
        arg1: *mut scsi_cmnd,
        arg2: u8,
        arg3: u8,
        arg4: u8,
    );
    fn ata_scsi_requeue_deferred_qc(arg0: *mut ata_port, arg1: *mut scsi_cmnd) -> u32;
    fn sata_pmp_set_lpm(arg0: *mut ata_link, arg1: u32, arg2: u32) -> i32;
    fn sata_pmp_attach(arg0: *mut ata_device) -> i32;
    fn ata_sff_flush_pio_task(arg0: *mut ata_port);
    fn __compiletime_assert_878();
    fn __compiletime_assert_881();
    fn __compiletime_assert_891();
    fn __compiletime_assert_894();
    fn __compiletime_assert_897();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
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
struct qrwlock {
    __slate_anon_0: __SlateRecord_qrwlock_types_h_14,
    wait_lock: qspinlock,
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
struct lock_class_key {}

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

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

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

#[inline(always)]
fn get_current() -> *mut task_struct {
    if IS_ENABLED!() != 0 {
        let mut __v0: *mut task_struct;
        if true {
            unsafe { __compiletime_assert_5() };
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
union __SlateRecord_jump_label_h_95 {
    r#type: u64,
    entries: *mut jump_entry,
    next: *mut static_key_mod,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pgtable_64_types_h_21 {
    pte: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_mod {}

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

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits123U0,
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
            sym __tracepoint_ata_eh_link_autopsy,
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
struct perf_event {}

#[inline(always)]
fn arch_static_branch__const2(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_eh_link_autopsy_qc,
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
            sym __tracepoint_ata_eh_about_to_do,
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
fn arch_static_branch__const4(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_eh_done,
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
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[inline(always)]
fn arch_static_branch__const5(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_link_hardreset_begin,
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
struct pollfd {}

#[inline(always)]
fn arch_static_branch__const6(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_slave_hardreset_begin,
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
fn arch_static_branch__const7(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_link_softreset_begin,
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
fn arch_static_branch__const8(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_link_hardreset_end,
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
fn arch_static_branch__const9(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_slave_hardreset_end,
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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

#[inline(always)]
fn arch_static_branch__const10(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_link_softreset_end,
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
fn arch_static_branch__const11(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_link_postreset,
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
struct mutex_waiter {}

#[inline(always)]
fn arch_static_branch__const12(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_slave_postreset,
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
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

#[inline(always)]
fn arch_static_branch__const13(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_std_sched_eh,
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
fn arch_static_branch__const14(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_port_freeze,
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
struct futex_private_hash {}

#[inline(always)]
fn arch_static_branch__const15(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_ata_port_thaw,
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
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct orc_entry {
    sp_offset: i16,
    bp_offset: i16,
    __slate_bits_0: __slate_bits::__SlateBits130U0,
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

// LIST_HEAD - definition of a &struct list_head with initialization values
// @name: name of the list_head
fn INIT_LIST_HEAD(list: *mut list_head) {
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_14() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).next, list);
    }
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_15() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).prev, list);
    }
}

fn list_is_head(list: *const list_head, head: *const list_head) -> i32 {
    (list == head) as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

fn list_empty(head: *const list_head) -> i32 {
    let mut __v0: *mut list_head;
    if !(__native_word!()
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

fn __list_splice(list: *const list_head, prev: *mut list_head, next: *mut list_head) {
    let first: *mut list_head = unsafe { (*list).next };
    let last: *mut list_head = unsafe { (*list).prev };
    unsafe {
        (*first).prev = prev;
        (*prev).next = first;
        (*last).next = next;
        (*next).prev = last;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

fn list_splice_init(list: *mut list_head, head: *mut list_head) {
    if list_empty(list as *const list_head) == 0 {
        __list_splice(list as *const list_head, head, unsafe { (*head).next });
        INIT_LIST_HEAD(list);
    }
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
    (unsafe { test_bit__2!(cpumask_check(cpu as u32), (*cpumask).bits.as_ptr()) }) != 0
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
    __slate_bits_0: __slate_bits::__SlateBits131U0,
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
struct llist_head {
    first: *mut llist_node,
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
struct optimistic_spin_queue {
    tail: __SlateRecord_types_h_188,
}

#[inline(always)]
fn __acquire_ctx_lock__2(var: *const spinlock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__2(var: &spinlock) {}

#[inline(always)]
fn __release_ctx_lock__2(var: &spinlock) {}

#[inline(always)]
fn __release_shared_ctx_lock__2(var: &spinlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
}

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
struct rwlock {
    raw_lock: qrwlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

#[inline(always)]
fn __acquire_ctx_lock__4(var: &mutex) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[inline(always)]
fn __acquire_shared_ctx_lock__4(var: &mutex) {}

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
fn __release_ctx_lock__4(var: &mutex) {}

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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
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
struct audit_context {}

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
struct timerqueue_head {
    rb_root: rb_root_cached,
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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
struct rq_flags {}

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
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
}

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
    __slate_bits_0: __slate_bits::__SlateBits221U0,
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
struct syscall_user_dispatch {
    selector: *mut u8,
    offset: u64,
    len: u64,
    on_dispatch: bool,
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
struct vm_struct {}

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
struct user_namespace {}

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
struct mem_cgroup {}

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

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct mm_cid_pcpu {
    cid: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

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

#[inline(always)]
fn __acquire_ctx_lock__5(var: &seqlock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__5(var: &seqlock) {}

#[inline(always)]
fn __release_ctx_lock__5(var: &seqlock) {}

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
struct uprobe_xol_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uidgid_types_h_11 {
    val: u32,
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
struct xol_area {}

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
struct ldt_struct {}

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
    __slate_bits_0: __slate_bits::__SlateBits284U0,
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

// Number of contexts where an event can trigger:
//      task, softirq, hardirq, nmi.
#[repr(C)]
#[derive(Clone, Copy)]
struct wake_q_node {
    next: *mut wake_q_node,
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
    __slate_bits_0: __slate_bits::__SlateBits71U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits71U1,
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
    __slate_bits_2: __slate_bits::__SlateBits71U2,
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
// plug has ts that needs updating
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

fn reinit_completion(x: *mut completion) {
    unsafe {
        (*x).done = 0;
    }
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
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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

#[inline(always)]
fn __acquire_ctx_lock__6(var: &__ctx_lock_RCU) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__6(var: &__ctx_lock_RCU) {}

#[inline(always)]
fn __release_ctx_lock__6(var: &__ctx_lock_RCU) {}

#[inline(always)]
fn __release_shared_ctx_lock__6(var: &__ctx_lock_RCU) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __ctx_lock_RCU {}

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
struct kmem_cache {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct mnt_idmap {}

#[inline(always)]
fn __release_ctx_lock__7(var: &rw_semaphore) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

#[inline(always)]
fn __release_shared_ctx_lock__7(var: &rw_semaphore) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rw_semaphore {
    count: __SlateRecord_types_h_195,
    owner: __SlateRecord_types_h_195,
    osq: optimistic_spin_queue,
    wait_lock: raw_spinlock,
    first_waiter: *mut rwsem_waiter,
}

fn get_jiffies_64() -> u64 {
    unsafe { core::ptr::read_volatile(core::ptr::addr_of!(jiffies)) as u64 }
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

fn jiffies_to_msecs(j: u64) -> u32 {
    ((MSEC_PER_SEC / (HZ as i64)) as u64).wrapping_mul(j) as u32
}

fn _msecs_to_jiffies(m: u32) -> u64 {
    ((m as i64).wrapping_add(MSEC_PER_SEC / (HZ as i64)).wrapping_sub(1)
        / (MSEC_PER_SEC / (HZ as i64))) as u64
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
    rcu: callback_head,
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
struct pidfs_attr {}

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
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
}

fn queue_delayed_work(
    wq: *mut workqueue_struct,
    dwork: *mut delayed_work,
    delay: u64,
) -> bool {
    unsafe { queue_delayed_work_on(WORK_CPU_UNBOUND as i32, wq, dwork, delay) }
}

fn schedule_delayed_work(dwork: *mut delayed_work, delay: u64) -> bool {
    queue_delayed_work(unsafe { system_percpu_wq }, dwork, delay)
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
fn __acquire_shared_ctx_lock__8(var: *const srcu_struct) {}

#[inline(always)]
fn __release_ctx_lock__8(var: &srcu_struct) {}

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
fn __release_shared_ctx_lock__8(var: *const srcu_struct) {}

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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
}

fn __srcu_read_lock_fast(ssp: *mut srcu_struct) -> *mut srcu_ctr {
    let mut __v0: *mut srcu_ctr;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut srcu_ctr>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_167() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*ssp).srcu_ctrp) as *const *mut srcu_ctr,
        )
    };
    let scp: *mut srcu_ctr = __v0;
    if IS_ENABLED!() == 0 {
        __verify_pcpu_ptr__4!();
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
        __verify_pcpu_ptr__3!();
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
    __acquire_shared__2!(ssp);
    scp
}

fn __srcu_read_unlock_fast(ssp: *mut srcu_struct, scp: *mut srcu_ctr) {
    __release_shared__2!(ssp);
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    } // Avoid leaking the critical section.
    if IS_ENABLED!() == 0 {
        __verify_pcpu_ptr__4!();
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
        __verify_pcpu_ptr__3!();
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

// Values for SRCU Tree srcu_data ->srcu_reader_flavor, but also used by rcutorture.
// srcu_read_lock().
// srcu_read_lock_nmisafe().
// srcu_read_lock_fast_updown().
fn srcu_read_lock_fast_notrace(ssp: *mut srcu_struct) -> *mut srcu_ctr {
    let mut retval: *mut srcu_ctr = core::ptr::null_mut();
    srcu_check_read_flavor(ssp, SRCU_READ_FLAVOR_FAST);
    retval = __srcu_read_lock_fast(ssp);
    retval
}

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
struct backing_dev_info {}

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
    __slate_bits_0: __slate_bits::__SlateBits416U0,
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
struct fiemap_extent_info {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct poll_table_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_info_struct {}

#[inline(always)]
fn __acquire_shared_ctx_lock__9(var: &local_lock) {}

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
fn __release_ctx_lock__9(var: &local_lock) {}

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
fn __release_shared_ctx_lock__9(var: &local_lock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

#[repr(C)]
#[derive(Clone, Copy)]
struct local_lock {}

#[inline(always)]
fn __acquire_ctx_lock__10(var: &local_trylock) {}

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
fn __acquire_shared_ctx_lock__10(var: &local_trylock) {}

#[inline(always)]
fn __release_ctx_lock__10(var: &local_trylock) {}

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

#[inline(always)]
fn __release_shared_ctx_lock__10(var: &local_trylock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_cmd {}

#[repr(C)]
#[derive(Clone, Copy)]
struct local_trylock {
    acquired: u8,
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

#[inline(always)]
fn __acquire_ctx_lock__11(var: &__context_bitlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

#[inline(always)]
fn __acquire_shared_ctx_lock__11(var: &__context_bitlock) {}

#[inline(always)]
fn __release_ctx_lock__11(var: &__context_bitlock) {}

#[inline(always)]
fn __release_shared_ctx_lock__11(var: &__context_bitlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __context_bitlock {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hlist_bl_node {
    next: *mut hlist_bl_node,
    pprev: *mut *mut hlist_bl_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sock {}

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
struct upid {
    nr: i32,
    ns: *mut pid_namespace,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wake_irq {}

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
struct dev_pm_qos {}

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
union __SlateRecord_uio_h_78 {
    nr_segs: u64,
    folioq_slot: u8,
    xarray_start: i64,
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
fn task_rlimit(task: *const task_struct, limit: u32) -> u64 {
    let mut __v0: u64;
    if !(__native_word__2!()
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
struct module_param_attrs {}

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
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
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
struct disk_stats {}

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
union __SlateRecord_blk_types_h_239 {
    bi_cookie: u32,
    __bi_nr_segments: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkcg_gq {}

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
struct bio_alloc_cache {}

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
struct timer_rand_state {}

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
    __slate_bits_0: __slate_bits::__SlateBits566U0,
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
struct blk_mq_ctx {}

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
struct proc_dir_entry {}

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
struct hotplug_slot {}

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
union __SlateRecord_pci_h_547 {
    sriov: *mut pci_sriov,
    physfn: *mut pci_dev,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gpio_desc {}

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

// Resource type
// Resource extended types
// Userland may not map this resource
// No address assigned yet
fn resource_size(res: *const resource) -> u64 {
    unsafe { (*res).end.wrapping_sub((*res).start).wrapping_add(1) }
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

#[repr(C)]
#[derive(Clone, Copy)]
struct scsi_transport_template {}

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
struct bsg_device {}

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
struct scsi_device_handler {}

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
struct __SlateRecord_actypes_h_910 {
    r#type: u32,
    value: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_actypes_h_915 {
    r#type: u32,
    length: u32,
    pointer: *mut u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_actypes_h_921 {
    r#type: u32,
    length: u32,
    pointer: *mut u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_actypes_h_927 {
    r#type: u32,
    count: u32,
    elements: *mut acpi_object,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_actypes_h_933 {
    r#type: u32,
    actual_type: u32,
    handle: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_actypes_h_939 {
    r#type: u32,
    proc_id: u32,
    pblk_address: u64,
    pblk_length: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_actypes_h_946 {
    r#type: u32,
    system_level: u32,
    resource_order: u32,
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
    __slate_bits_0: __slate_bits::__SlateBits633U0,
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
    __slate_bits_0: __slate_bits::__SlateBits574U0,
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
union __SlateRecord_libata_h_586 {
    error: u8,
    feature: u8,
}

impl __SlateRecord_libata_h_586 {
    const ZERO: Self = Self {
        error: 0u8,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_libata_h_597 {
    status: u8,
    command: u8,
}

impl __SlateRecord_libata_h_597 {
    const ZERO: Self = Self {
        status: 0u8,
    };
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
struct bio_vec {
    bv_page: *mut page,
    bv_len: u32,
    bv_offset: u32,
}

#[repr(C, packed(4))]
#[derive(Clone, Copy)]
struct bvec_iter {
    bi_sector: u64,
    bi_size: u32,
    bi_idx: u32,
    bi_offset: u32,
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
    __slate_bits_0: __slate_bits::__SlateBits661U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits661U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits661U2,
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
    __slate_bits_3: __slate_bits::__SlateBits661U3,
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

#[repr(C, align(64))]
#[derive(Clone, Copy)]
union __SlateRecord_libata_h_771 {
    id: [u16; 256],
    gscr: [u32; 128],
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
struct compat_robust_list_head {
    list: compat_robust_list,
    futex_offset: i32,
    list_op_pending: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_libata_eh_c_2483 {
    command: u8,
    text: *const u8,
}

const SYSTEM_RESTART: u32 = 6;

const WORK_CPU_UNBOUND: u32 = 64;

const HRTIMER_MODE_ABS: u32 = 0;

const DMA_FROM_DEVICE: u32 = 2;

const DMA_NONE: u32 = 3;

const SAM_STAT_CHECK_CONDITION: u32 = 2;

const DID_OK: u32 = 0;

const DID_TIME_OUT: u32 = 3;

const NEEDS_RETRY: u32 = 8193;

const SUCCESS: u32 = 8194;

const ADD_TO_MLQUEUE: u32 = 8198;

const __RQF_QUIET: u32 = 7;

const SHOST_RECOVERY: u32 = 5;

const SHOST_CANCEL_RECOVERY: u32 = 6;

const SHOST_DEL_RECOVERY: u32 = 7;

const ATA_MAX_DEVICES: i32 = 2;

const ATA_ID_SATA_CAPABILITY: i32 = 76;

const ATA_ID_FEATURE_SUPP: i32 = 78;

const ATA_ID_CFS_ENABLE_2: i32 = 86;

const ATA_ID_COMMAND_SET_3: i32 = 119;

const ATA_ID_COMMAND_SET_4: i32 = 120;

const ATA_DEV1: i32 = 16;

const ATA_DEVICE_OBS: i32 = 160;

const ATA_BUSY: i32 = 128;

const ATA_DRDY: i32 = 64;

const ATA_DF: i32 = 32;

const ATA_DRQ: i32 = 8;

const ATA_SENSE: i32 = 2;

const ATA_ERR: i32 = 1;

const ATA_ICRC: i32 = 128;

const ATA_UNC: i32 = 64;

const ATA_IDNF: i32 = 16;

const ATA_ABORTED: i32 = 4;

const ATA_AMNF: i32 = 1;

const ATA_CMD_DEV_RESET: i32 = 8;

const ATA_CMD_CHK_POWER: i32 = 229;

const ATA_CMD_STANDBY: i32 = 226;

const ATA_CMD_IDLE: i32 = 227;

const ATA_CMD_EDD: i32 = 144;

const ATA_CMD_DOWNLOAD_MICRO: i32 = 146;

const ATA_CMD_DOWNLOAD_MICRO_DMA: i32 = 147;

const ATA_CMD_NOP: i32 = 0;

const ATA_CMD_FLUSH: i32 = 231;

const ATA_CMD_FLUSH_EXT: i32 = 234;

const ATA_CMD_ID_ATA: i32 = 236;

const ATA_CMD_ID_ATAPI: i32 = 161;

const ATA_CMD_SERVICE: i32 = 162;

const ATA_CMD_READ: i32 = 200;

const ATA_CMD_READ_EXT: i32 = 37;

const ATA_CMD_READ_QUEUED: i32 = 38;

const ATA_CMD_READ_STREAM_EXT: i32 = 43;

const ATA_CMD_READ_STREAM_DMA_EXT: i32 = 42;

const ATA_CMD_WRITE: i32 = 202;

const ATA_CMD_WRITE_EXT: i32 = 53;

const ATA_CMD_WRITE_QUEUED: i32 = 54;

const ATA_CMD_WRITE_STREAM_EXT: i32 = 59;

const ATA_CMD_WRITE_STREAM_DMA_EXT: i32 = 58;

const ATA_CMD_WRITE_FUA_EXT: i32 = 61;

const ATA_CMD_WRITE_QUEUED_FUA_EXT: i32 = 62;

const ATA_CMD_FPDMA_READ: i32 = 96;

const ATA_CMD_FPDMA_WRITE: i32 = 97;

const ATA_CMD_NCQ_NON_DATA: i32 = 99;

const ATA_CMD_FPDMA_SEND: i32 = 100;

const ATA_CMD_FPDMA_RECV: i32 = 101;

const ATA_CMD_PIO_READ: i32 = 32;

const ATA_CMD_PIO_READ_EXT: i32 = 36;

const ATA_CMD_PIO_WRITE: i32 = 48;

const ATA_CMD_PIO_WRITE_EXT: i32 = 52;

const ATA_CMD_READ_MULTI: i32 = 196;

const ATA_CMD_READ_MULTI_EXT: i32 = 41;

const ATA_CMD_WRITE_MULTI: i32 = 197;

const ATA_CMD_WRITE_MULTI_EXT: i32 = 57;

const ATA_CMD_WRITE_MULTI_FUA_EXT: i32 = 206;

const ATA_CMD_SET_FEATURES: i32 = 239;

const ATA_CMD_SET_MULTI: i32 = 198;

const ATA_CMD_PACKET: i32 = 160;

const ATA_CMD_VERIFY: i32 = 64;

const ATA_CMD_VERIFY_EXT: i32 = 66;

const ATA_CMD_WRITE_UNCORR_EXT: i32 = 69;

const ATA_CMD_STANDBYNOW1: i32 = 224;

const ATA_CMD_IDLEIMMEDIATE: i32 = 225;

const ATA_CMD_SLEEP: i32 = 230;

const ATA_CMD_INIT_DEV_PARAMS: i32 = 145;

const ATA_CMD_READ_NATIVE_MAX: i32 = 248;

const ATA_CMD_READ_NATIVE_MAX_EXT: i32 = 39;

const ATA_CMD_SET_MAX: i32 = 249;

const ATA_CMD_SET_MAX_EXT: i32 = 55;

const ATA_CMD_READ_LOG_EXT: i32 = 47;

const ATA_CMD_WRITE_LOG_EXT: i32 = 63;

const ATA_CMD_READ_LOG_DMA_EXT: i32 = 71;

const ATA_CMD_WRITE_LOG_DMA_EXT: i32 = 87;

const ATA_CMD_TRUSTED_NONDATA: i32 = 91;

const ATA_CMD_TRUSTED_RCV: i32 = 92;

const ATA_CMD_TRUSTED_RCV_DMA: i32 = 93;

const ATA_CMD_TRUSTED_SND: i32 = 94;

const ATA_CMD_TRUSTED_SND_DMA: i32 = 95;

const ATA_CMD_PMP_READ: i32 = 228;

const ATA_CMD_PMP_READ_DMA: i32 = 233;

const ATA_CMD_PMP_WRITE: i32 = 232;

const ATA_CMD_PMP_WRITE_DMA: i32 = 235;

const ATA_CMD_CONF_OVERLAY: i32 = 177;

const ATA_CMD_SEC_SET_PASS: i32 = 241;

const ATA_CMD_SEC_UNLOCK: i32 = 242;

const ATA_CMD_SEC_ERASE_PREP: i32 = 243;

const ATA_CMD_SEC_ERASE_UNIT: i32 = 244;

const ATA_CMD_SEC_FREEZE_LOCK: i32 = 245;

const ATA_CMD_SEC_DISABLE_PASS: i32 = 246;

const ATA_CMD_CONFIG_STREAM: i32 = 81;

const ATA_CMD_SMART: i32 = 176;

const ATA_CMD_MEDIA_LOCK: i32 = 222;

const ATA_CMD_MEDIA_UNLOCK: i32 = 223;

const ATA_CMD_DSM: i32 = 6;

const ATA_CMD_CHK_MED_CRD_TYP: i32 = 209;

const ATA_CMD_CFA_REQ_EXT_ERR: i32 = 3;

const ATA_CMD_CFA_WRITE_NE: i32 = 56;

const ATA_CMD_CFA_TRANS_SECT: i32 = 135;

const ATA_CMD_CFA_ERASE: i32 = 192;

const ATA_CMD_CFA_WRITE_MULT_NE: i32 = 205;

const ATA_CMD_REQ_SENSE_DATA: i32 = 11;

const ATA_CMD_SANITIZE_DEVICE: i32 = 180;

const ATA_CMD_ZAC_MGMT_IN: i32 = 74;

const ATA_CMD_ZAC_MGMT_OUT: i32 = 159;

const ATA_CMD_RESTORE: i32 = 16;

const ATA_CMD_READ_LONG: i32 = 34;

const ATA_CMD_READ_LONG_ONCE: i32 = 35;

const ATA_CMD_WRITE_LONG: i32 = 50;

const ATA_CMD_WRITE_LONG_ONCE: i32 = 51;

const XFER_PIO_0: i32 = 8;

const SETFEATURES_SATA_ENABLE: i32 = 16;

const SETFEATURES_SATA_DISABLE: i32 = 144;

const SATA_DIPM: i32 = 3;

const ATAPI_PKT_DMA: i32 = 1;

const ATA_CBL_SATA: i32 = 6;

const SCR_STATUS: i32 = 0;

const SCR_ERROR: i32 = 1;

const SCR_CONTROL: i32 = 2;

const SERR_DATA_RECOVERED: i32 = 1;

const SERR_COMM_RECOVERED: i32 = 2;

const SERR_DATA: i32 = 256;

const SERR_PERSISTENT: i32 = 512;

const SERR_PROTOCOL: i32 = 1024;

const SERR_INTERNAL: i32 = 2048;

const SERR_PHYRDY_CHG: i32 = 65536;

const SERR_PHY_INT_ERR: i32 = 131072;

const SERR_COMM_WAKE: i32 = 262144;

const SERR_10B_8B_ERR: i32 = 524288;

const SERR_DISPARITY: i32 = 1048576;

const SERR_CRC: i32 = 2097152;

const SERR_HANDSHAKE: i32 = 4194304;

const SERR_LINK_SEQ_ERR: i32 = 8388608;

const SERR_TRANS_ST_ERROR: i32 = 16777216;

const SERR_UNRECOG_FIS: i32 = 33554432;

const SERR_DEV_XCHG: i32 = 67108864;

const ATA_PROT_FLAG_ATAPI: u32 = 8;

const ATA_PROT_NODATA: u32 = 0;

const ATAPI_PROT_NODATA: u32 = 8;

const ATAPI_PROT_PIO: u32 = 9;

const ATAPI_PROT_DMA: u32 = 10;

const ATA_DFLAG_NCQ: u32 = 8;

const ATA_DFLAG_PIO: u32 = 131072;

const ATA_DFLAG_NCQ_OFF: u32 = 262144;

const ATA_DFLAG_SLEEPING: u32 = 524288;

const ATA_DFLAG_DUBIOUS_XFER: u32 = 1048576;

const ATA_DFLAG_RESUMING: u32 = 33554432;

const ATA_DFLAG_DETACH: u32 = 67108864;

const ATA_DFLAG_DETACHED: u32 = 134217728;

const ATA_DFLAG_D_SENSE: u32 = 2147483648;

const ATA_MAX_QUEUE: i32 = 32;

const ATA_TAG_INTERNAL: i32 = 32;

const ATA_ALL_DEVICES: i32 = 3;

const ATA_TFLAG_LBA48: i32 = 1;

const ATA_TFLAG_ISADDR: i32 = 2;

const ATA_TFLAG_DEVICE: i32 = 4;

const ATA_TFLAG_LBA: i32 = 16;

const ATA_DEV_UNKNOWN: i32 = 0;

const ATA_DEV_ATA: i32 = 1;

const ATA_DEV_ATAPI: i32 = 3;

const ATA_DEV_PMP: i32 = 5;

const ATA_DEV_SEMB: i32 = 7;

const ATA_DEV_SEMB_UNSUP: i32 = 8;

const ATA_DEV_ZAC: i32 = 9;

const ATA_DEV_NONE: i32 = 11;

const ATA_LFLAG_NO_HRST: i32 = 2;

const ATA_LFLAG_NO_SRST: i32 = 4;

const ATA_LFLAG_ASSUME_ATA: i32 = 8;

const ATA_LFLAG_ASSUME_SEMB: i32 = 16;

const ATA_LFLAG_ASSUME_CLASS: i32 = 24;

const ATA_LFLAG_NO_RETRY: i32 = 32;

const ATA_LFLAG_DISABLED: i32 = 64;

const ATA_LFLAG_NO_LPM: i32 = 256;

const ATA_LFLAG_RST_ONCE: i32 = 512;

const ATA_LFLAG_CHANGED: i32 = 1024;

const ATA_FLAG_SLAVE_POSS: i32 = 1;

const ATA_FLAG_PIO_DMA: i32 = 128;

const ATA_FLAG_PMP: i32 = 524288;

const ATA_FLAG_NO_DIPM: i32 = 8388608;

const ATA_FLAG_SAS_HOST: i32 = 16777216;

const ATA_PFLAG_EH_PENDING: i32 = 1;

const ATA_PFLAG_EH_IN_PROGRESS: i32 = 2;

const ATA_PFLAG_FROZEN: i32 = 4;

const ATA_PFLAG_RECOVERED: i32 = 8;

const ATA_PFLAG_LOADING: i32 = 16;

const ATA_PFLAG_SCSI_HOTPLUG: i32 = 64;

const ATA_PFLAG_INITIALIZING: i32 = 128;

const ATA_PFLAG_RESETTING: i32 = 256;

const ATA_PFLAG_UNLOADING: i32 = 512;

const ATA_PFLAG_UNLOADED: i32 = 1024;

const ATA_PFLAG_RESUMING: i32 = 65536;

const ATA_PFLAG_SUSPENDED: i32 = 131072;

const ATA_PFLAG_PM_PENDING: i32 = 262144;

const ATA_QCFLAG_ACTIVE: i32 = 1;

const ATA_QCFLAG_IO: i32 = 8;

const ATA_QCFLAG_QUIET: i32 = 64;

const ATA_QCFLAG_RETRY: i32 = 128;

const ATA_QCFLAG_EH: i32 = 65536;

const ATA_QCFLAG_SENSE_VALID: i32 = 131072;

const ATA_QCFLAG_EH_SUCCESS_CMD: i32 = 524288;

const ATA_SHIFT_PIO: i32 = 0;

const ATA_ERING_SIZE: i32 = 32;

const ATA_EH_DESC_LEN: i32 = 80;

const ATA_EH_REVALIDATE: i32 = 1;

const ATA_EH_SOFTRESET: i32 = 2;

const ATA_EH_HARDRESET: i32 = 4;

const ATA_EH_RESET: i32 = 6;

const ATA_EH_ENABLE_LINK: i32 = 8;

const ATA_EH_PARK: i32 = 32;

const ATA_EH_GET_SUCCESS_SENSE: i32 = 64;

const ATA_EH_SET_ACTIVE: i32 = 128;

const ATA_EH_PERDEV_MASK: i32 = 225;

const ATA_EH_ALL_ACTIONS: i32 = 15;

const ATA_EHI_HOTPLUGGED: i32 = 1;

const ATA_EHI_NO_AUTOPSY: i32 = 4;

const ATA_EHI_QUIET: i32 = 8;

const ATA_EHI_NO_RECOVERY: i32 = 16;

const ATA_EHI_DID_SOFTRESET: i32 = 65536;

const ATA_EHI_DID_HARDRESET: i32 = 131072;

const ATA_EHI_PRINTINFO: i32 = 262144;

const ATA_EHI_SETMODE: i32 = 524288;

const ATA_EHI_DID_RESET: i32 = 196608;

const ATA_EHI_TO_SLAVE_MASK: i32 = 12;

const ATA_EH_MAX_TRIES: i32 = 5;

const ATA_EH_DEV_TRIES: i32 = 3;

const ATA_EH_CMD_TIMEOUT_TABLE_SIZE: i32 = 9;

const AC_ERR_DEV: u32 = 1;

const AC_ERR_HSM: u32 = 2;

const AC_ERR_TIMEOUT: u32 = 4;

const AC_ERR_MEDIA: u32 = 8;

const AC_ERR_ATA_BUS: u32 = 16;

const AC_ERR_HOST_BUS: u32 = 32;

const AC_ERR_SYSTEM: u32 = 64;

const AC_ERR_INVALID: u32 = 128;

const AC_ERR_OTHER: u32 = 256;

const AC_ERR_NODEV_HINT: u32 = 512;

const AC_ERR_NCQ: u32 = 1024;

const ATA_LPM_UNKNOWN: u32 = 0;

const ATA_LPM_MAX_POWER: u32 = 1;

const ATA_LPM_MED_POWER_WITH_DIPM: u32 = 3;

const ATA_LPM_EMPTY: u32 = 1;

const ATA_LPM_HIPM: u32 = 2;

const ATA_LITER_EDGE: u32 = 0;

const ATA_LITER_HOST_FIRST: u32 = 1;

const ATA_LITER_PMP_FIRST: u32 = 2;

const ATA_DITER_ENABLED: u32 = 0;

const ATA_DITER_ALL: u32 = 2;

const ATA_DITER_ALL_REVERSE: u32 = 3;

const ATA_READID_POSTRESET: i32 = 1;

const ATA_DNXFER_PIO: i32 = 0;

const ATA_DNXFER_DMA: i32 = 1;

const ATA_DNXFER_40C: i32 = 2;

const ATA_DNXFER_FORCE_PIO: i32 = 3;

const ATA_DNXFER_FORCE_PIO0: i32 = 4;

const ATA_DNXFER_QUIET: i32 = -2147483648;

const ATA_EH_SPDN_NCQ_OFF: i32 = 1;

const ATA_EH_SPDN_SPEED_DOWN: i32 = 2;

const ATA_EH_SPDN_FALLBACK_TO_PIO: i32 = 4;

const ATA_EH_SPDN_KEEP_ERRORS: i32 = 8;

const ATA_EFLAG_IS_IO: i32 = 1;

const ATA_EFLAG_DUBIOUS_XFER: i32 = 2;

const ATA_EFLAG_OLD_ER: i32 = -2147483648;

const ATA_ECAT_ATA_BUS: i32 = 1;

const ATA_ECAT_TOUT_HSM: i32 = 2;

const ATA_ECAT_UNK_DEV: i32 = 3;

const ATA_ECAT_DUBIOUS_NONE: i32 = 4;

const ATA_EH_CMD_DFL_TIMEOUT: i32 = 5000;

const ATA_EH_RESET_COOL_DOWN: i32 = 5000;

const ATA_EH_PRERESET_TIMEOUT: i32 = 10000;

const ATA_EH_FASTDRAIN_INTERVAL: i32 = 3000;

const ATA_EH_UA_TRIES: i32 = 5;

const ATA_EH_PROBE_TRIAL_INTERVAL: i32 = 60000;

const ATA_EH_PROBE_TRIALS: i32 = 2;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits284U0 {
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
    pub struct __SlateBits71U0 {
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
    pub struct __SlateBits71U1 {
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
    #[bitfields::bitfield(u32, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits768U0 {
        #[bits(30)]
        pub options: u32,
        #[bits(2)]
        pub mc_flags: u32,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits768U1 {
        #[bits(2)]
        pub sanyo_slot: u8,
        #[bits(1)]
        pub keeplocked: u8,
        #[bits(5)]
        pub reserved: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits661U0 {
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
    pub struct __SlateBits658U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits661U1 {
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
    pub struct __SlateBits661U2 {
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
    pub struct __SlateBits661U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u64, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits71U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits123U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits131U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits566U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits416U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits633U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits574U0 {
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
    pub struct __SlateBits130U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits221U0 {
        #[bits(1)]
        pub faultable: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits834U0 {
        #[bits(1)]
        pub create: u32,
        #[bits(1)]
        pub single_lun: u32,
        #[bits(1)]
        pub pdt_1f_for_no_lun: u32,
        #[bits(1)]
        pub no_report_luns: u32,
        #[bits(1)]
        pub expecting_lun_change: u32,
        #[bits(3, access = na)]
        pub __slate_pad_5: u8,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits833U0 {
        pub bytes: [u8; 8],
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits838U0 {
        #[bits(1)]
        pub tag_alloc_policy_rr: bool,
        #[bits(1)]
        pub track_queue_depth: u32,
        #[bits(2)]
        pub supported_mode: u32,
        #[bits(1)]
        pub emulated: u32,
        #[bits(1)]
        pub skip_settle_delay: u32,
        #[bits(1)]
        pub no_write_same: u32,
        #[bits(1)]
        pub host_tagset: u32,
        #[bits(1)]
        pub queuecommand_may_block: u32,
        #[bits(7, access = na)]
        pub __slate_pad_8: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits835U0 {
        #[bits(2)]
        pub active_mode: u32,
        #[bits(1)]
        pub host_self_blocked: u32,
        #[bits(1)]
        pub reverse_ordering: u32,
        #[bits(1)]
        pub tmf_in_progress: u32,
        #[bits(1)]
        pub no_write_same: u32,
        #[bits(1)]
        pub host_tagset: u32,
        #[bits(1)]
        pub queuecommand_may_block: u32,
        #[bits(1)]
        pub short_inquiry: u32,
        #[bits(1)]
        pub no_scsi2_lun_in_cdb: u32,
        #[bits(6, access = na)]
        pub __slate_pad_9: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits448U0 {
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
    pub struct __SlateBits792U0 {
        #[bits(1)]
        pub per_func_slot: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits787U0 {
        #[bits(3)]
        pub pcie_mpss: u8,
        #[bits(5, access = na)]
        pub __slate_pad_1: u8,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits787U1 {
        pub bytes: [u8; 3],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits787U2 {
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
    pub struct __SlateBits787U3 {
        pub bytes: [u8; 6],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits787U4 {
        #[bits(1)]
        pub pasid_required: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits123U0 {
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

impl __slate_bits::__SlateBits130U0 {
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

impl __slate_bits::__SlateBits833U0 {
    const fn __get_manage_system_start_stop(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 1) as u32
    }
    const fn __set_manage_system_start_stop(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 1, value as u128)
    }
    const fn __get_manage_runtime_start_stop(&self) -> u32 {
        bitint::load_bits(&self.bytes, 1, 1) as u32
    }
    const fn __set_manage_runtime_start_stop(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 1, 1, value as u128)
    }
    const fn __get_manage_shutdown(&self) -> u32 {
        bitint::load_bits(&self.bytes, 2, 1) as u32
    }
    const fn __set_manage_shutdown(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 2, 1, value as u128)
    }
    const fn __get_manage_restart(&self) -> u32 {
        bitint::load_bits(&self.bytes, 3, 1) as u32
    }
    const fn __set_manage_restart(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 3, 1, value as u128)
    }
    const fn __get_force_runtime_start_on_system_start(&self) -> u32 {
        bitint::load_bits(&self.bytes, 4, 1) as u32
    }
    const fn __set_force_runtime_start_on_system_start(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 4, 1, value as u128)
    }
    const fn __get_is_ata(&self) -> u32 {
        bitint::load_bits(&self.bytes, 5, 1) as u32
    }
    const fn __set_is_ata(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 5, 1, value as u128)
    }
    const fn __get_removable(&self) -> u32 {
        bitint::load_bits(&self.bytes, 6, 1) as u32
    }
    const fn __set_removable(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 6, 1, value as u128)
    }
    const fn __get_changed(&self) -> u32 {
        bitint::load_bits(&self.bytes, 7, 1) as u32
    }
    const fn __set_changed(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 7, 1, value as u128)
    }
    const fn __get_busy(&self) -> u32 {
        bitint::load_bits(&self.bytes, 8, 1) as u32
    }
    const fn __set_busy(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 8, 1, value as u128)
    }
    const fn __get_lockable(&self) -> u32 {
        bitint::load_bits(&self.bytes, 9, 1) as u32
    }
    const fn __set_lockable(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 9, 1, value as u128)
    }
    const fn __get_locked(&self) -> u32 {
        bitint::load_bits(&self.bytes, 10, 1) as u32
    }
    const fn __set_locked(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 10, 1, value as u128)
    }
    const fn __get_borken(&self) -> u32 {
        bitint::load_bits(&self.bytes, 11, 1) as u32
    }
    const fn __set_borken(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 11, 1, value as u128)
    }
    const fn __get_disconnect(&self) -> u32 {
        bitint::load_bits(&self.bytes, 12, 1) as u32
    }
    const fn __set_disconnect(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 12, 1, value as u128)
    }
    const fn __get_soft_reset(&self) -> u32 {
        bitint::load_bits(&self.bytes, 13, 1) as u32
    }
    const fn __set_soft_reset(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 13, 1, value as u128)
    }
    const fn __get_sdtr(&self) -> u32 {
        bitint::load_bits(&self.bytes, 14, 1) as u32
    }
    const fn __set_sdtr(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 14, 1, value as u128)
    }
    const fn __get_wdtr(&self) -> u32 {
        bitint::load_bits(&self.bytes, 15, 1) as u32
    }
    const fn __set_wdtr(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 15, 1, value as u128)
    }
    const fn __get_ppr(&self) -> u32 {
        bitint::load_bits(&self.bytes, 16, 1) as u32
    }
    const fn __set_ppr(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 16, 1, value as u128)
    }
    const fn __get_tagged_supported(&self) -> u32 {
        bitint::load_bits(&self.bytes, 17, 1) as u32
    }
    const fn __set_tagged_supported(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 17, 1, value as u128)
    }
    const fn __get_simple_tags(&self) -> u32 {
        bitint::load_bits(&self.bytes, 18, 1) as u32
    }
    const fn __set_simple_tags(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 18, 1, value as u128)
    }
    const fn __get_was_reset(&self) -> u32 {
        bitint::load_bits(&self.bytes, 19, 1) as u32
    }
    const fn __set_was_reset(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 19, 1, value as u128)
    }
    const fn __get_expecting_cc_ua(&self) -> u32 {
        bitint::load_bits(&self.bytes, 20, 1) as u32
    }
    const fn __set_expecting_cc_ua(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 20, 1, value as u128)
    }
    const fn __get_use_10_for_rw(&self) -> u32 {
        bitint::load_bits(&self.bytes, 21, 1) as u32
    }
    const fn __set_use_10_for_rw(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 21, 1, value as u128)
    }
    const fn __get_use_10_for_ms(&self) -> u32 {
        bitint::load_bits(&self.bytes, 22, 1) as u32
    }
    const fn __set_use_10_for_ms(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 22, 1, value as u128)
    }
    const fn __get_set_dbd_for_ms(&self) -> u32 {
        bitint::load_bits(&self.bytes, 23, 1) as u32
    }
    const fn __set_set_dbd_for_ms(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 23, 1, value as u128)
    }
    const fn __get_read_before_ms(&self) -> u32 {
        bitint::load_bits(&self.bytes, 24, 1) as u32
    }
    const fn __set_read_before_ms(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 24, 1, value as u128)
    }
    const fn __get_no_report_opcodes(&self) -> u32 {
        bitint::load_bits(&self.bytes, 25, 1) as u32
    }
    const fn __set_no_report_opcodes(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 25, 1, value as u128)
    }
    const fn __get_no_write_same(&self) -> u32 {
        bitint::load_bits(&self.bytes, 26, 1) as u32
    }
    const fn __set_no_write_same(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 26, 1, value as u128)
    }
    const fn __get_use_16_for_rw(&self) -> u32 {
        bitint::load_bits(&self.bytes, 27, 1) as u32
    }
    const fn __set_use_16_for_rw(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 27, 1, value as u128)
    }
    const fn __get_use_16_for_sync(&self) -> u32 {
        bitint::load_bits(&self.bytes, 28, 1) as u32
    }
    const fn __set_use_16_for_sync(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 28, 1, value as u128)
    }
    const fn __get_skip_ms_page_8(&self) -> u32 {
        bitint::load_bits(&self.bytes, 29, 1) as u32
    }
    const fn __set_skip_ms_page_8(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 29, 1, value as u128)
    }
    const fn __get_skip_ms_page_3f(&self) -> u32 {
        bitint::load_bits(&self.bytes, 30, 1) as u32
    }
    const fn __set_skip_ms_page_3f(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 30, 1, value as u128)
    }
    const fn __get_skip_vpd_pages(&self) -> u32 {
        bitint::load_bits(&self.bytes, 31, 1) as u32
    }
    const fn __set_skip_vpd_pages(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 31, 1, value as u128)
    }
    const fn __get_try_vpd_pages(&self) -> u32 {
        bitint::load_bits(&self.bytes, 32, 1) as u32
    }
    const fn __set_try_vpd_pages(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 32, 1, value as u128)
    }
    const fn __get_use_192_bytes_for_3f(&self) -> u32 {
        bitint::load_bits(&self.bytes, 33, 1) as u32
    }
    const fn __set_use_192_bytes_for_3f(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 33, 1, value as u128)
    }
    const fn __get_no_start_on_add(&self) -> u32 {
        bitint::load_bits(&self.bytes, 34, 1) as u32
    }
    const fn __set_no_start_on_add(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 34, 1, value as u128)
    }
    const fn __get_allow_restart(&self) -> u32 {
        bitint::load_bits(&self.bytes, 35, 1) as u32
    }
    const fn __set_allow_restart(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 35, 1, value as u128)
    }
    const fn __get_start_stop_pwr_cond(&self) -> u32 {
        bitint::load_bits(&self.bytes, 36, 1) as u32
    }
    const fn __set_start_stop_pwr_cond(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 36, 1, value as u128)
    }
    const fn __get_no_uld_attach(&self) -> u32 {
        bitint::load_bits(&self.bytes, 37, 1) as u32
    }
    const fn __set_no_uld_attach(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 37, 1, value as u128)
    }
    const fn __get_select_no_atn(&self) -> u32 {
        bitint::load_bits(&self.bytes, 38, 1) as u32
    }
    const fn __set_select_no_atn(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 38, 1, value as u128)
    }
    const fn __get_fix_capacity(&self) -> u32 {
        bitint::load_bits(&self.bytes, 39, 1) as u32
    }
    const fn __set_fix_capacity(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 39, 1, value as u128)
    }
    const fn __get_guess_capacity(&self) -> u32 {
        bitint::load_bits(&self.bytes, 40, 1) as u32
    }
    const fn __set_guess_capacity(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 40, 1, value as u128)
    }
    const fn __get_retry_hwerror(&self) -> u32 {
        bitint::load_bits(&self.bytes, 41, 1) as u32
    }
    const fn __set_retry_hwerror(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 41, 1, value as u128)
    }
    const fn __get_last_sector_bug(&self) -> u32 {
        bitint::load_bits(&self.bytes, 42, 1) as u32
    }
    const fn __set_last_sector_bug(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 42, 1, value as u128)
    }
    const fn __get_no_read_disc_info(&self) -> u32 {
        bitint::load_bits(&self.bytes, 43, 1) as u32
    }
    const fn __set_no_read_disc_info(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 43, 1, value as u128)
    }
    const fn __get_no_read_capacity_16(&self) -> u32 {
        bitint::load_bits(&self.bytes, 44, 1) as u32
    }
    const fn __set_no_read_capacity_16(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 44, 1, value as u128)
    }
    const fn __get_try_rc_10_first(&self) -> u32 {
        bitint::load_bits(&self.bytes, 45, 1) as u32
    }
    const fn __set_try_rc_10_first(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 45, 1, value as u128)
    }
    const fn __get_security_supported(&self) -> u32 {
        bitint::load_bits(&self.bytes, 46, 1) as u32
    }
    const fn __set_security_supported(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 46, 1, value as u128)
    }
    const fn __get_is_visible(&self) -> u32 {
        bitint::load_bits(&self.bytes, 47, 1) as u32
    }
    const fn __set_is_visible(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 47, 1, value as u128)
    }
    const fn __get_wce_default_on(&self) -> u32 {
        bitint::load_bits(&self.bytes, 48, 1) as u32
    }
    const fn __set_wce_default_on(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 48, 1, value as u128)
    }
    const fn __get_no_dif(&self) -> u32 {
        bitint::load_bits(&self.bytes, 49, 1) as u32
    }
    const fn __set_no_dif(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 49, 1, value as u128)
    }
    const fn __get_broken_fua(&self) -> u32 {
        bitint::load_bits(&self.bytes, 50, 1) as u32
    }
    const fn __set_broken_fua(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 50, 1, value as u128)
    }
    const fn __get_lun_in_cdb(&self) -> u32 {
        bitint::load_bits(&self.bytes, 51, 1) as u32
    }
    const fn __set_lun_in_cdb(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 51, 1, value as u128)
    }
    const fn __get_unmap_limit_for_ws(&self) -> u32 {
        bitint::load_bits(&self.bytes, 52, 1) as u32
    }
    const fn __set_unmap_limit_for_ws(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 52, 1, value as u128)
    }
    const fn __get_rpm_autosuspend(&self) -> u32 {
        bitint::load_bits(&self.bytes, 53, 1) as u32
    }
    const fn __set_rpm_autosuspend(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 53, 1, value as u128)
    }
    const fn __get_ignore_media_change(&self) -> u32 {
        bitint::load_bits(&self.bytes, 54, 1) as u32
    }
    const fn __set_ignore_media_change(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 54, 1, value as u128)
    }
    const fn __get_silence_suspend(&self) -> u32 {
        bitint::load_bits(&self.bytes, 55, 1) as u32
    }
    const fn __set_silence_suspend(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 55, 1, value as u128)
    }
    const fn __get_no_vpd_size(&self) -> u32 {
        bitint::load_bits(&self.bytes, 56, 1) as u32
    }
    const fn __set_no_vpd_size(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 56, 1, value as u128)
    }
    const fn __get_cdl_supported(&self) -> u32 {
        bitint::load_bits(&self.bytes, 57, 1) as u32
    }
    const fn __set_cdl_supported(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 57, 1, value as u128)
    }
    const fn __get_cdl_enable(&self) -> u32 {
        bitint::load_bits(&self.bytes, 58, 1) as u32
    }
    const fn __set_cdl_enable(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 58, 1, value as u128)
    }
}

impl __slate_bits::__SlateBits787U1 {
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

impl __slate_bits::__SlateBits787U3 {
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
    __slate_bits_0: __slate_bits::__SlateBits658U0,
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

// supports a volatile write cache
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
    __slate_bits_0: __slate_bits::__SlateBits792U0,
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
    __slate_bits_0: __slate_bits::__SlateBits787U0,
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
    __slate_bits_1: __slate_bits::__SlateBits787U1,
    d3hot_delay: u32,
    d3cold_delay: u32,
    l1ss: u16,
    link_state: *mut pcie_link_state,
    __slate_bits_2: __slate_bits::__SlateBits787U2,
    error_state: u32,
    dev: device,
    cfg_size: i32,
    irq: u32,
    resource: [resource; 11],
    driver_exclusive_resource: resource,
    __slate_bits_3: __slate_bits::__SlateBits787U3,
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
    __slate_bits_4: __slate_bits::__SlateBits787U4,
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
    __slate_bits_0: __slate_bits::__SlateBits448U0,
}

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
struct scsi_sense_hdr {
    response_code: u8,
    sense_key: u8,
    asc: u8,
    ascq: u8,
    byte4: u8,
    byte5: u8,
    byte6: u8,
    additional_length: u8,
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

fn blk_mq_rq_from_pdu(pdu: *mut ()) -> *mut request {
    unsafe {
        ((pdu as *const u8)
            .wrapping_offset(-((core::mem::size_of::<request>() as u64) as isize))
            as *mut ()) as *mut request
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct scsi_host_template {
    cmd_size: u32,
    queuecommand: Option<unsafe extern "C" fn(*mut Scsi_Host, *mut scsi_cmnd) -> u32>,
    queue_reserved_command: Option<unsafe extern "C" fn(*mut Scsi_Host, *mut scsi_cmnd) -> u32>,
    commit_rqs: Option<unsafe extern "C" fn(*mut Scsi_Host, u16)>,
    module: *mut module,
    name: *const u8,
    info: Option<unsafe extern "C" fn(*mut Scsi_Host) -> *const u8>,
    ioctl: Option<unsafe extern "C" fn(*mut scsi_device, u32, *mut ()) -> i32>,
    compat_ioctl: Option<unsafe extern "C" fn(*mut scsi_device, u32, *mut ()) -> i32>,
    init_cmd_priv: Option<unsafe extern "C" fn(*mut Scsi_Host, *mut scsi_cmnd) -> i32>,
    exit_cmd_priv: Option<unsafe extern "C" fn(*mut Scsi_Host, *mut scsi_cmnd) -> i32>,
    eh_abort_handler: Option<unsafe extern "C" fn(*mut scsi_cmnd) -> i32>,
    eh_device_reset_handler: Option<unsafe extern "C" fn(*mut scsi_cmnd) -> i32>,
    eh_target_reset_handler: Option<unsafe extern "C" fn(*mut scsi_cmnd) -> i32>,
    eh_bus_reset_handler: Option<unsafe extern "C" fn(*mut scsi_cmnd) -> i32>,
    eh_host_reset_handler: Option<unsafe extern "C" fn(*mut scsi_cmnd) -> i32>,
    sdev_init: Option<unsafe extern "C" fn(*mut scsi_device) -> i32>,
    sdev_configure: Option<unsafe extern "C" fn(*mut scsi_device, *mut queue_limits) -> i32>,
    sdev_destroy: Option<unsafe extern "C" fn(*mut scsi_device)>,
    target_alloc: Option<unsafe extern "C" fn(*mut scsi_target) -> i32>,
    target_destroy: Option<unsafe extern "C" fn(*mut scsi_target)>,
    scan_finished: Option<unsafe extern "C" fn(*mut Scsi_Host, u64) -> i32>,
    scan_start: Option<unsafe extern "C" fn(*mut Scsi_Host)>,
    change_queue_depth: Option<unsafe extern "C" fn(*mut scsi_device, i32) -> i32>,
    map_queues: Option<unsafe extern "C" fn(*mut Scsi_Host)>,
    mq_poll: Option<unsafe extern "C" fn(*mut Scsi_Host, u32) -> i32>,
    dma_need_drain: Option<unsafe extern "C" fn(*mut request) -> bool>,
    bios_param: Option<unsafe extern "C" fn(*mut scsi_device, *mut gendisk, u64, *mut i32) -> i32>,
    unlock_native_capacity: Option<unsafe extern "C" fn(*mut scsi_device)>,
    show_info: Option<unsafe extern "C" fn(*mut seq_file, *mut Scsi_Host) -> i32>,
    write_info: Option<unsafe extern "C" fn(*mut Scsi_Host, *mut u8, i32) -> i32>,
    eh_timed_out: Option<unsafe extern "C" fn(*mut scsi_cmnd) -> u32>,
    eh_should_retry_cmd: Option<unsafe extern "C" fn(*mut scsi_cmnd) -> bool>,
    host_reset: Option<unsafe extern "C" fn(*mut Scsi_Host, i32) -> i32>,
    proc_name: *const u8,
    can_queue: i32,
    nr_reserved_cmds: i32,
    this_id: i32,
    sg_tablesize: u16,
    sg_prot_tablesize: u16,
    max_sectors: u32,
    max_segment_size: u32,
    dma_alignment: u32,
    dma_boundary: u64,
    virt_boundary_mask: u64,
    cmd_per_lun: i16,
    __slate_bits_0: __slate_bits::__SlateBits838U0,
    max_host_blocked: u32,
    shost_groups: *mut *const attribute_group,
    sdev_groups: *mut *const attribute_group,
    vendor_id: u64,
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol___ata_ehi_push_desc: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_ehi_push_desc: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_ehi_clear_desc: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_port_desc: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_port_pbar_desc: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_scsi_cmd_error_handler: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_scsi_port_error_handler: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_port_wait_eh: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_std_sched_eh: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_std_end_eh: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_port_schedule_eh: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_link_abort: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_port_abort: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_port_freeze: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_eh_freeze_port: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_dev_disable: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_get_cmd_name: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {16} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_ata_std_error_handler: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous",
    sym __ata_ehi_push_desc,
    sym ata_ehi_push_desc,
    sym ata_ehi_clear_desc,
    sym ata_port_desc,
    sym ata_port_pbar_desc,
    sym ata_scsi_cmd_error_handler,
    sym ata_scsi_port_error_handler,
    sym ata_port_wait_eh,
    sym ata_std_sched_eh,
    sym ata_std_end_eh,
    sym ata_port_schedule_eh,
    sym ata_link_abort,
    sym ata_port_abort,
    sym ata_port_freeze,
    sym ata_eh_freeze_port,
    sym ata_dev_disable,
    sym ata_get_cmd_name,
    sym ata_std_error_handler,
    options(att_syntax),
);

#[repr(C)]
#[derive(Clone, Copy)]
struct Scsi_Host {
    __devices: list_head,
    __targets: list_head,
    starved_list: list_head,
    default_lock: spinlock,
    host_lock: *mut spinlock,
    scan_mutex: mutex,
    eh_abort_list: list_head,
    eh_cmd_q: list_head,
    ehandler: *mut task_struct,
    eh_action: *mut completion,
    host_wait: wait_queue_head,
    hostt: *const scsi_host_template,
    transportt: *mut scsi_transport_template,
    tagset_refcnt: kref,
    tagset_freed: completion,
    tag_set: blk_mq_tag_set,
    host_blocked: __SlateRecord_types_h_188,
    host_failed: u32,
    host_eh_scheduled: u32,
    host_no: u32,
    eh_deadline: i32,
    last_reset: u64,
    max_channel: u32,
    max_id: u32,
    max_lun: u64,
    unique_id: u32,
    max_cmd_len: u16,
    this_id: i32,
    can_queue: i32,
    nr_reserved_cmds: u32,
    cmd_per_lun: i16,
    sg_tablesize: u16,
    sg_prot_tablesize: u16,
    max_sectors: u32,
    opt_sectors: u32,
    max_segment_size: u32,
    dma_alignment: u32,
    dma_boundary: u64,
    virt_boundary_mask: u64,
    nr_hw_queues: u32,
    nr_maps: u32,
    async_scan: bool,
    eh_noresume: bool,
    __slate_bits_0: __slate_bits::__SlateBits835U0,
    work_q: *mut workqueue_struct,
    tmf_work_q: *mut workqueue_struct,
    max_host_blocked: u32,
    prot_capabilities: u32,
    prot_guard_type: u8,
    base: u64,
    io_port: u64,
    n_io_port: u8,
    dma_channel: u8,
    irq: u32,
    shost_state: u32,
    shost_gendev: device,
    shost_dev: device,
    pseudo_sdev: *mut scsi_device,
    shost_data: *mut (),
    dma_dev: *mut device,
    eh_work: work_struct,
    rpm_autosuspend_delay: i32,
    hostdata: [u64; 0],
}

fn scsi_get_host_state(shost: *mut Scsi_Host) -> u32 {
    let mut __v0: u32;
    disable_context_analysis!();
    let mut __v1: u32;
    if !(__native_word__10!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_592() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*shost).shost_state) as *const u32,
        )
    };
    __v0 = __v1;
    __v0
}

fn scsi_host_in_recovery(shost: *mut Scsi_Host) -> i32 {
    let state: u32 = scsi_get_host_state(shost);
    (state == SHOST_RECOVERY || state == SHOST_CANCEL_RECOVERY
        || state == SHOST_DEL_RECOVERY
        || (unsafe { (*shost).__slate_bits_0.__get_tmf_in_progress() as i32 }) != 0)
        as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct scsi_vpd {
    rcu: callback_head,
    len: i32,
    data: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct scsi_device {
    host: *mut Scsi_Host,
    request_queue: *mut request_queue,
    siblings: list_head,
    same_target_siblings: list_head,
    budget_map: sbitmap,
    device_blocked: __SlateRecord_types_h_188,
    restarts: __SlateRecord_types_h_188,
    list_lock: spinlock,
    starved_entry: list_head,
    queue_depth: u16,
    max_queue_depth: u16,
    last_queue_full_depth: u16,
    last_queue_full_count: u16,
    last_queue_full_time: u64,
    queue_ramp_up_period: u64,
    last_queue_ramp_up: u64,
    id: u32,
    channel: u32,
    lun: u64,
    manufacturer: u32,
    sector_size: u32,
    hostdata: *mut (),
    r#type: u8,
    scsi_level: u8,
    inq_periph_qual: u8,
    inquiry_mutex: mutex,
    inquiry_len: u8,
    inquiry: *mut u8,
    vendor: [u8; 9],
    model: [u8; 17],
    rev: [u8; 5],
    vpd_pg0: *mut scsi_vpd,
    vpd_pg83: *mut scsi_vpd,
    vpd_pg80: *mut scsi_vpd,
    vpd_pg89: *mut scsi_vpd,
    vpd_pgb0: *mut scsi_vpd,
    vpd_pgb1: *mut scsi_vpd,
    vpd_pgb2: *mut scsi_vpd,
    vpd_pgb7: *mut scsi_vpd,
    sdev_target: *mut scsi_target,
    sdev_bflags: u64,
    eh_timeout: u32,
    __slate_bits_0: __slate_bits::__SlateBits833U0,
    queue_stopped: u32,
    offline_already: bool,
    ua_new_media_ctr: __SlateRecord_types_h_188,
    ua_por_ctr: __SlateRecord_types_h_188,
    disk_events_disable_depth: __SlateRecord_types_h_188,
    supported_events: [u64; 1],
    pending_events: [u64; 1],
    event_list: list_head,
    event_work: work_struct,
    max_device_blocked: u32,
    iorequest_cnt: __SlateRecord_types_h_188,
    iodone_cnt: __SlateRecord_types_h_188,
    ioerr_cnt: __SlateRecord_types_h_188,
    iotmo_cnt: __SlateRecord_types_h_188,
    sdev_gendev: device,
    sdev_dev: device,
    requeue_work: work_struct,
    handler: *mut scsi_device_handler,
    handler_data: *mut (),
    dma_drain_len: u64,
    dma_drain_buf: *mut (),
    sg_timeout: u32,
    sg_reserved_size: u32,
    bsg_dev: *mut bsg_device,
    access_state: u8,
    state_mutex: mutex,
    sdev_state: u32,
    quiesced_by: *mut task_struct,
    sdev_data: [u64; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct scsi_target {
    starget_sdev_user: *mut scsi_device,
    siblings: list_head,
    devices: list_head,
    dev: device,
    reap_ref: kref,
    channel: u32,
    id: u32,
    __slate_bits_0: __slate_bits::__SlateBits834U0,
    target_busy: __SlateRecord_types_h_188,
    target_blocked: __SlateRecord_types_h_188,
    can_queue: u32,
    max_target_blocked: u32,
    scsi_level: u8,
    state: u32,
    hostdata: *mut (),
    starget_data: [u64; 0],
}

fn scsi_target(sdev: &scsi_device) -> *mut scsi_target {
    to_scsi_target!((*sdev).sdev_gendev.parent)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct scsi_data_buffer {
    table: sg_table,
    length: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct scsi_cmnd {
    device: *mut scsi_device,
    eh_entry: list_head,
    abort_work: delayed_work,
    rcu: callback_head,
    eh_eflags: i32,
    budget_token: i32,
    jiffies_at_alloc: u64,
    retries: i32,
    allowed: i32,
    prot_op: u8,
    prot_type: u8,
    prot_flags: u8,
    submitter: u8,
    cmd_len: u16,
    sc_data_direction: u32,
    cmnd: [u8; 32],
    sdb: scsi_data_buffer,
    prot_sdb: *mut scsi_data_buffer,
    underflow: u32,
    transfersize: u32,
    resid_len: u32,
    sense_len: u32,
    sense_buffer: *mut u8,
    flags: i32,
    state: u64,
    extra_len: u32,
    host_scribble: *mut u8,
    result: i32,
}

fn scsi_cmd_to_rq(scmd: *mut scsi_cmnd) -> *mut request {
    blk_mq_rq_from_pdu(scmd as *mut ())
}

fn set_status_byte(cmd: *mut scsi_cmnd, status: u8) {
    unsafe {
        (*cmd).result = (((*cmd).result as u32) & 0xffffff00 | (status as u32)) as i32;
    }
}

fn set_host_byte(cmd: *mut scsi_cmnd, status: u8) {
    unsafe {
        (*cmd).result = (((*cmd).result as u32) & 0xff00ffff
            | (((status as i32) << 16i32) as u32)) as i32;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_bmdma_prd {
    addr: u32,
    flags_len: u32,
}

fn ata_id_has_hipm(id: *const u16) -> bool {
    let val: u16 = unsafe { *id.wrapping_offset(ATA_ID_SATA_CAPABILITY as isize) };
    if (val as i32) == 0 || (val as i32) == 0xffff {
        return false;
    }
    (val as i32) & 1i32 << 9i32 != 0
}

fn ata_id_has_sense_reporting(id: *const u16) -> bool {
    if (unsafe { *id.wrapping_offset(ATA_ID_CFS_ENABLE_2 as isize) as u64 })
        & BIT!(15i32) == 0 {
        return false;
    }
    if (unsafe { *id.wrapping_offset(ATA_ID_COMMAND_SET_3 as isize) as u64 })
        & (BIT!(15i32) | BIT!(14i32)) != BIT!(14i32) {
        return false;
    }
    (unsafe { *id.wrapping_offset(ATA_ID_COMMAND_SET_3 as isize) as u64 }) & BIT!(6i32)
        != 0
}

fn ata_id_sense_reporting_enabled(id: *const u16) -> bool {
    if !ata_id_has_sense_reporting(id) {
        return false;
    }
    // ata_id_has_sense_reporting() == true, word 86 must have bit 15 set
    if (unsafe { *id.wrapping_offset(ATA_ID_COMMAND_SET_4 as isize) as u64 })
        & (BIT!(15i32) | BIT!(14i32)) != BIT!(14i32) {
        return false;
    }
    (unsafe { *id.wrapping_offset(ATA_ID_COMMAND_SET_4 as isize) as u64 }) & BIT!(6i32)
        != 0
}

// Fixed by ACPI spec
#[repr(C)]
#[derive(Clone, Copy)]
union acpi_object {
    r#type: u32,
    integer: __SlateRecord_actypes_h_910,
    string: __SlateRecord_actypes_h_915,
    buffer: __SlateRecord_actypes_h_921,
    package: __SlateRecord_actypes_h_927,
    reference: __SlateRecord_actypes_h_933,
    processor: __SlateRecord_actypes_h_939,
    power_resource: __SlateRecord_actypes_h_946,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_msf0 {
    minute: u8,
    second: u8,
    frame: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union cdrom_addr {
    msf: cdrom_msf0,
    lba: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_multisession {
    addr: cdrom_addr,
    xa_flag: u8,
    addr_format: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_mcn {
    medium_catalog_number: [u8; 14],
}

// seconds per minute
// frames per second
// MSF numbering offset of first frame
#[repr(C)]
#[derive(Clone, Copy)]
struct packet_command {
    cmd: [u8; 12],
    buffer: *mut u8,
    buflen: u32,
    stat: i32,
    sshdr: *mut scsi_sense_hdr,
    data_direction: u8,
    quiet: i32,
    timeout: i32,
    reserved: [*mut (); 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_device_info {
    ops: *const cdrom_device_ops,
    list: list_head,
    disk: *mut gendisk,
    handle: *mut (),
    mask: i32,
    speed: i32,
    capacity: i32,
    __slate_bits_0: __slate_bits::__SlateBits768U0,
    vfs_events: u32,
    ioctl_events: u32,
    use_count: i32,
    name: [u8; 20],
    __slate_bits_1: __slate_bits::__SlateBits768U1,
    cdda_method: i32,
    last_sense: u8,
    media_written: u8,
    mmc3_profile: u16,
    mrw_mode_page: i32,
    opened_for_data: bool,
    last_media_change_ms: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_device_ops {
    open: Option<unsafe extern "C" fn(*mut cdrom_device_info, i32) -> i32>,
    release: Option<unsafe extern "C" fn(*mut cdrom_device_info)>,
    drive_status: Option<unsafe extern "C" fn(*mut cdrom_device_info, i32) -> i32>,
    check_events: Option<unsafe extern "C" fn(*mut cdrom_device_info, u32, i32) -> u32>,
    tray_move: Option<unsafe extern "C" fn(*mut cdrom_device_info, i32) -> i32>,
    lock_door: Option<unsafe extern "C" fn(*mut cdrom_device_info, i32) -> i32>,
    select_speed: Option<unsafe extern "C" fn(*mut cdrom_device_info, u64) -> i32>,
    get_last_session: Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut cdrom_multisession) -> i32>,
    get_mcn: Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut cdrom_mcn) -> i32>,
    reset: Option<unsafe extern "C" fn(*mut cdrom_device_info) -> i32>,
    audio_ioctl: Option<unsafe extern "C" fn(*mut cdrom_device_info, u32, *mut ()) -> i32>,
    generic_packet: Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut packet_command) -> i32>,
    read_cdda_bpc: Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut (), u32, u32, *mut u8) -> i32>,
    capability: i32,
}

// The SCSI spec says there could be 256 slots.
#[repr(C)]
#[derive(Clone, Copy)]
struct ata_taskfile {
    flags: u64,
    protocol: u8,
    ctl: u8,
    hob_feature: u8,
    hob_nsect: u8,
    hob_lbal: u8,
    hob_lbam: u8,
    hob_lbah: u8,
    __slate_anon_8: __SlateRecord_libata_h_586,
    nsect: u8,
    lbal: u8,
    lbam: u8,
    lbah: u8,
    device: u8,
    __slate_anon_14: __SlateRecord_libata_h_597,
    auxiliary: u32,
}

impl ata_taskfile {
    const ZERO: Self = Self {
        flags: 0u64,
        protocol: 0u8,
        ctl: 0u8,
        hob_feature: 0u8,
        hob_nsect: 0u8,
        hob_lbal: 0u8,
        hob_lbam: 0u8,
        hob_lbah: 0u8,
        __slate_anon_8: __SlateRecord_libata_h_586::ZERO,
        nsect: 0u8,
        lbal: 0u8,
        lbam: 0u8,
        lbah: 0u8,
        device: 0u8,
        __slate_anon_14: __SlateRecord_libata_h_597::ZERO,
        auxiliary: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_ioports {
    cmd_addr: *mut (),
    data_addr: *mut (),
    error_addr: *mut (),
    feature_addr: *mut (),
    nsect_addr: *mut (),
    lbal_addr: *mut (),
    lbam_addr: *mut (),
    lbah_addr: *mut (),
    device_addr: *mut (),
    status_addr: *mut (),
    command_addr: *mut (),
    altstatus_addr: *mut (),
    ctl_addr: *mut (),
    bmdma_addr: *mut (),
    scr_addr: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_host {
    lock: spinlock,
    dev: *mut device,
    iomap: *const *mut (),
    n_ports: u32,
    n_tags: u32,
    private_data: *mut (),
    ops: *mut ata_port_operations,
    flags: u64,
    kref: kref,
    eh_mutex: mutex,
    eh_owner: *mut task_struct,
    simplex_claimed: *mut ata_port,
    ports: [*mut ata_port; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_queued_cmd {
    ap: *mut ata_port,
    dev: *mut ata_device,
    scsicmd: *mut scsi_cmnd,
    scsidone: Option<unsafe extern "C" fn(*mut scsi_cmnd)>,
    tf: ata_taskfile,
    cdb: [u8; 16],
    flags: u64,
    tag: u32,
    hw_tag: u32,
    n_elem: u32,
    orig_n_elem: u32,
    dma_dir: i32,
    sect_size: u32,
    nbytes: u32,
    extrabytes: u32,
    curbytes: u32,
    sgent: scatterlist,
    sg: *mut scatterlist,
    cursg: *mut scatterlist,
    cursg_ofs: u32,
    err_mask: u32,
    result_tf: ata_taskfile,
    complete_fn: Option<unsafe extern "C" fn(*mut ata_queued_cmd)>,
    private_data: *mut (),
    lldd_task: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_port_stats {
    unhandled_irq: u64,
    idle_irq: u64,
    rw_reqbuf: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_ering_entry {
    eflags: u32,
    err_mask: u32,
    timestamp: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_ering {
    cursor: i32,
    ring: [ata_ering_entry; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_cpr {
    num: u8,
    num_storage_elements: u8,
    start_lba: u64,
    num_lbas: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_cpr_log {
    nr_cpr: u8,
    cpr: [ata_cpr; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_cdl {
    desc_log_buf: [u8; 512],
    ncq_sense_log_buf: [u8; 1024],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_device {
    link: *mut ata_link,
    devno: u32,
    quirks: u64,
    flags: u64,
    sdev: *mut scsi_device,
    private_data: *mut (),
    gtf_cache: *mut acpi_object,
    gtf_filter: u32,
    tdev: device,
    n_sectors: u64,
    n_native_sectors: u64,
    class: u32,
    unpark_deadline: u64,
    pio_mode: u8,
    dma_mode: u8,
    xfer_mode: u8,
    xfer_shift: u32,
    multi_count: u32,
    max_sectors: u32,
    cdb_len: u32,
    pio_mask: u32,
    mwdma_mask: u32,
    udma_mask: u32,
    cylinders: u16,
    heads: u16,
    sectors: u16,
    __slate_anon_26: __SlateRecord_libata_h_771,
    gp_log_dir: [u8; 512],
    devslp_timing: [u8; 8],
    ncq_send_recv_cmds: [u8; 20],
    ncq_non_data_cmds: [u8; 64],
    zac_zoned_cap: u32,
    zac_zones_optimal_open: u32,
    zac_zones_optimal_nonseq: u32,
    zac_zones_max_open: u32,
    cpr_log: *mut ata_cpr_log,
    cdl: *mut ata_cdl,
    spdn_cnt: i32,
    ering: ata_ering,
    __slate_pad_39: [u8; 48],
    sector_buf: [u8; 512],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_eh_info {
    dev: *mut ata_device,
    serror: u32,
    err_mask: u32,
    action: u32,
    dev_action: [u32; 2],
    flags: u32,
    probe_mask: u32,
    desc: [u8; 80],
    desc_len: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_eh_context {
    i: ata_eh_info,
    tries: [i32; 2],
    cmd_timeout_idx: [[i32; 9]; 2],
    classes: [u32; 2],
    did_probe_mask: u32,
    unloaded_mask: u32,
    saved_ncq_enabled: u32,
    saved_xfer_mode: [u8; 2],
    last_reset: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct ata_acpi_drive {
    pio: u32,
    dma: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct ata_acpi_gtm {
    drive: [ata_acpi_drive; 2],
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_link {
    ap: *mut ata_port,
    pmp: i32,
    tdev: device,
    active_tag: u32,
    sactive: u32,
    flags: u32,
    saved_scontrol: u32,
    hw_sata_spd_limit: u32,
    sata_spd_limit: u32,
    sata_spd: u32,
    lpm_policy: u32,
    deferred_qc_work: work_struct,
    deferred_qc: *mut ata_queued_cmd,
    eh_info: ata_eh_info,
    eh_context: ata_eh_context,
    device: [ata_device; 2],
    last_lpm_change: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_port {
    scsi_host: *mut Scsi_Host,
    ops: *mut ata_port_operations,
    lock: *mut spinlock,
    flags: u64,
    pflags: u32,
    print_id: u32,
    port_no: u32,
    ioaddr: ata_ioports,
    ctl: u8,
    last_ctl: u8,
    sff_pio_task_link: *mut ata_link,
    sff_pio_task: delayed_work,
    bmdma_prd: *mut ata_bmdma_prd,
    bmdma_prd_dma: u64,
    pio_mask: u32,
    mwdma_mask: u32,
    udma_mask: u32,
    cbl: u32,
    qcmd: [ata_queued_cmd; 33],
    qc_active: u64,
    nr_active_links: i32,
    link: ata_link,
    slave_link: *mut ata_link,
    nr_pmp_links: i32,
    pmp_link: *mut ata_link,
    excl_link: *mut ata_link,
    stats: ata_port_stats,
    host: *mut ata_host,
    dev: *mut device,
    tdev: device,
    scsi_scan_mutex: mutex,
    hotplug_task: delayed_work,
    scsi_rescan_task: delayed_work,
    hsm_task_state: u32,
    eh_done_q: list_head,
    eh_wait_q: wait_queue_head,
    eh_tries: i32,
    park_req_pending: completion,
    pm_mesg: pm_message,
    target_lpm_policy: u32,
    fastdrain_timer: timer_list,
    fastdrain_cnt: u32,
    cookie: u64,
    em_message_type: i32,
    private_data: *mut (),
    __acpi_init_gtm: ata_acpi_gtm,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_reset_operations {
    prereset: Option<unsafe extern "C" fn(*mut ata_link, u64) -> i32>,
    softreset: Option<unsafe extern "C" fn(*mut ata_link, *mut u32, u64) -> i32>,
    hardreset: Option<unsafe extern "C" fn(*mut ata_link, *mut u32, u64) -> i32>,
    postreset: Option<unsafe extern "C" fn(*mut ata_link, *mut u32)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_port_operations {
    qc_defer: Option<unsafe extern "C" fn(*mut ata_queued_cmd) -> i32>,
    check_atapi_dma: Option<unsafe extern "C" fn(*mut ata_queued_cmd) -> i32>,
    qc_prep: Option<unsafe extern "C" fn(*mut ata_queued_cmd) -> u32>,
    qc_issue: Option<unsafe extern "C" fn(*mut ata_queued_cmd) -> u32>,
    qc_fill_rtf: Option<unsafe extern "C" fn(*mut ata_queued_cmd)>,
    qc_ncq_fill_rtf: Option<unsafe extern "C" fn(*mut ata_port, u64)>,
    cable_detect: Option<unsafe extern "C" fn(*mut ata_port) -> i32>,
    mode_filter: Option<unsafe extern "C" fn(*mut ata_device, u32) -> u32>,
    set_piomode: Option<unsafe extern "C" fn(*mut ata_port, *mut ata_device)>,
    set_dmamode: Option<unsafe extern "C" fn(*mut ata_port, *mut ata_device)>,
    set_mode: Option<unsafe extern "C" fn(*mut ata_link, *mut *mut ata_device) -> i32>,
    read_id: Option<unsafe extern "C" fn(*mut ata_device, *mut ata_taskfile, *mut u16) -> u32>,
    dev_config: Option<unsafe extern "C" fn(*mut ata_device)>,
    freeze: Option<unsafe extern "C" fn(*mut ata_port)>,
    thaw: Option<unsafe extern "C" fn(*mut ata_port)>,
    reset: ata_reset_operations,
    pmp_reset: ata_reset_operations,
    error_handler: Option<unsafe extern "C" fn(*mut ata_port)>,
    lost_interrupt: Option<unsafe extern "C" fn(*mut ata_port)>,
    post_internal_cmd: Option<unsafe extern "C" fn(*mut ata_queued_cmd)>,
    sched_eh: Option<unsafe extern "C" fn(*mut ata_port)>,
    end_eh: Option<unsafe extern "C" fn(*mut ata_port)>,
    scr_read: Option<unsafe extern "C" fn(*mut ata_link, u32, *mut u32) -> i32>,
    scr_write: Option<unsafe extern "C" fn(*mut ata_link, u32, u32) -> i32>,
    pmp_attach: Option<unsafe extern "C" fn(*mut ata_port)>,
    pmp_detach: Option<unsafe extern "C" fn(*mut ata_port)>,
    set_lpm: Option<unsafe extern "C" fn(*mut ata_link, u32, u32) -> i32>,
    port_suspend: Option<unsafe extern "C" fn(*mut ata_port, pm_message) -> i32>,
    port_resume: Option<unsafe extern "C" fn(*mut ata_port) -> i32>,
    port_start: Option<unsafe extern "C" fn(*mut ata_port) -> i32>,
    port_stop: Option<unsafe extern "C" fn(*mut ata_port)>,
    host_stop: Option<unsafe extern "C" fn(*mut ata_host)>,
    sff_dev_select: Option<unsafe extern "C" fn(*mut ata_port, u32)>,
    sff_set_devctl: Option<unsafe extern "C" fn(*mut ata_port, u8)>,
    sff_check_status: Option<unsafe extern "C" fn(*mut ata_port) -> u8>,
    sff_check_altstatus: Option<unsafe extern "C" fn(*mut ata_port) -> u8>,
    sff_tf_load: Option<unsafe extern "C" fn(*mut ata_port, *const ata_taskfile)>,
    sff_tf_read: Option<unsafe extern "C" fn(*mut ata_port, *mut ata_taskfile)>,
    sff_exec_command: Option<unsafe extern "C" fn(*mut ata_port, *const ata_taskfile)>,
    sff_data_xfer: Option<unsafe extern "C" fn(*mut ata_queued_cmd, *mut u8, u32, i32) -> u32>,
    sff_irq_on: Option<unsafe extern "C" fn(*mut ata_port)>,
    sff_irq_check: Option<unsafe extern "C" fn(*mut ata_port) -> bool>,
    sff_irq_clear: Option<unsafe extern "C" fn(*mut ata_port)>,
    sff_drain_fifo: Option<unsafe extern "C" fn(*mut ata_queued_cmd)>,
    bmdma_setup: Option<unsafe extern "C" fn(*mut ata_queued_cmd)>,
    bmdma_start: Option<unsafe extern "C" fn(*mut ata_queued_cmd)>,
    bmdma_stop: Option<unsafe extern "C" fn(*mut ata_queued_cmd)>,
    bmdma_status: Option<unsafe extern "C" fn(*mut ata_port) -> u8>,
    em_show: Option<unsafe extern "C" fn(*mut ata_port, *mut u8) -> i64>,
    em_store: Option<unsafe extern "C" fn(*mut ata_port, *const u8, u64) -> i64>,
    sw_activity_show: Option<unsafe extern "C" fn(*mut ata_device, *mut u8) -> i64>,
    sw_activity_store: Option<unsafe extern "C" fn(*mut ata_device, u32) -> i64>,
    transmit_led_message: Option<unsafe extern "C" fn(*mut ata_port, u32, i64) -> i64>,
    inherits: *const ata_port_operations,
}

fn ata_is_atapi(prot: u8) -> bool {
    (prot as i32) & (ATA_PROT_FLAG_ATAPI as i32) != 0
}

fn ata_port_is_frozen(ap: *const ata_port) -> bool {
    (unsafe { (*ap).pflags }) & (ATA_PFLAG_FROZEN as u32) != 0
}

fn sata_pmp_supported(ap: *mut ata_port) -> bool {
    (unsafe { (*ap).flags }) & (ATA_FLAG_PMP as u64) != 0
}

fn sata_pmp_attached(ap: *mut ata_port) -> bool {
    (unsafe { (*ap).nr_pmp_links }) != 0
}

fn ata_is_host_link(link: *const ata_link) -> bool {
    link == unsafe { core::ptr::addr_of_mut!((*(*link).ap).link) as *const ata_link }
        || link == unsafe { (*(*link).ap).slave_link as *const ata_link }
}

fn ata_ehi_hotplugged(ehi: *mut ata_eh_info) {
    unsafe {
        (*ehi).probe_mask |= (1i32 << ATA_MAX_DEVICES).wrapping_sub(1) as u32;
        (*ehi).flags |= ATA_EHI_HOTPLUGGED as u32;
        (*ehi).action |= (ATA_EH_RESET | ATA_EH_ENABLE_LINK) as u32;
        (*ehi).err_mask |= AC_ERR_ATA_BUS;
    }
}

fn ata_tag_internal(tag: u32) -> bool {
    tag == (ATA_TAG_INTERNAL as u32)
}

fn ata_tag_valid(tag: u32) -> bool {
    tag < (ATA_MAX_QUEUE as u32) || ata_tag_internal(tag)
}

// Internal use only, iterate commands ignoring error handling and
// status of 'qc'.
// Iterate all potential commands that can be queued
// Like ata_qc_for_each, but with the internal tag included
fn ata_class_enabled(class: u32) -> u32 {
    (class == (ATA_DEV_ATA as u32) || class == (ATA_DEV_ATAPI as u32)
        || class == (ATA_DEV_PMP as u32) || class == (ATA_DEV_SEMB as u32)
        || class == (ATA_DEV_ZAC as u32)) as u32
}

fn ata_dev_enabled(dev: *const ata_device) -> u32 {
    ata_class_enabled(unsafe { (*dev).class })
}

fn ata_link_max_devices(link: *const ata_link) -> i32 {
    if ata_is_host_link(link)
        && (unsafe { (*(*link).ap).flags }) & (ATA_FLAG_SLAVE_POSS as u64) != 0 {
        return 2;
    }
    1
}

// Shortcut notation for iterations
//
// ata_for_each_link() iterates over each link of @ap according to
// @mode.  @link points to the current link in the loop.  @link is
// NULL after loop termination.  ata_for_each_dev() works the same way
// except that it iterates over each device of @link.
//
// Note that the mode prefixes ATA_{L|D}ITER_ shouldn't need to be
// specified when using the following shorthand notations.  Only the
// mode itself (EDGE, HOST_FIRST, ENABLED, etc...) should be
// specified.  This not only increases brevity but also makes it
// impossible to use ATA_LITER_* for device iteration or vice-versa.
fn ata_ncq_supported(dev: *mut ata_device) -> bool {
    if IS_ENABLED__2!() == 0 {
        return false;
    }
    (unsafe { (*dev).flags }) & ((ATA_DFLAG_PIO | ATA_DFLAG_NCQ) as u64)
        == (ATA_DFLAG_NCQ as u64)
}

fn ata_ncq_enabled(dev: *mut ata_device) -> bool {
    ata_ncq_supported(dev) && (unsafe { (*dev).flags }) & (ATA_DFLAG_NCQ_OFF as u64) == 0
}

fn __ata_qc_from_tag(ap: *mut ata_port, tag: u32) -> *mut ata_queued_cmd {
    if ata_tag_valid(tag) {
        return unsafe { (*ap).qcmd.as_mut_ptr().wrapping_offset(tag as isize) };
    }
    core::ptr::null_mut::<ata_queued_cmd>()
}

fn ata_qc_from_tag(ap: *mut ata_port, tag: u32) -> *mut ata_queued_cmd {
    let qc: *mut ata_queued_cmd = __ata_qc_from_tag(ap, tag);
    if unlikely!(qc.is_null()) != 0 {
        return qc;
    }
    if (unsafe { (*qc).flags }) & ((ATA_QCFLAG_ACTIVE | ATA_QCFLAG_EH) as u64)
        == (ATA_QCFLAG_ACTIVE as u64) {
        return qc;
    }
    core::ptr::null_mut::<ata_queued_cmd>()
}

fn ata_tf_init(dev: *mut ata_device, tf: *mut ata_taskfile) {
    unsafe { memset(tf as *mut (), 0i32, core::mem::size_of::<ata_taskfile>() as u64) };
    unsafe {
        (*tf).ctl = (*(*(*dev).link).ap).ctl;
    }
    if (unsafe { (*dev).devno }) == 0 {
        unsafe {
            (*tf).device = ATA_DEVICE_OBS as u8;
        }
    } else {
        unsafe {
            (*tf).device = (ATA_DEVICE_OBS | ATA_DEV1) as u8;
        }
    }
}

fn ata_shost_to_port(host: *mut Scsi_Host) -> *mut ata_port {
    unsafe {
        *((core::ptr::addr_of_mut!((*host).hostdata) as *mut u64)
            .wrapping_offset(0 as isize) as *mut *mut ata_port)
    }
}

fn ata_deadline(from_jiffies: u64, timeout_msecs: u32) -> u64 {
    from_jiffies.wrapping_add(msecs_to_jiffies(timeout_msecs))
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
fn __do_trace_ata_eh_link_autopsy(
    dev: *mut ata_device,
    eh_action: u32,
    eh_err_mask: u32,
) {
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
        let mut __UNIQUE_ID_guard_693: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_693)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_694: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_694)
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
            unsafe { __compiletime_assert_696() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_eh_link_autopsy)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_695: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_695;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_device, u32, u32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_device, u32, u32) -> i32>>(
                    __SCT__tp_func_ata_eh_link_autopsy as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, dev, eh_action, eh_err_mask) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_eh_link_autopsy: __SlateAlign16<[u8; 20]> = __SlateAlign16(
    *b"ata_eh_link_autopsy\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_eh_link_autopsy_697: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_eh_link_autopsy)
    as *mut ();

fn trace_ata_eh_link_autopsy(dev: *mut ata_device, eh_action: u32, eh_err_mask: u32) {
    if (unsafe {
        static_branch_unlikely!(
            core::ptr::addr_of_mut!(__tracepoint_ata_eh_link_autopsy.key)
        )
    }) != 0 {
        __do_trace_ata_eh_link_autopsy(dev, eh_action, eh_err_mask);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_698: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_eh_link_autopsy_qc(mut qc: *mut ata_queued_cmd) {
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
        let mut __UNIQUE_ID_guard_700: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_700)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_701: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_701)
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
            unsafe { __compiletime_assert_703() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_eh_link_autopsy_qc)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_702: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_702;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_queued_cmd) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_queued_cmd) -> i32>>(
                    __SCT__tp_func_ata_eh_link_autopsy_qc as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, TP_ARGS__4!(qc)) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_eh_link_autopsy_qc: __SlateAlign16<[u8; 23]> = __SlateAlign16(
    *b"ata_eh_link_autopsy_qc\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_eh_link_autopsy_qc_704: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_eh_link_autopsy_qc)
    as *mut ();

fn trace_ata_eh_link_autopsy_qc(qc: *mut ata_queued_cmd) {
    if (unsafe {
        static_branch_unlikely__2!(
            core::ptr::addr_of_mut!(__tracepoint_ata_eh_link_autopsy_qc.key)
        )
    }) != 0 {
        __do_trace_ata_eh_link_autopsy_qc(qc);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_705: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_eh_about_to_do(link: *mut ata_link, devno: u32, eh_action: u32) {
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
        let mut __UNIQUE_ID_guard_707: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_707)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_708: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_708)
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
            unsafe { __compiletime_assert_710() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_eh_about_to_do)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_709: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_709;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_link, u32, u32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_link, u32, u32) -> i32>>(
                    __SCT__tp_func_ata_eh_about_to_do as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, link, devno, eh_action) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_eh_about_to_do: __SlateAlign16<[u8; 19]> = __SlateAlign16(
    *b"ata_eh_about_to_do\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_eh_about_to_do_711: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_eh_about_to_do)
    as *mut ();

fn trace_ata_eh_about_to_do(link: *mut ata_link, devno: u32, eh_action: u32) {
    if (unsafe {
        static_branch_unlikely__3!(
            core::ptr::addr_of_mut!(__tracepoint_ata_eh_about_to_do.key)
        )
    }) != 0 {
        __do_trace_ata_eh_about_to_do(link, devno, eh_action);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_712: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_eh_done(link: *mut ata_link, devno: u32, eh_action: u32) {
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
        let mut __UNIQUE_ID_guard_714: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_714)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_715: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_715)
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
            unsafe { __compiletime_assert_717() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_eh_done)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_716: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_716;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_link, u32, u32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_link, u32, u32) -> i32>>(
                    __SCT__tp_func_ata_eh_done as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, link, devno, eh_action) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_eh_done: [u8; 12] = *b"ata_eh_done\0";

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_eh_done_718: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_eh_done)
    as *mut ();

fn trace_ata_eh_done(link: *mut ata_link, devno: u32, eh_action: u32) {
    if (unsafe {
        static_branch_unlikely__4!(core::ptr::addr_of_mut!(__tracepoint_ata_eh_done.key))
    }) != 0 {
        __do_trace_ata_eh_done(link, devno, eh_action);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_719: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_link_hardreset_begin(
    link: *mut ata_link,
    class: *mut u32,
    deadline: u64,
) {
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
        let mut __UNIQUE_ID_guard_721: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_721)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_722: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_722)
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
            unsafe { __compiletime_assert_724() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_link_hardreset_begin)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_723: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_723;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, u64) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, u64) -> i32>>(
                    __SCT__tp_func_ata_link_hardreset_begin as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, link, class, deadline) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_link_hardreset_begin: __SlateAlign16<[u8; 25]> = __SlateAlign16(
    *b"ata_link_hardreset_begin\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_link_hardreset_begin_725: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_link_hardreset_begin)
    as *mut ();

fn trace_ata_link_hardreset_begin(link: *mut ata_link, class: *mut u32, deadline: u64) {
    if (unsafe {
        static_branch_unlikely__5!(
            core::ptr::addr_of_mut!(__tracepoint_ata_link_hardreset_begin.key)
        )
    }) != 0 {
        __do_trace_ata_link_hardreset_begin(link, class, deadline);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_726: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_slave_hardreset_begin(
    link: *mut ata_link,
    class: *mut u32,
    deadline: u64,
) {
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
        let mut __UNIQUE_ID_guard_728: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_728)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_729: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_729)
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
            unsafe { __compiletime_assert_731() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_slave_hardreset_begin)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_730: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_730;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, u64) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, u64) -> i32>>(
                    __SCT__tp_func_ata_slave_hardreset_begin as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, link, class, deadline) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_slave_hardreset_begin: __SlateAlign16<[u8; 26]> = __SlateAlign16(
    *b"ata_slave_hardreset_begin\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_slave_hardreset_begin_732: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_slave_hardreset_begin)
    as *mut ();

fn trace_ata_slave_hardreset_begin(link: *mut ata_link, class: *mut u32, deadline: u64) {
    if (unsafe {
        static_branch_unlikely__7!(
            core::ptr::addr_of_mut!(__tracepoint_ata_slave_hardreset_begin.key)
        )
    }) != 0 {
        __do_trace_ata_slave_hardreset_begin(link, class, deadline);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_733: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_link_softreset_begin(
    link: *mut ata_link,
    class: *mut u32,
    deadline: u64,
) {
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
        let mut __UNIQUE_ID_guard_735: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_735)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_736: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_736)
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
            unsafe { __compiletime_assert_738() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_link_softreset_begin)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_737: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_737;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, u64) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, u64) -> i32>>(
                    __SCT__tp_func_ata_link_softreset_begin as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, link, class, deadline) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_link_softreset_begin: __SlateAlign16<[u8; 25]> = __SlateAlign16(
    *b"ata_link_softreset_begin\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_link_softreset_begin_739: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_link_softreset_begin)
    as *mut ();

fn trace_ata_link_softreset_begin(link: *mut ata_link, class: *mut u32, deadline: u64) {
    if (unsafe {
        static_branch_unlikely__6!(
            core::ptr::addr_of_mut!(__tracepoint_ata_link_softreset_begin.key)
        )
    }) != 0 {
        __do_trace_ata_link_softreset_begin(link, class, deadline);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_740: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_link_hardreset_end(link: *mut ata_link, class: *mut u32, rc: i32) {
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
        let mut __UNIQUE_ID_guard_742: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_742)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_743: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_743)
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
            unsafe { __compiletime_assert_745() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_link_hardreset_end)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_744: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_744;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, i32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, i32) -> i32>>(
                    __SCT__tp_func_ata_link_hardreset_end as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, link, class, rc) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_link_hardreset_end: __SlateAlign16<[u8; 23]> = __SlateAlign16(
    *b"ata_link_hardreset_end\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_link_hardreset_end_746: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_link_hardreset_end)
    as *mut ();

fn trace_ata_link_hardreset_end(link: *mut ata_link, class: *mut u32, rc: i32) {
    if (unsafe {
        static_branch_unlikely__8!(
            core::ptr::addr_of_mut!(__tracepoint_ata_link_hardreset_end.key)
        )
    }) != 0 {
        __do_trace_ata_link_hardreset_end(link, class, rc);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_747: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_slave_hardreset_end(link: *mut ata_link, class: *mut u32, rc: i32) {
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
        let mut __UNIQUE_ID_guard_749: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_749)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_750: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_750)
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
            unsafe { __compiletime_assert_752() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_slave_hardreset_end)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_751: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_751;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, i32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, i32) -> i32>>(
                    __SCT__tp_func_ata_slave_hardreset_end as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, link, class, rc) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_slave_hardreset_end: __SlateAlign16<[u8; 24]> = __SlateAlign16(
    *b"ata_slave_hardreset_end\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_slave_hardreset_end_753: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_slave_hardreset_end)
    as *mut ();

fn trace_ata_slave_hardreset_end(link: *mut ata_link, class: *mut u32, rc: i32) {
    if (unsafe {
        static_branch_unlikely__9!(
            core::ptr::addr_of_mut!(__tracepoint_ata_slave_hardreset_end.key)
        )
    }) != 0 {
        __do_trace_ata_slave_hardreset_end(link, class, rc);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_754: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_link_softreset_end(link: *mut ata_link, class: *mut u32, rc: i32) {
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
        let mut __UNIQUE_ID_guard_756: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_756)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_757: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_757)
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
            unsafe { __compiletime_assert_759() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_link_softreset_end)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_758: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_758;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, i32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, i32) -> i32>>(
                    __SCT__tp_func_ata_link_softreset_end as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, link, class, rc) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_link_softreset_end: __SlateAlign16<[u8; 23]> = __SlateAlign16(
    *b"ata_link_softreset_end\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_link_softreset_end_760: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_link_softreset_end)
    as *mut ();

fn trace_ata_link_softreset_end(link: *mut ata_link, class: *mut u32, rc: i32) {
    if (unsafe {
        static_branch_unlikely__12!(
            core::ptr::addr_of_mut!(__tracepoint_ata_link_softreset_end.key)
        )
    }) != 0 {
        __do_trace_ata_link_softreset_end(link, class, rc);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_761: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_link_postreset(link: *mut ata_link, class: *mut u32, rc: i32) {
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
        let mut __UNIQUE_ID_guard_763: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_763)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_764: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_764)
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
            unsafe { __compiletime_assert_766() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_link_postreset)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_765: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_765;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, i32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, i32) -> i32>>(
                    __SCT__tp_func_ata_link_postreset as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, link, class, rc) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_link_postreset: __SlateAlign16<[u8; 19]> = __SlateAlign16(
    *b"ata_link_postreset\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_link_postreset_767: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_link_postreset)
    as *mut ();

fn trace_ata_link_postreset(link: *mut ata_link, class: *mut u32, rc: i32) {
    if (unsafe {
        static_branch_unlikely__10!(
            core::ptr::addr_of_mut!(__tracepoint_ata_link_postreset.key)
        )
    }) != 0 {
        __do_trace_ata_link_postreset(link, class, rc);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_768: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_slave_postreset(link: *mut ata_link, class: *mut u32, rc: i32) {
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
        let mut __UNIQUE_ID_guard_770: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_770)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_771: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_771)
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
            unsafe { __compiletime_assert_773() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_slave_postreset)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_772: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_772;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, i32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_link, *mut u32, i32) -> i32>>(
                    __SCT__tp_func_ata_slave_postreset as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, link, class, rc) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_slave_postreset: __SlateAlign16<[u8; 20]> = __SlateAlign16(
    *b"ata_slave_postreset\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_slave_postreset_774: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_slave_postreset)
    as *mut ();

fn trace_ata_slave_postreset(link: *mut ata_link, class: *mut u32, rc: i32) {
    if (unsafe {
        static_branch_unlikely__11!(
            core::ptr::addr_of_mut!(__tracepoint_ata_slave_postreset.key)
        )
    }) != 0 {
        __do_trace_ata_slave_postreset(link, class, rc);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_775: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_std_sched_eh(mut ap: *mut ata_port) {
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
        let mut __UNIQUE_ID_guard_777: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_777)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_778: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_778)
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
            unsafe { __compiletime_assert_780() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_std_sched_eh)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_779: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_779;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_port) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_port) -> i32>>(
                    __SCT__tp_func_ata_std_sched_eh as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, TP_ARGS__6!(ap)) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_std_sched_eh: __SlateAlign16<[u8; 17]> = __SlateAlign16(
    *b"ata_std_sched_eh\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_std_sched_eh_781: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_std_sched_eh)
    as *mut ();

fn trace_ata_std_sched_eh(ap: *mut ata_port) {
    if (unsafe {
        static_branch_unlikely__13!(
            core::ptr::addr_of_mut!(__tracepoint_ata_std_sched_eh.key)
        )
    }) != 0 {
        __do_trace_ata_std_sched_eh(ap);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_782: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_port_freeze(mut ap: *mut ata_port) {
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
        let mut __UNIQUE_ID_guard_784: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_784)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_785: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_785)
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
            unsafe { __compiletime_assert_787() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_port_freeze)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_786: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_786;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_port) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_port) -> i32>>(
                    __SCT__tp_func_ata_port_freeze as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, TP_ARGS__6!(ap)) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_port_freeze: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    *b"ata_port_freeze\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_port_freeze_788: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_port_freeze)
    as *mut ();

fn trace_ata_port_freeze(ap: *mut ata_port) {
    if (unsafe {
        static_branch_unlikely__14!(
            core::ptr::addr_of_mut!(__tracepoint_ata_port_freeze.key)
        )
    }) != 0 {
        __do_trace_ata_port_freeze(ap);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_789: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_ata_port_thaw(mut ap: *mut ata_port) {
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
        let mut __UNIQUE_ID_guard_791: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_791)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_792: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_792)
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
            unsafe { __compiletime_assert_794() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_ata_port_thaw)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_793: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_793;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), *mut ata_port) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), *mut ata_port) -> i32>>(
                    __SCT__tp_func_ata_port_thaw as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, TP_ARGS__6!(ap)) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_ata_port_thaw: [u8; 14] = *b"ata_port_thaw\0";

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_ata_port_thaw_795: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_ata_port_thaw)
    as *mut ();

fn trace_ata_port_thaw(ap: *mut ata_port) {
    if (unsafe {
        static_branch_unlikely__15!(
            core::ptr::addr_of_mut!(__tracepoint_ata_port_thaw.key)
        )
    }) != 0 {
        __do_trace_ata_port_thaw(ap);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_796: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn ata_port_eh_scheduled(ap: *mut ata_port) -> bool {
    (unsafe { (*ap).pflags })
        & ((ATA_PFLAG_EH_PENDING | ATA_PFLAG_EH_IN_PROGRESS) as u32) != 0
}

fn zpodd_dev_enabled(dev: *mut ata_device) -> bool {
    false
}

fn zpodd_on_suspend(dev: *mut ata_device) {}

fn zpodd_post_poweron(dev: *mut ata_device) {}

/// The following table determines how we sequence resets.  Each entry
/// represents timeout for that try.  The first try can be soft or
/// hardreset.  All others are hardreset if available.  In most cases
/// the first reset w/ 10sec timeout should succeed.  Following entries
/// are mostly for error handling, hotplug and those outlier devices that
/// take an exceptionally long time to recover from reset.
/// most drives spin up by 10sec
/// > 99% working drives spin up before 20sec
/// give > 30 secs of idleness for outlier devices
/// and sweet one last chance
/// > 1 min has elapsed, give up
static ata_eh_reset_timeouts: __SlateAlign16<[u32; 5]> = __SlateAlign16(
    [10000u32, 10000u32, 35000u32, 5000u32, !0u32],
);

/// covers > 99% of successes and not too boring on failures
/// combined time till here is enough even for media access
/// for true idiots
static ata_eh_identify_timeouts: __SlateAlign16<[u32; 4]> = __SlateAlign16(
    [5000u32, 10000u32, 30000u32, !0u32],
);

/// Some drives are slow to read log pages when waking-up
/// combined time till here is enough even for media access
static ata_eh_revalidate_timeouts: [u32; 3] = [15000, 15000, !0u32];

/// be generous with flush
/// ditto
/// and even more generous
static ata_eh_flush_timeouts: __SlateAlign16<[u32; 4]> = __SlateAlign16(
    [15000u32, 15000u32, 30000u32, !0u32],
);

/// Some drives may be slow to standby
/// but don't hold up a suspend too long waiting for them
static ata_eh_standby_timeouts: [u32; 2] = [15000, !0u32];

/// same rationale as identify timeout
/// ditto
/// but no merciful 30sec for other commands, it just isn't worth it
static ata_eh_other_timeouts: [u32; 3] = [5000, 10000, !0u32];

#[repr(C)]
#[derive(Clone, Copy)]
struct ata_eh_cmd_timeout_ent {
    commands: *const u8,
    timeouts: *const u32,
}

// The following table determines timeouts to use for EH internal
// commands.  Each table entry is a command class and matches the
// commands the entry applies to and the timeout table to use.
//
// On the retry after a command timed out, the next timeout value from
// the table is used.  If the table doesn't contain further entries,
// the last value is used.
//
// ehc->cmd_timeout_idx keeps track of which timeout to use per
// command class, so if SET_FEATURES times out on the first try, the
// next try will use the second timeout value only for that class.
static ata_eh_cmd_timeout_table: __SlateAlign16<[ata_eh_cmd_timeout_ent; 9]> = __SlateAlign16(
    [
        ata_eh_cmd_timeout_ent {
            commands: core::ptr::addr_of!(__slate_compound_ata_eh_cmd_timeout_table_0)
                as *const u8,
            timeouts: core::ptr::addr_of!(ata_eh_identify_timeouts.0) as *const u32,
        },
        ata_eh_cmd_timeout_ent {
            commands: core::ptr::addr_of!(__slate_compound_ata_eh_cmd_timeout_table_1)
                as *const u8,
            timeouts: core::ptr::addr_of!(ata_eh_revalidate_timeouts) as *const u32,
        },
        ata_eh_cmd_timeout_ent {
            commands: core::ptr::addr_of!(__slate_compound_ata_eh_cmd_timeout_table_2)
                as *const u8,
            timeouts: core::ptr::addr_of!(ata_eh_other_timeouts) as *const u32,
        },
        ata_eh_cmd_timeout_ent {
            commands: core::ptr::addr_of!(__slate_compound_ata_eh_cmd_timeout_table_3)
                as *const u8,
            timeouts: core::ptr::addr_of!(ata_eh_other_timeouts) as *const u32,
        },
        ata_eh_cmd_timeout_ent {
            commands: core::ptr::addr_of!(__slate_compound_ata_eh_cmd_timeout_table_4)
                as *const u8,
            timeouts: core::ptr::addr_of!(ata_eh_other_timeouts) as *const u32,
        },
        ata_eh_cmd_timeout_ent {
            commands: core::ptr::addr_of!(__slate_compound_ata_eh_cmd_timeout_table_5)
                as *const u8,
            timeouts: core::ptr::addr_of!(ata_eh_other_timeouts) as *const u32,
        },
        ata_eh_cmd_timeout_ent {
            commands: core::ptr::addr_of!(__slate_compound_ata_eh_cmd_timeout_table_6)
                as *const u8,
            timeouts: core::ptr::addr_of!(ata_eh_flush_timeouts.0) as *const u32,
        },
        ata_eh_cmd_timeout_ent {
            commands: core::ptr::addr_of!(__slate_compound_ata_eh_cmd_timeout_table_7)
                as *const u8,
            timeouts: core::ptr::addr_of!(ata_eh_standby_timeouts) as *const u32,
        },
        ata_eh_cmd_timeout_ent {
            commands: core::ptr::addr_of!(__slate_compound_ata_eh_cmd_timeout_table_8)
                as *const u8,
            timeouts: core::ptr::addr_of!(ata_eh_reset_timeouts.0) as *const u32,
        },
    ],
);

fn __ata_ehi_pushv_desc(
    ehi: *mut ata_eh_info,
    fmt: *const u8,
    args: core::ffi::VaList<'static>,
) {
    let __v0: i32 = unsafe {
        vscnprintf(
            (*ehi).desc.as_mut_ptr().wrapping_offset((*ehi).desc_len as isize),
            ATA_EH_DESC_LEN.wrapping_sub((*ehi).desc_len) as u64,
            fmt,
            args.clone(),
        )
    };
    unsafe {
        (*ehi).desc_len = (*ehi).desc_len.wrapping_add(__v0);
    }
}

/// __ata_ehi_push_desc - push error description without adding separator
/// @ehi: target EHI
/// @fmt: printf format string
///
/// Format string according to @fmt and append it to @ehi->desc.
///
/// LOCKING:
/// spin_lock_irqsave(host lock)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.__ata_ehi_push_desc")]
unsafe extern "C" fn __ata_ehi_push_desc(
    ehi: *mut ata_eh_info,
    fmt: *const u8,
    mut __va_args: ...,
) {
    let mut args: core::ffi::VaList<'static> = unsafe { core::mem::zeroed() };
    args = unsafe {
        core::mem::transmute::<core::ffi::VaList<'_>, core::ffi::VaList<'static>>(
            __va_args.clone(),
        )
    };
    __ata_ehi_pushv_desc(ehi, fmt, args.clone());
    va_end!();
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___ata_ehi_push_desc_846: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_eh_info, *const u8, ...)>, *mut ()>(
        Some(__ata_ehi_push_desc),
    )
};

/// ata_ehi_push_desc - push error description with separator
/// @ehi: target EHI
/// @fmt: printf format string
///
/// Format string according to @fmt and append it to @ehi->desc.
/// If @ehi->desc is not empty, ", " is added in-between.
///
/// LOCKING:
/// spin_lock_irqsave(host lock)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_ehi_push_desc")]
unsafe extern "C" fn ata_ehi_push_desc(
    ehi: *mut ata_eh_info,
    fmt: *const u8,
    mut __va_args: ...,
) {
    let mut args: core::ffi::VaList<'static> = unsafe { core::mem::zeroed() };
    if (unsafe { (*ehi).desc_len }) != 0 {
        unsafe { __ata_ehi_push_desc(ehi, c", ".as_ptr() as *const u8) };
    }
    args = unsafe {
        core::mem::transmute::<core::ffi::VaList<'_>, core::ffi::VaList<'static>>(
            __va_args.clone(),
        )
    };
    __ata_ehi_pushv_desc(ehi, fmt, args.clone());
    va_end!();
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_ehi_push_desc_847: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_eh_info, *const u8, ...)>, *mut ()>(
        Some(ata_ehi_push_desc),
    )
};

/// ata_ehi_clear_desc - clean error description
/// @ehi: target EHI
///
/// Clear @ehi->desc.
///
/// LOCKING:
/// spin_lock_irqsave(host lock)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_ehi_clear_desc")]
extern "C" fn ata_ehi_clear_desc(ehi: *mut ata_eh_info) {
    unsafe {
        *(*ehi).desc.as_mut_ptr().wrapping_offset(0 as isize) = b'\0';
        (*ehi).desc_len = 0;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_ehi_clear_desc_848: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_eh_info)>, *mut ()>(
        Some(ata_ehi_clear_desc),
    )
};

/// ata_port_desc - append port description
/// @ap: target ATA port
/// @fmt: printf format string
///
/// Format string according to @fmt and append it to port
/// description.  If port description is not empty, " " is added
/// in-between.  This function is to be used while initializing
/// ata_host.  The description is printed on host registration.
///
/// LOCKING:
/// None.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_port_desc")]
unsafe extern "C" fn ata_port_desc(
    ap: *mut ata_port,
    fmt: *const u8,
    mut __va_args: ...,
) {
    let mut args: core::ffi::VaList<'static> = unsafe { core::mem::zeroed() };
    let __ret_warn_on: i32 = ((unsafe { (*ap).pflags }) & (ATA_PFLAG_INITIALIZING as u32)
        == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "849: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 849b - ., 3; .popsection\n# {0}",
                const 849i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_ata_port_desc_0,
                sym __slate_asm_string_ata_port_desc_1,
                const 260i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "850: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 850b - ., 4; .popsection\n# {0}",
                const 850i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if (unsafe { (*ap).link.eh_info.desc_len }) != 0 {
        unsafe {
            __ata_ehi_push_desc(
                core::ptr::addr_of_mut!((*ap).link.eh_info),
                c" ".as_ptr() as *const u8,
            )
        };
    }
    args = unsafe {
        core::mem::transmute::<core::ffi::VaList<'_>, core::ffi::VaList<'static>>(
            __va_args.clone(),
        )
    };
    __ata_ehi_pushv_desc(
        unsafe { core::ptr::addr_of_mut!((*ap).link.eh_info) },
        fmt,
        args.clone(),
    );
    va_end!();
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_port_desc_851: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_port, *const u8, ...)>, *mut ()>(
        Some(ata_port_desc),
    )
};

/// ata_port_pbar_desc - append PCI BAR description
/// @ap: target ATA port
/// @bar: target PCI BAR
/// @offset: offset into PCI BAR
/// @name: name of the area
///
/// If @offset is negative, this function formats a string which
/// contains the name, address, size and type of the BAR and
/// appends it to the port description.  If @offset is zero or
/// positive, only name and offsetted address is appended.
///
/// LOCKING:
/// None.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_port_pbar_desc")]
extern "C" fn ata_port_pbar_desc(
    ap: *mut ata_port,
    bar: i32,
    offset: i64,
    name: *const u8,
) {
    let pdev: *mut pci_dev = unsafe { to_pci_dev!((*(*ap).host).dev) };
    let mut r#type: *mut u8 = c"".as_ptr() as *mut u8;
    let mut start: u64 = 0;
    let mut len: u64 = 0;
    if pci_resource_flags!(pdev, bar) & (IORESOURCE_MEM as u64) != 0 {
        r#type = c"m".as_ptr() as *mut u8;
    } else {
        if pci_resource_flags!(pdev, bar) & (IORESOURCE_IO as u64) != 0 {
            r#type = c"i".as_ptr() as *mut u8;
        }
    }
    start = pci_resource_start!(pdev, bar) as u64;
    len = pci_resource_len!(pdev, bar) as u64;
    if offset < 0 {
        unsafe {
            ata_port_desc(
                ap,
                c"%s %s%llu@0x%llx".as_ptr() as *const u8,
                name,
                r#type,
                len,
                start,
            )
        };
    } else {
        unsafe {
            ata_port_desc(
                ap,
                c"%s 0x%llx".as_ptr() as *const u8,
                name,
                start.wrapping_add(offset as u64),
            )
        };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_port_pbar_desc_852: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_port, i32, i64, *const u8)>, *mut ()>(
        Some(ata_port_pbar_desc),
    )
};

fn ata_lookup_timeout_table(cmd: u8) -> i32 {
    for i in 0..ATA_EH_CMD_TIMEOUT_TABLE_SIZE {
        let mut cur: *const u8 = core::ptr::null();
        cur = ata_eh_cmd_timeout_table.0[i as usize].commands;
        while (unsafe { *cur }) != 0 {
            if (unsafe { *cur as i32 }) == (cmd as i32) {
                return i;
            }
            cur = cur.wrapping_offset(1 as isize);
        }
    }
    -1
}

/// ata_internal_cmd_timeout - determine timeout for an internal command
/// @dev: target device
/// @cmd: internal command to be issued
///
/// Determine timeout for internal command @cmd for @dev.
///
/// LOCKING:
/// EH context.
///
/// RETURNS:
/// Determined timeout.
#[unsafe(no_mangle)]
extern "C" fn ata_internal_cmd_timeout(dev: *mut ata_device, cmd: u8) -> u32 {
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*(*dev).link).eh_context)
    };
    let ent: i32 = ata_lookup_timeout_table(cmd);
    let mut idx: i32 = 0;
    if ent < 0 {
        return ATA_EH_CMD_DFL_TIMEOUT as u32;
    }
    idx = unsafe {
        *(*(*ehc).cmd_timeout_idx.as_mut_ptr().wrapping_offset((*dev).devno as isize))
            .as_mut_ptr()
            .wrapping_offset(ent as isize)
    };
    unsafe {
        *ata_eh_cmd_timeout_table.0[ent as usize].timeouts.wrapping_offset(idx as isize)
    }
}

/// ata_internal_cmd_timed_out - notification for internal command timeout
/// @dev: target device
/// @cmd: internal command which timed out
///
/// Notify EH that internal command @cmd for @dev timed out.  This
/// function should be called only for commands whose timeouts are
/// determined using ata_internal_cmd_timeout().
///
/// LOCKING:
/// EH context.
#[unsafe(no_mangle)]
extern "C" fn ata_internal_cmd_timed_out(dev: *mut ata_device, cmd: u8) {
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*(*dev).link).eh_context)
    };
    let ent: i32 = ata_lookup_timeout_table(cmd);
    let mut idx: i32 = 0;
    if ent < 0 {
        return;
    }
    idx = unsafe {
        *(*(*ehc).cmd_timeout_idx.as_mut_ptr().wrapping_offset((*dev).devno as isize))
            .as_mut_ptr()
            .wrapping_offset(ent as isize)
    };
    if (unsafe {
        *ata_eh_cmd_timeout_table.0[ent as usize].timeouts
            .wrapping_offset(idx.wrapping_add(1) as isize)
    }) != UINT_MAX {
        unsafe {
            *(*(*ehc).cmd_timeout_idx
                    .as_mut_ptr()
                    .wrapping_offset((*dev).devno as isize))
                .as_mut_ptr()
                .wrapping_offset(ent as isize) = (*(*(*ehc).cmd_timeout_idx
                        .as_mut_ptr()
                        .wrapping_offset((*dev).devno as isize))
                    .as_mut_ptr()
                    .wrapping_offset(ent as isize))
                .wrapping_add(1);
        }
    }
}

fn ata_ering_record(ering: *mut ata_ering, eflags: u32, err_mask: u32) {
    let mut ent: *mut ata_ering_entry = core::ptr::null_mut();
    let __ret_warn_on: i32 = (err_mask == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "853: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 853b - ., 3; .popsection\n# {0}",
                const 853i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_ata_ering_record_0,
                sym __slate_asm_string_ata_ering_record_1,
                const 383i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "854: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 854b - ., 4; .popsection\n# {0}",
                const 854i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        (*ering).cursor = (*ering).cursor.wrapping_add(1);
        (*ering).cursor %= ATA_ERING_SIZE;
    }
    ent = unsafe {
        (*ering).ring.as_mut_ptr().wrapping_offset((*ering).cursor as isize)
    };
    unsafe {
        (*ent).eflags = eflags;
        (*ent).err_mask = err_mask;
        (*ent).timestamp = get_jiffies_64();
    }
}

fn ata_ering_top(ering: *mut ata_ering) -> *mut ata_ering_entry {
    let ent: *mut ata_ering_entry = unsafe {
        (*ering).ring.as_mut_ptr().wrapping_offset((*ering).cursor as isize)
    };
    if (unsafe { (*ent).err_mask }) != 0 {
        return ent;
    }
    core::ptr::null_mut::<ata_ering_entry>()
}

#[unsafe(no_mangle)]
extern "C" fn ata_ering_map(
    ering: *mut ata_ering,
    map_fn: Option<unsafe extern "C" fn(*mut ata_ering_entry, *mut ()) -> i32>,
    arg: *mut (),
) -> i32 {
    let mut idx: i32 = 0;
    let mut rc: i32 = 0;
    let mut ent: *mut ata_ering_entry = core::ptr::null_mut();
    idx = unsafe { (*ering).cursor };
    loop {
        ent = unsafe { (*ering).ring.as_mut_ptr().wrapping_offset(idx as isize) };
        if (unsafe { (*ent).err_mask }) == 0 {
            break;
        }
        rc = unsafe { map_fn.unwrap()(ent, arg) };
        if rc != 0 {
            break;
        }
        idx = idx.wrapping_sub(1).wrapping_add(ATA_ERING_SIZE) % ATA_ERING_SIZE;
        if idx == unsafe { (*ering).cursor } {
            break;
        }
    }
    rc
}

#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_ering_clear_cb")]
extern "C" fn ata_ering_clear_cb(ent: *mut ata_ering_entry, void_arg: *mut ()) -> i32 {
    unsafe {
        (*ent).eflags |= ATA_EFLAG_OLD_ER as u32;
    }
    0
}

fn ata_ering_clear(ering: *mut ata_ering) {
    ata_ering_map(ering, Some(ata_ering_clear_cb), core::ptr::null_mut::<()>());
}

fn ata_eh_dev_action(dev: *mut ata_device) -> u32 {
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*(*dev).link).eh_context)
    };
    unsafe {
        (*ehc).i.action
            | *(*ehc).i.dev_action.as_mut_ptr().wrapping_offset((*dev).devno as isize)
    }
}

fn ata_eh_clear_action(
    link: *mut ata_link,
    dev: *mut ata_device,
    ehi: *mut ata_eh_info,
    action: u32,
) {
    let mut tdev: *mut ata_device = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(dev) {
        unsafe {
            (*ehi).action &= !action;
        }
        tdev = unsafe {
            ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
        };
        while !::slate_support::opaque_is_null(tdev) {
            unsafe {
                *(*ehi).dev_action
                    .as_mut_ptr()
                    .wrapping_offset((*tdev).devno as isize) &= !action;
            }
            tdev = unsafe { ata_dev_next(tdev, link, ATA_DITER_ALL) };
        }
    } else {
        // doesn't make sense for port-wide EH actions
        let __ret_warn_on: i32 = (action & (ATA_EH_PERDEV_MASK as u32) == 0) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
            unsafe {
                core::arch::asm!(
                    "855: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 855b - ., 3; .popsection\n# {0}",
                    const 855i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_ata_eh_clear_action_1,
                    sym __slate_asm_string_ata_eh_clear_action_2,
                    const 453i32,
                    const 2305i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "856: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 856b - ., 4; .popsection\n# {0}",
                    const 856i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
        // break ehi->action into ehi->dev_action
        if (unsafe { (*ehi).action }) & action != 0 {
            tdev = unsafe {
                ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
            };
            while !::slate_support::opaque_is_null(tdev) {
                unsafe {
                    *(*ehi).dev_action
                        .as_mut_ptr()
                        .wrapping_offset((*tdev).devno as isize) |= (*ehi).action
                        & action;
                }
                tdev = unsafe { ata_dev_next(tdev, link, ATA_DITER_ALL) };
            }
            unsafe {
                (*ehi).action &= !action;
            }
        }
        // turn off the specified per-dev action
        unsafe {
            *(*ehi).dev_action.as_mut_ptr().wrapping_offset((*dev).devno as isize) &= !action;
        }
    }
}

/// ata_eh_acquire - acquire EH ownership
/// @ap: ATA port to acquire EH ownership for
///
/// Acquire EH ownership for @ap.  This is the basic exclusion
/// mechanism for ports sharing a host.  Only one port hanging off
/// the same host can claim the ownership of EH.
///
/// LOCKING:
/// EH context.
#[unsafe(no_mangle)]
extern "C" fn ata_eh_acquire(ap: *mut ata_port) {
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*(*ap).host).eh_mutex)) };
    let __ret_warn_on: i32 = !::slate_support::opaque_is_null(
        unsafe { (*(*ap).host).eh_owner },
    ) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "857: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 857b - ., 3; .popsection\n# {0}",
                const 857i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_ata_eh_acquire_0,
                sym __slate_asm_string_ata_eh_acquire_1,
                const 483i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "858: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 858b - ., 4; .popsection\n# {0}",
                const 858i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        (*(*ap).host).eh_owner = get_current();
    }
}

/// ata_eh_release - release EH ownership
/// @ap: ATA port to release EH ownership for
///
/// Release EH ownership for @ap if the caller.  The caller must
/// have acquired EH ownership using ata_eh_acquire() previously.
///
/// LOCKING:
/// EH context.
#[unsafe(no_mangle)]
extern "C" fn ata_eh_release(ap: *mut ata_port) {
    let __ret_warn_on: i32 = ((unsafe { (*(*ap).host).eh_owner }) != get_current())
        as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "859: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 859b - ., 3; .popsection\n# {0}",
                const 859i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_ata_eh_release_0,
                sym __slate_asm_string_ata_eh_release_1,
                const 500i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "860: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 860b - ., 4; .popsection\n# {0}",
                const 860i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        (*(*ap).host).eh_owner = core::ptr::null_mut::<task_struct>();
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*(*ap).host).eh_mutex)) };
}

fn ata_eh_dev_disable(dev: *mut ata_device) {
    unsafe { ata_acpi_on_disable(dev) };
    unsafe {
        ata_down_xfermask_limit(dev, (ATA_DNXFER_FORCE_PIO0 | ATA_DNXFER_QUIET) as u32)
    };
    unsafe {
        (*dev).class = (*dev).class.wrapping_add(1);
    }
    // From now till the next successful probe, ering is used to
    // track probe failures.  Clear accumulated device error info.
    ata_ering_clear(unsafe { core::ptr::addr_of_mut!((*dev).ering) });
    unsafe { ata_dev_free_resources(dev) };
}

fn ata_eh_unload(ap: *mut ata_port) {
    let mut link: *mut ata_link = core::ptr::null_mut();
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut flags: u64 = 0;
    // Unless we are restarting, transition all enabled devices to
    // standby power mode.
    if (unsafe { system_state }) != SYSTEM_RESTART {
        link = unsafe {
            ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_PMP_FIRST)
        };
        while !::slate_support::opaque_is_null(link) {
            dev = unsafe {
                ata_dev_next(
                    core::ptr::null_mut::<ata_device>(),
                    link,
                    ATA_DITER_ENABLED,
                )
            };
            while !::slate_support::opaque_is_null(dev) {
                unsafe { ata_dev_power_set_standby(dev) };
                dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ENABLED) };
            }
            link = unsafe { ata_link_next(link, ap, ATA_LITER_PMP_FIRST) };
        }
    }
    // Restore SControl IPM and SPD for the next driver and
    // disable attached devices.
    link = unsafe {
        ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_PMP_FIRST)
    };
    while !::slate_support::opaque_is_null(link) {
        unsafe { sata_scr_write(link, SCR_CONTROL, (*link).saved_scontrol & 0xff0) };
        dev = unsafe {
            ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ENABLED)
        };
        while !::slate_support::opaque_is_null(dev) {
            ata_eh_dev_disable(dev);
            dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ENABLED) };
        }
        link = unsafe { ata_link_next(link, ap, ATA_LITER_PMP_FIRST) };
    }
    // freeze and set UNLOADED
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
    }
    ata_port_freeze(ap); // won't be thawed
    unsafe {
        (*ap).pflags &= !ATA_PFLAG_EH_PENDING as u32;
    } // clear pending from freeze
    unsafe {
        (*ap).pflags |= ATA_PFLAG_UNLOADED as u32;
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
}

/// ata_scsi_error - SCSI layer error handler callback
/// @host: SCSI host on which error occurred
///
/// Handles SCSI-layer-thrown error events.
///
/// LOCKING:
/// Inherited from SCSI layer (none, can sleep)
///
/// RETURNS:
/// Zero.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_scsi_error")]
extern "C" fn ata_scsi_error(host: *mut Scsi_Host) {
    let ap: *mut ata_port = ata_shost_to_port(host);
    let mut flags: u64 = 0;
    let mut nr_timedout: i32 = 0;
    let mut eh_work_q: list_head = list_head::ZERO;
    eh_work_q = list_head {
        next: core::ptr::addr_of_mut!(eh_work_q),
        prev: core::ptr::addr_of_mut!(eh_work_q),
    };
    unsafe {
        spin_lock_irqsave!((*host).host_lock, flags);
    }
    list_splice_init(
        unsafe { core::ptr::addr_of_mut!((*host).eh_cmd_q) },
        core::ptr::addr_of_mut!(eh_work_q),
    );
    spin_unlock_irqrestore(unsafe { (*host).host_lock }, flags);
    // First check what errors we got with ata_scsi_cmd_error_handler().
    // If we had no command timeouts and EH is not scheduled for this port,
    // meaning that we do not have any failed command, then there is no
    // need to go through the full port error handling. We only need to
    // flush the completed commands we have.
    nr_timedout = ata_scsi_cmd_error_handler(
        host,
        ap,
        core::ptr::addr_of_mut!(eh_work_q),
    );
    if nr_timedout != 0 || ata_port_eh_scheduled(ap) {
        ata_scsi_port_error_handler(host, ap);
    } else {
        unsafe { scsi_eh_flush_done_q(core::ptr::addr_of_mut!((*ap).eh_done_q)) };
    }
    let __ret_warn_on: i32 = (list_empty(
        core::ptr::addr_of_mut!(eh_work_q) as *const list_head,
    ) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "861: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 861b - ., 3; .popsection\n# {0}",
                const 861i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_ata_scsi_error_1,
                sym __slate_asm_string_ata_scsi_error_2,
                const 593i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "862: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 862b - ., 4; .popsection\n# {0}",
                const 862i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
}

/// ata_scsi_cmd_error_handler - error callback for a list of commands
/// @host:	scsi host containing the port
/// @ap:		ATA port within the host
/// @eh_work_q:	list of commands to process
///
/// process the given list of commands and return those finished to the
/// ap->eh_done_q.  This function is the first part of the libata error
/// handler which processes a given list of failed commands.
///
/// Return the number of commands that timed out.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_scsi_cmd_error_handler")]
extern "C" fn ata_scsi_cmd_error_handler(
    host: *mut Scsi_Host,
    ap: *mut ata_port,
    eh_work_q: *mut list_head,
) -> i32 {
    let mut i: i32 = 0;
    let mut flags: u64 = 0;
    let mut scmd: *mut scsi_cmnd = core::ptr::null_mut();
    let mut tmp: *mut scsi_cmnd = core::ptr::null_mut();
    let mut nr_timedout: i32 = 0;
    // make sure sff pio task is not running
    unsafe { ata_sff_flush_pio_task(ap) };
    // synchronize with host lock and sort out timeouts
    // For EH, all qcs are finished in one of three ways -
    // normal completion, error completion, and SCSI timeout.
    // Both completions can race against SCSI timeout.  When normal
    // completion wins, the qc never reaches EH.  When error
    // completion wins, the qc has ATA_QCFLAG_EH set.
    //
    // When SCSI timeout wins, things are a bit more complex.
    // Normal or error completion can occur after the timeout but
    // before this point.  In such cases, both types of
    // completions are honored.  A scmd is determined to have
    // timed out iff its associated qc is active and not failed.
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
    }
    // This must occur under the ap->lock as we don't want
    // a polled recovery to race the real interrupt handler
    //
    // The lost_interrupt handler checks for any completed but
    // non-notified command and completes much like an IRQ handler.
    //
    // We then fall into the error recovery code which will treat
    // this as if normal completion won the race
    if (unsafe { (*(*ap).ops).lost_interrupt }) != None {
        unsafe { (*(*ap).ops).lost_interrupt.unwrap()(ap) };
    }
    scmd = list_first_entry__29!(eh_work_q);
    tmp = list_next_entry__19!(scmd, eh_entry);
    while list_entry_is_head!(scmd, eh_work_q, eh_entry) == 0 {
        let mut qc: *mut ata_queued_cmd = core::ptr::null_mut();
        // If the scmd was added to EH, via ata_qc_schedule_eh() ->
        // scsi_timeout() -> scsi_eh_scmd_add(), scsi_timeout() will
        // have set DID_TIME_OUT (since libata does not have an abort
        // handler). Thus, to clear DID_TIME_OUT, clear the host byte.
        set_host_byte(scmd, DID_OK as u8);
        i = 0;
        while i < ATA_MAX_QUEUE
            && {
                let mut __v4: i32;
                qc = __ata_qc_from_tag(ap, i as u32);
                __v4 = 1i32;
                __v4 != 0
            } {
            if (unsafe { (*qc).scsicmd }) == scmd
                && (unsafe { (*qc).flags }) & (ATA_QCFLAG_ACTIVE as u64) != 0 {
                break;
            }
            i = i.wrapping_add(1);
        }
        if i < ATA_MAX_QUEUE {
            // the scmd has an associated qc
            if (unsafe { (*qc).flags }) & (ATA_QCFLAG_EH as u64) == 0 {
                // which hasn't failed yet, timeout
                set_host_byte(scmd, DID_TIME_OUT as u8);
                unsafe {
                    (*qc).err_mask |= AC_ERR_TIMEOUT;
                    (*qc).flags |= ATA_QCFLAG_EH as u64;
                }
                nr_timedout = nr_timedout.wrapping_add(1);
            }
        } else {
            // Normal completion occurred after
            // SCSI timeout but before this point.
            // Successfully complete it.
            unsafe {
                (*scmd).retries = (*scmd).allowed;
            }
            unsafe {
                scsi_eh_finish_cmd(scmd, core::ptr::addr_of_mut!((*ap).eh_done_q))
            };
        }
        scmd = tmp;
        tmp = list_next_entry__19!(tmp, eh_entry);
    }
    // If we have timed out qcs.  They belong to EH from
    // this point but the state of the controller is
    // unknown.  Freeze the port to make sure the IRQ
    // handler doesn't diddle with those qcs.  This must
    // be done atomically w.r.t. setting ATA_QCFLAG_EH.
    if nr_timedout != 0 {
        __ata_port_freeze(ap);
    }
    // initialize eh_tries
    unsafe {
        (*ap).eh_tries = ATA_EH_MAX_TRIES;
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
    nr_timedout
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_scsi_cmd_error_handler_863: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut Scsi_Host, *mut ata_port, *mut list_head) -> i32>, *mut ()>(
        Some(ata_scsi_cmd_error_handler),
    )
};

/// ata_scsi_port_error_handler - recover the port after the commands
/// @host:	SCSI host containing the port
/// @ap:		the ATA port
///
/// Handle the recovery of the port @ap after all the commands
/// have been recovered.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_scsi_port_error_handler")]
extern "C" fn ata_scsi_port_error_handler(host: *mut Scsi_Host, ap: *mut ata_port) {
    let mut flags: u64 = 0;
    let mut link: *mut ata_link = core::ptr::null_mut();
    // acquire EH ownership
    ata_eh_acquire(ap);
    loop {
        unsafe {
            timer_delete_sync(core::ptr::addr_of_mut!((*ap).fastdrain_timer))
        }; // kill fast drain timer
        // process port resume request
        ata_eh_handle_port_resume(ap);
        // fetch & clear EH info
        unsafe {
            spin_lock_irqsave!((*ap).lock, flags);
        }
        link = unsafe {
            ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_HOST_FIRST)
        };
        while !::slate_support::opaque_is_null(link) {
            let ehc: *mut ata_eh_context = unsafe {
                core::ptr::addr_of_mut!((*link).eh_context)
            };
            let mut dev: *mut ata_device = core::ptr::null_mut();
            unsafe {
                memset(
                    core::ptr::addr_of_mut!((*link).eh_context) as *mut (),
                    0i32,
                    core::mem::size_of::<ata_eh_context>() as u64,
                )
            };
            unsafe {
                (*link).eh_context.i = (*link).eh_info;
            }
            unsafe {
                memset(
                    core::ptr::addr_of_mut!((*link).eh_info) as *mut (),
                    0i32,
                    core::mem::size_of::<ata_eh_info>() as u64,
                )
            };
            dev = unsafe {
                ata_dev_next(
                    core::ptr::null_mut::<ata_device>(),
                    link,
                    ATA_DITER_ENABLED,
                )
            };
            while !::slate_support::opaque_is_null(dev) {
                let devno: i32 = unsafe { (*dev).devno as i32 };
                unsafe {
                    *(*ehc).saved_xfer_mode
                        .as_mut_ptr()
                        .wrapping_offset(devno as isize) = (*dev).xfer_mode;
                }
                if ata_ncq_enabled(dev) {
                    unsafe {
                        (*ehc).saved_ncq_enabled |= (1i32 << devno) as u32;
                    }
                }
                // If we are resuming, wake up the device
                if (unsafe { (*ap).pflags }) & (ATA_PFLAG_RESUMING as u32) != 0 {
                    unsafe {
                        (*dev).flags |= ATA_DFLAG_RESUMING as u64;
                        *(*ehc).i.dev_action
                            .as_mut_ptr()
                            .wrapping_offset(devno as isize) |= ATA_EH_SET_ACTIVE as u32;
                    }
                }
                dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ENABLED) };
            }
            link = unsafe { ata_link_next(link, ap, ATA_LITER_HOST_FIRST) };
        }
        unsafe {
            (*ap).pflags |= ATA_PFLAG_EH_IN_PROGRESS as u32;
            (*ap).pflags &= !ATA_PFLAG_EH_PENDING as u32;
            (*ap).excl_link = core::ptr::null_mut::<ata_link>();
        } // don't maintain exclusion over EH
        spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
        // invoke EH, skip if unloading or suspended
        if (unsafe { (*ap).pflags })
            & ((ATA_PFLAG_UNLOADING | ATA_PFLAG_SUSPENDED) as u32) == 0
            && unsafe { ata_adapter_is_online(ap) } {
            unsafe { (*(*ap).ops).error_handler.unwrap()(ap) };
        } else {
            // if unloading, commence suicide
            if (unsafe { (*ap).pflags }) & (ATA_PFLAG_UNLOADING as u32) != 0
                && (unsafe { (*ap).pflags }) & (ATA_PFLAG_UNLOADED as u32) == 0 {
                ata_eh_unload(ap);
            }
            ata_eh_finish(ap);
        }
        // process port suspend request
        ata_eh_handle_port_suspend(ap);
        // Exception might have happened after ->error_handler recovered the
        // port but before this point.  Repeat EH in such case.
        unsafe {
            spin_lock_irqsave!((*ap).lock, flags);
        }
        if (unsafe { (*ap).pflags }) & (ATA_PFLAG_EH_PENDING as u32) != 0 {
            let __v4: i32 = unsafe { (*ap).eh_tries.wrapping_sub(1) };
            unsafe {
                (*ap).eh_tries = __v4;
            }
            if __v4 != 0 {
                spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
                continue;
            }
            unsafe {
                printk!(
                    c"\x013ata%u: EH pending after %d tries, giving up\n".as_ptr()
                        as *mut u8,
                    (*ap).print_id,
                    ATA_EH_MAX_TRIES
                );
                (*ap).pflags &= !ATA_PFLAG_EH_PENDING as u32;
            }
        }
        break;
    }
    // this run is complete, make sure EH info is clear
    link = unsafe {
        ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_HOST_FIRST)
    };
    while !::slate_support::opaque_is_null(link) {
        unsafe {
            memset(
                core::ptr::addr_of_mut!((*link).eh_info) as *mut (),
                0i32,
                core::mem::size_of::<ata_eh_info>() as u64,
            )
        };
        link = unsafe { ata_link_next(link, ap, ATA_LITER_HOST_FIRST) };
    }
    // end eh (clear host_eh_scheduled) while holding ap->lock such that if
    // exception occurs after this point but before EH completion, SCSI
    // midlayer will re-initiate EH.
    unsafe { (*(*ap).ops).end_eh.unwrap()(ap) };
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
    ata_eh_release(ap);
    unsafe { scsi_eh_flush_done_q(core::ptr::addr_of_mut!((*ap).eh_done_q)) };
    // clean up
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
        (*ap).pflags &= !ATA_PFLAG_RESUMING as u32;
    }
    if (unsafe { (*ap).pflags }) & (ATA_PFLAG_LOADING as u32) != 0 {
        unsafe {
            (*ap).pflags &= !ATA_PFLAG_LOADING as u32;
        }
    } else {
        if (unsafe { (*ap).pflags }) & (ATA_PFLAG_SCSI_HOTPLUG as u32) != 0
            && (unsafe { (*ap).flags }) & (ATA_FLAG_SAS_HOST as u64) == 0 {
            unsafe {
                queue_delayed_work(
                    system_dfl_long_wq,
                    core::ptr::addr_of_mut!((*ap).hotplug_task),
                    0u64,
                )
            };
        }
    }
    if (unsafe { (*ap).pflags }) & (ATA_PFLAG_RECOVERED as u32) != 0 {
        unsafe {
            printk__3!(c"\x016ata%u: EH complete\n".as_ptr() as *mut u8, (*ap).print_id);
        }
    }
    unsafe {
        (*ap).pflags &= !(ATA_PFLAG_SCSI_HOTPLUG | ATA_PFLAG_RECOVERED) as u32;
    }
    // tell wait_eh that we're done
    unsafe {
        (*ap).pflags &= !ATA_PFLAG_EH_IN_PROGRESS as u32;
        wake_up_all!(core::ptr::addr_of_mut!((*ap).eh_wait_q));
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_scsi_port_error_handler_864: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut Scsi_Host, *mut ata_port)>, *mut ()>(
        Some(ata_scsi_port_error_handler),
    )
};

/// ata_port_wait_eh - Wait for the currently pending EH to complete
/// @ap: Port to wait EH for
///
/// Wait until the currently pending EH is complete.
///
/// LOCKING:
/// Kernel thread context (may sleep).
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_port_wait_eh")]
extern "C" fn ata_port_wait_eh(ap: *mut ata_port) {
    let mut flags: u64 = 0;
    let mut wait: wait_queue_entry = wait_queue_entry::ZERO;
    wait = {
        let mut __t0: wait_queue_entry = unsafe { core::mem::zeroed() };
        __t0.private = get_current() as *mut ();
        __t0.func = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut wait_queue_entry, u32, i32, *mut ()) -> i32>>(
                autoremove_wake_function as *const (),
            )
        };
        __t0.entry = list_head {
            next: core::ptr::addr_of_mut!(wait.entry),
            prev: core::ptr::addr_of_mut!(wait.entry),
        };
        __t0
    };
    loop {
        unsafe {
            spin_lock_irqsave!((*ap).lock, flags);
        }
        while ata_port_eh_scheduled(ap) {
            unsafe {
                prepare_to_wait(
                    core::ptr::addr_of_mut!((*ap).eh_wait_q),
                    core::ptr::addr_of_mut!(wait),
                    TASK_UNINTERRUPTIBLE,
                )
            };
            spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
            unsafe { schedule() };
            unsafe {
                spin_lock_irqsave!((*ap).lock, flags);
            }
        }
        unsafe {
            finish_wait(
                core::ptr::addr_of_mut!((*ap).eh_wait_q),
                core::ptr::addr_of_mut!(wait),
            )
        };
        spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
        // make sure SCSI EH is complete
        if scsi_host_in_recovery(unsafe { (*ap).scsi_host }) != 0 {
            unsafe { ata_msleep(ap, 10u32) };
            continue;
        }
        break;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_port_wait_eh_865: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_port)>, *mut ()>(
        Some(ata_port_wait_eh),
    )
};

fn ata_eh_nr_in_flight(ap: *mut ata_port) -> u32 {
    let mut qc: *mut ata_queued_cmd = core::ptr::null_mut();
    let mut tag: u32 = 0;
    let mut nr: u32 = 0;
    // count only non-internal commands
    tag = 0;
    while tag < (ATA_MAX_QUEUE as u32)
        && {
            let mut __v0: i32;
            qc = ata_qc_from_tag(ap, tag);
            __v0 = 1i32;
            __v0 != 0
        } {
        if !::slate_support::opaque_is_null(qc) {
            nr = nr.wrapping_add(1);
        }
        tag = tag.wrapping_add(1);
    }
    nr
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_eh_fastdrain_timerfn")]
extern "C" fn ata_eh_fastdrain_timerfn(t: *mut timer_list) {
    let ap: *mut ata_port = timer_container_of__3!(t);
    let mut flags: u64 = 0;
    let mut cnt: u32 = 0;
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
    }
    cnt = ata_eh_nr_in_flight(ap);
    // are we done?
    if cnt != 0 {
        if cnt == unsafe { (*ap).fastdrain_cnt } {
            let mut qc: *mut ata_queued_cmd = core::ptr::null_mut();
            let mut tag: u32 = 0;
            // No progress during the last interval, tag all
            // in-flight qcs as timed out and freeze the port.
            tag = 0;
            while tag < (ATA_MAX_QUEUE as u32)
                && {
                    let mut __v2: i32;
                    qc = ata_qc_from_tag(ap, tag);
                    __v2 = 1i32;
                    __v2 != 0
                } {
                if !::slate_support::opaque_is_null(qc) {
                    unsafe {
                        (*qc).err_mask |= AC_ERR_TIMEOUT;
                    }
                }
                tag = tag.wrapping_add(1);
            }
            ata_port_freeze(ap);
        } else {
            // some qcs have finished, give it another chance
            unsafe {
                (*ap).fastdrain_cnt = cnt;
                (*ap).fastdrain_timer.expires = ata_deadline(
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies)),
                    ATA_EH_FASTDRAIN_INTERVAL as u32,
                );
            }
            unsafe { add_timer(core::ptr::addr_of_mut!((*ap).fastdrain_timer)) };
        }
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
}

/// ata_eh_set_pending - set ATA_PFLAG_EH_PENDING and activate fast drain
/// @ap: target ATA port
/// @fastdrain: activate fast drain
///
/// Set ATA_PFLAG_EH_PENDING and activate fast drain if @fastdrain
/// is non-zero and EH wasn't pending before.  Fast drain ensures
/// that EH kicks in in timely manner.
///
/// LOCKING:
/// spin_lock_irqsave(host lock)
fn ata_eh_set_pending(ap: *mut ata_port, fastdrain: bool) {
    let mut cnt: u32 = 0;
    // already scheduled?
    if (unsafe { (*ap).pflags }) & (ATA_PFLAG_EH_PENDING as u32) != 0 {
        return;
    }
    unsafe {
        (*ap).pflags |= ATA_PFLAG_EH_PENDING as u32;
    }
    // If we have deferred QCs, requeue them so that the SCSI EH task can
    // run.
    unsafe { ata_scsi_requeue_deferred_qc(ap, core::ptr::null_mut::<scsi_cmnd>()) };
    if !fastdrain {
        return;
    }
    // do we have in-flight qcs?
    cnt = ata_eh_nr_in_flight(ap);
    if cnt == 0 {
        return;
    }
    // activate fast drain
    unsafe {
        (*ap).fastdrain_cnt = cnt;
        (*ap).fastdrain_timer.expires = ata_deadline(
            core::ptr::read_volatile(core::ptr::addr_of!(jiffies)),
            ATA_EH_FASTDRAIN_INTERVAL as u32,
        );
    }
    unsafe { add_timer(core::ptr::addr_of_mut!((*ap).fastdrain_timer)) };
}

/// ata_qc_schedule_eh - schedule qc for error handling
/// @qc: command to schedule error handling for
///
/// Schedule error handling for @qc.  EH will kick in as soon as
/// other commands are drained.
///
/// LOCKING:
/// spin_lock_irqsave(host lock)
#[unsafe(no_mangle)]
extern "C" fn ata_qc_schedule_eh(qc: *mut ata_queued_cmd) {
    let ap: *mut ata_port = unsafe { (*qc).ap };
    unsafe {
        (*qc).flags |= ATA_QCFLAG_EH as u64;
    }
    ata_eh_set_pending(ap, true);
    // The following will fail if timeout has already expired.
    // ata_scsi_error() takes care of such scmds on EH entry.
    // Note that ATA_QCFLAG_EH is unconditionally set after
    // this function completes.
    unsafe { blk_abort_request(scsi_cmd_to_rq((*qc).scsicmd)) };
}

/// ata_std_sched_eh - non-libsas ata_ports issue eh with this common routine
/// @ap: ATA port to schedule EH for
///
/// 	LOCKING: inherited from ata_port_schedule_eh
/// 	spin_lock_irqsave(host lock)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_std_sched_eh")]
extern "C" fn ata_std_sched_eh(ap: *mut ata_port) {
    if (unsafe { (*ap).pflags }) & (ATA_PFLAG_INITIALIZING as u32) != 0 {
        return;
    }
    ata_eh_set_pending(ap, true);
    unsafe { scsi_schedule_eh((*ap).scsi_host) };
    trace_ata_std_sched_eh(ap);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_std_sched_eh_866: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_port)>, *mut ()>(
        Some(ata_std_sched_eh),
    )
};

/// ata_std_end_eh - non-libsas ata_ports complete eh with this common routine
/// @ap: ATA port to end EH for
///
/// In the libata object model there is a 1:1 mapping of ata_port to
/// shost, so host fields can be directly manipulated under ap->lock, in
/// the libsas case we need to hold a lock at the ha->level to coordinate
/// these events.
///
/// 	LOCKING:
/// 	spin_lock_irqsave(host lock)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_std_end_eh")]
extern "C" fn ata_std_end_eh(ap: *mut ata_port) {
    let host: *mut Scsi_Host = unsafe { (*ap).scsi_host };
    unsafe {
        (*host).host_eh_scheduled = 0;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_std_end_eh_867: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_port)>, *mut ()>(
        Some(ata_std_end_eh),
    )
};

/// ata_port_schedule_eh - schedule error handling without a qc
/// @ap: ATA port to schedule EH for
///
/// Schedule error handling for @ap.  EH will kick in as soon as
/// all commands are drained.
///
/// LOCKING:
/// spin_lock_irqsave(host lock)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_port_schedule_eh")]
extern "C" fn ata_port_schedule_eh(ap: *mut ata_port) {
    // see: ata_std_sched_eh, unless you know better
    unsafe { (*(*ap).ops).sched_eh.unwrap()(ap) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_port_schedule_eh_868: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_port)>, *mut ()>(
        Some(ata_port_schedule_eh),
    )
};

fn ata_do_link_abort(ap: *mut ata_port, link: *mut ata_link) -> i32 {
    let mut qc: *mut ata_queued_cmd = core::ptr::null_mut();
    let mut tag: i32 = 0;
    let mut nr_aborted: i32 = 0;
    // we're gonna abort all commands, no need for fast drain
    ata_eh_set_pending(ap, false);
    // include internal tag in iteration
    tag = 0;
    while tag < ATA_MAX_QUEUE.wrapping_add(1)
        && {
            let mut __v0: i32;
            qc = ata_qc_from_tag(ap, tag as u32);
            __v0 = 1i32;
            __v0 != 0
        } {
        if !::slate_support::opaque_is_null(qc)
            && (::slate_support::opaque_is_null(link)
                || (unsafe { (*(*qc).dev).link }) == link) {
            unsafe {
                (*qc).flags |= ATA_QCFLAG_EH as u64;
            }
            unsafe { ata_qc_complete(qc) };
            nr_aborted = nr_aborted.wrapping_add(1);
        }
        tag = tag.wrapping_add(1);
    }
    if nr_aborted == 0 {
        ata_port_schedule_eh(ap);
    }
    nr_aborted
}

/// ata_link_abort - abort all qc's on the link
/// @link: ATA link to abort qc's for
///
/// Abort all active qc's active on @link and schedule EH.
///
/// LOCKING:
/// spin_lock_irqsave(host lock)
///
/// RETURNS:
/// Number of aborted qc's.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_link_abort")]
extern "C" fn ata_link_abort(link: *mut ata_link) -> i32 {
    ata_do_link_abort(unsafe { (*link).ap }, link)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_link_abort_869: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_link) -> i32>, *mut ()>(
        Some(ata_link_abort),
    )
};

/// ata_port_abort - abort all qc's on the port
/// @ap: ATA port to abort qc's for
///
/// Abort all active qc's of @ap and schedule EH.
///
/// LOCKING:
/// spin_lock_irqsave(host_set lock)
///
/// RETURNS:
/// Number of aborted qc's.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_port_abort")]
extern "C" fn ata_port_abort(ap: *mut ata_port) -> i32 {
    ata_do_link_abort(ap, core::ptr::null_mut::<ata_link>())
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_port_abort_870: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_port) -> i32>, *mut ()>(
        Some(ata_port_abort),
    )
};

/// __ata_port_freeze - freeze port
/// @ap: ATA port to freeze
///
/// This function is called when HSM violation or some other
/// condition disrupts normal operation of the port.  Frozen port
/// is not allowed to perform any operation until the port is
/// thawed, which usually follows a successful reset.
///
/// ap->ops->freeze() callback can be used for freezing the port
/// hardware-wise (e.g. mask interrupt and stop DMA engine).  If a
/// port cannot be frozen hardware-wise, the interrupt handler
/// must ack and clear interrupts unconditionally while the port
/// is frozen.
///
/// LOCKING:
/// spin_lock_irqsave(host lock)
fn __ata_port_freeze(ap: *mut ata_port) {
    if (unsafe { (*(*ap).ops).freeze }) != None {
        unsafe { (*(*ap).ops).freeze.unwrap()(ap) };
    }
    unsafe {
        (*ap).pflags |= ATA_PFLAG_FROZEN as u32;
    }
    trace_ata_port_freeze(ap);
}

/// ata_port_freeze - abort & freeze port
/// @ap: ATA port to freeze
///
/// Abort and freeze @ap.  The freeze operation must be called
/// first, because some hardware requires special operations
/// before the taskfile registers are accessible.
///
/// LOCKING:
/// spin_lock_irqsave(host lock)
///
/// RETURNS:
/// Number of aborted commands.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_port_freeze")]
extern "C" fn ata_port_freeze(ap: *mut ata_port) -> i32 {
    __ata_port_freeze(ap);
    ata_port_abort(ap)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_port_freeze_871: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_port) -> i32>, *mut ()>(
        Some(ata_port_freeze),
    )
};

/// ata_eh_freeze_port - EH helper to freeze port
/// @ap: ATA port to freeze
///
/// Freeze @ap.
///
/// LOCKING:
/// None.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_eh_freeze_port")]
extern "C" fn ata_eh_freeze_port(ap: *mut ata_port) {
    let mut flags: u64 = 0;
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
    }
    __ata_port_freeze(ap);
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_eh_freeze_port_872: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_port)>, *mut ()>(
        Some(ata_eh_freeze_port),
    )
};

/// ata_eh_thaw_port - EH helper to thaw port
/// @ap: ATA port to thaw
///
/// Thaw frozen port @ap.
///
/// LOCKING:
/// None.
#[unsafe(no_mangle)]
extern "C" fn ata_eh_thaw_port(ap: *mut ata_port) {
    let mut flags: u64 = 0;
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
        (*ap).pflags &= !ATA_PFLAG_FROZEN as u32;
    }
    if (unsafe { (*(*ap).ops).thaw }) != None {
        unsafe { (*(*ap).ops).thaw.unwrap()(ap) };
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
    trace_ata_port_thaw(ap);
}

#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_eh_scsidone")]
extern "C" fn ata_eh_scsidone(scmd: *mut scsi_cmnd) {
    // nada
}

fn __ata_eh_qc_complete(qc: *mut ata_queued_cmd) {
    let ap: *mut ata_port = unsafe { (*qc).ap };
    let scmd: *mut scsi_cmnd = unsafe { (*qc).scsicmd };
    let mut flags: u64 = 0;
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
        (*qc).scsidone = Some(ata_eh_scsidone);
    }
    unsafe { __ata_qc_complete(qc) };
    let __ret_warn_on: i32 = ata_tag_valid(unsafe { (*qc).tag }) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "873: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 873b - ., 3; .popsection\n# {0}",
                const 873i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___ata_eh_qc_complete_1,
                sym __slate_asm_string___ata_eh_qc_complete_2,
                const 1211i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "874: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 874b - ., 4; .popsection\n# {0}",
                const 874i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
    unsafe { scsi_eh_finish_cmd(scmd, core::ptr::addr_of_mut!((*ap).eh_done_q)) };
}

/// ata_eh_qc_complete - Complete an active ATA command from EH
/// @qc: Command to complete
///
/// Indicate to the mid and upper layers that an ATA command has
/// completed.  To be used from EH.
fn ata_eh_qc_complete(qc: *mut ata_queued_cmd) {
    let scmd: *mut scsi_cmnd = unsafe { (*qc).scsicmd };
    unsafe {
        (*scmd).retries = (*scmd).allowed;
    }
    __ata_eh_qc_complete(qc);
}

/// ata_eh_qc_retry - Tell midlayer to retry an ATA command after EH
/// @qc: Command to retry
///
/// Indicate to the mid and upper layers that an ATA command
/// should be retried.  To be used from EH.
///
/// SCSI midlayer limits the number of retries to scmd->allowed.
/// scmd->allowed is incremented for commands which get retried
/// due to unrelated failures (qc->err_mask is zero).
fn ata_eh_qc_retry(qc: *mut ata_queued_cmd) {
    let scmd: *mut scsi_cmnd = unsafe { (*qc).scsicmd };
    if (unsafe { (*qc).err_mask }) == 0 {
        unsafe {
            (*scmd).allowed = (*scmd).allowed.wrapping_add(1);
        }
    }
    __ata_eh_qc_complete(qc);
}

/// ata_dev_disable - disable ATA device
/// @dev: ATA device to disable
///
/// Disable @dev.
///
/// Locking:
/// EH context.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_dev_disable")]
extern "C" fn ata_dev_disable(dev: *mut ata_device) {
    if ata_dev_enabled(dev as *const ata_device) == 0 {
        return;
    }
    unsafe {
        printk!(
            c"\x014ata%u.%02u: disable device\n".as_ptr() as *mut u8,
            (*(*(*dev).link).ap).print_id,
            ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno)
        );
    }
    ata_eh_dev_disable(dev);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_dev_disable_875: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_device)>, *mut ()>(
        Some(ata_dev_disable),
    )
};

/// ata_eh_detach_dev - detach ATA device
/// @dev: ATA device to detach
///
/// Detach @dev.
///
/// LOCKING:
/// None.
#[unsafe(no_mangle)]
extern "C" fn ata_eh_detach_dev(dev: *mut ata_device) {
    let link: *mut ata_link = unsafe { (*dev).link };
    let ap: *mut ata_port = unsafe { (*link).ap };
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*link).eh_context)
    };
    let mut flags: u64 = 0;
    // If the device is still enabled, transition it to standby power mode
    // (i.e. spin down HDDs) and disable it.
    if ata_dev_enabled(dev as *const ata_device) != 0 {
        unsafe { ata_dev_power_set_standby(dev) };
        ata_eh_dev_disable(dev);
    }
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
        (*dev).flags &= !ATA_DFLAG_DETACH as u64;
    }
    if unsafe { ata_scsi_offline_dev(dev) } {
        unsafe {
            (*dev).flags |= ATA_DFLAG_DETACHED as u64;
            (*ap).pflags |= ATA_PFLAG_SCSI_HOTPLUG as u32;
        }
    }
    // clear per-dev EH info
    ata_eh_clear_action(
        link,
        dev,
        unsafe { core::ptr::addr_of_mut!((*link).eh_info) },
        ATA_EH_PERDEV_MASK as u32,
    );
    ata_eh_clear_action(
        link,
        dev,
        unsafe { core::ptr::addr_of_mut!((*link).eh_context.i) },
        ATA_EH_PERDEV_MASK as u32,
    );
    unsafe {
        *(*ehc).saved_xfer_mode.as_mut_ptr().wrapping_offset((*dev).devno as isize) = 0;
        (*ehc).saved_ncq_enabled &= !(1i32 << (*dev).devno) as u32;
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
}

/// ata_eh_about_to_do - about to perform eh_action
/// @link: target ATA link
/// @dev: target ATA dev for per-dev action (can be NULL)
/// @action: action about to be performed
///
/// Called just before performing EH actions to clear related bits
/// in @link->eh_info such that eh actions are not unnecessarily
/// repeated.
///
/// LOCKING:
/// None.
#[unsafe(no_mangle)]
extern "C" fn ata_eh_about_to_do(
    link: *mut ata_link,
    dev: *mut ata_device,
    action: u32,
) {
    let ap: *mut ata_port = unsafe { (*link).ap };
    let ehi: *mut ata_eh_info = unsafe { core::ptr::addr_of_mut!((*link).eh_info) };
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*link).eh_context)
    };
    let mut flags: u64 = 0;
    trace_ata_eh_about_to_do(
        link,
        if !::slate_support::opaque_is_null(dev) {
            unsafe { (*dev).devno }
        } else {
            0u32
        },
        action,
    );
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
    }
    ata_eh_clear_action(link, dev, ehi, action);
    // About to take EH action, set RECOVERED.  Ignore actions on
    // slave links as master will do them again.
    if (unsafe { (*ehc).i.flags }) & (ATA_EHI_QUIET as u32) == 0
        && link != unsafe { (*ap).slave_link } {
        unsafe {
            (*ap).pflags |= ATA_PFLAG_RECOVERED as u32;
        }
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
}

/// ata_eh_done - EH action complete
/// @link: ATA link for which EH actions are complete
/// @dev: target ATA dev for per-dev action (can be NULL)
/// @action: action just completed
///
/// Called right after performing EH actions to clear related bits
/// in @link->eh_context.
///
/// LOCKING:
/// None.
#[unsafe(no_mangle)]
extern "C" fn ata_eh_done(link: *mut ata_link, dev: *mut ata_device, action: u32) {
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*link).eh_context)
    };
    trace_ata_eh_done(
        link,
        if !::slate_support::opaque_is_null(dev) {
            unsafe { (*dev).devno }
        } else {
            0u32
        },
        action,
    );
    ata_eh_clear_action(link, dev, unsafe { core::ptr::addr_of_mut!((*ehc).i) }, action);
}

/// ata_err_string - convert err_mask to descriptive string
/// @err_mask: error mask to convert to string
///
/// Convert @err_mask to descriptive string.  Errors are
/// prioritized according to severity and only the most severe
/// error is reported.
///
/// LOCKING:
/// None.
///
/// RETURNS:
/// Descriptive string for @err_mask
fn ata_err_string(err_mask: u32) -> *const u8 {
    if err_mask & AC_ERR_HOST_BUS != 0 {
        return c"host bus error".as_ptr() as *const u8;
    }
    if err_mask & AC_ERR_ATA_BUS != 0 {
        return c"ATA bus error".as_ptr() as *const u8;
    }
    if err_mask & AC_ERR_TIMEOUT != 0 {
        return c"timeout".as_ptr() as *const u8;
    }
    if err_mask & AC_ERR_HSM != 0 {
        return c"HSM violation".as_ptr() as *const u8;
    }
    if err_mask & AC_ERR_SYSTEM != 0 {
        return c"internal error".as_ptr() as *const u8;
    }
    if err_mask & AC_ERR_MEDIA != 0 {
        return c"media error".as_ptr() as *const u8;
    }
    if err_mask & AC_ERR_INVALID != 0 {
        return c"invalid argument".as_ptr() as *const u8;
    }
    if err_mask & AC_ERR_DEV != 0 {
        return c"device error".as_ptr() as *const u8;
    }
    if err_mask & AC_ERR_NCQ != 0 {
        return c"NCQ error".as_ptr() as *const u8;
    }
    if err_mask & AC_ERR_NODEV_HINT != 0 {
        return c"Polling detection error".as_ptr() as *const u8;
    }
    c"unknown error".as_ptr() as *const u8
}

/// atapi_eh_tur - perform ATAPI TEST_UNIT_READY
/// @dev: target ATAPI device
/// @r_sense_key: out parameter for sense_key
///
/// Perform ATAPI TEST_UNIT_READY.
///
/// LOCKING:
/// EH context (may sleep).
///
/// RETURNS:
/// 0 on success, AC_ERR_* mask on failure.
#[unsafe(no_mangle)]
extern "C" fn atapi_eh_tur(dev: *mut ata_device, r_sense_key: *mut u8) -> u32 {
    let mut cdb: __SlateAlign16<[u8; 16]> = __SlateAlign16([0u8; 16]);
    let mut tf: ata_taskfile = ata_taskfile::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tf) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut err_mask: u32 = 0;
    ata_tf_init(dev, core::ptr::addr_of_mut!(tf));
    tf.flags |= (ATA_TFLAG_ISADDR | ATA_TFLAG_DEVICE) as u64;
    tf.__slate_anon_14.command = ATA_CMD_PACKET as u8;
    tf.protocol = ATAPI_PROT_NODATA as u8;
    err_mask = unsafe {
        ata_exec_internal(
            dev,
            core::ptr::addr_of_mut!(tf),
            cdb.0.as_mut_ptr() as *const u8,
            DMA_NONE,
            core::ptr::null_mut::<()>(),
            0u32,
            0u32,
        )
    };
    if err_mask == AC_ERR_DEV {
        unsafe {
            *r_sense_key = ((tf.__slate_anon_8.error as i32) >> 4i32) as u8;
        }
    }
    err_mask
}

/// ata_eh_decide_disposition - Disposition a qc based on sense data
/// @qc: qc to examine
///
/// For a regular SCSI command, the SCSI completion callback (scsi_done())
/// will call scsi_complete(), which will call scsi_decide_disposition(),
/// which will call scsi_check_sense(). scsi_complete() finally calls
/// scsi_finish_command(). This is fine for SCSI, since any eventual sense
/// data is usually returned in the completion itself (without invoking SCSI
/// EH). However, for a QC, we always need to fetch the sense data
/// explicitly using SCSI EH.
///
/// A command that is completed via SCSI EH will instead be completed using
/// scsi_eh_flush_done_q(), which will call scsi_finish_command() directly
/// (without ever calling scsi_check_sense()).
///
/// For a command that went through SCSI EH, it is the responsibility of the
/// SCSI EH strategy handler to call scsi_decide_disposition(), see e.g. how
/// scsi_eh_get_sense() calls scsi_decide_disposition() for SCSI LLDDs that
/// do not get the sense data as part of the completion.
///
/// Thus, for QC commands that went via SCSI EH, we need to call
/// scsi_check_sense() ourselves, similar to how scsi_eh_get_sense() calls
/// scsi_decide_disposition(), which calls scsi_check_sense(), in order to
/// set the correct SCSI ML byte (if any).
///
/// LOCKING:
/// EH context.
///
/// RETURNS:
/// SUCCESS or FAILED or NEEDS_RETRY or ADD_TO_MLQUEUE
#[unsafe(no_mangle)]
extern "C" fn ata_eh_decide_disposition(qc: *mut ata_queued_cmd) -> u32 {
    unsafe { scsi_check_sense((*qc).scsicmd) }
}

/// ata_eh_request_sense - perform REQUEST_SENSE_DATA_EXT
/// @qc: qc to perform REQUEST_SENSE_SENSE_DATA_EXT to
///
/// Perform REQUEST_SENSE_DATA_EXT after the device reported CHECK
/// SENSE.  This function is an EH helper.
///
/// LOCKING:
/// Kernel thread context (may sleep).
///
/// RETURNS:
/// true if sense data could be fetched, false otherwise.
fn ata_eh_request_sense(qc: *mut ata_queued_cmd) -> bool {
    let cmd: *mut scsi_cmnd = unsafe { (*qc).scsicmd };
    let dev: *mut ata_device = unsafe { (*qc).dev };
    let mut tf: ata_taskfile = ata_taskfile::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tf) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut err_mask: u32 = 0;
    if ata_port_is_frozen(unsafe { (*qc).ap as *const ata_port }) {
        unsafe {
            printk!(
                c"\x014ata%u.%02u: sense data available but port frozen\n".as_ptr()
                    as *mut u8,
                (*(*(*dev).link).ap).print_id,
                ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno)
            );
        }
        return false;
    }
    if !ata_id_sense_reporting_enabled(
        unsafe { (*dev).__slate_anon_26.id.as_mut_ptr() as *const u16 },
    ) {
        unsafe {
            printk!(
                c"\x014ata%u.%02u: sense data reporting disabled\n".as_ptr() as *mut u8,
                (*(*(*(*qc).dev).link).ap).print_id,
                ((*(*(*qc).dev).link).pmp as u32).wrapping_add((*(*qc).dev).devno)
            );
        }
        return false;
    }
    ata_tf_init(dev, core::ptr::addr_of_mut!(tf));
    tf.flags |= (ATA_TFLAG_ISADDR | ATA_TFLAG_DEVICE) as u64;
    tf.flags |= (ATA_TFLAG_LBA | ATA_TFLAG_LBA48) as u64;
    tf.__slate_anon_14.command = ATA_CMD_REQ_SENSE_DATA as u8;
    tf.protocol = ATA_PROT_NODATA as u8;
    err_mask = unsafe {
        ata_exec_internal(
            dev,
            core::ptr::addr_of_mut!(tf),
            core::ptr::null::<u8>(),
            DMA_NONE,
            core::ptr::null_mut::<()>(),
            0u32,
            0u32,
        )
    };
    // Ignore err_mask; ATA_ERR might be set
    if (unsafe { tf.__slate_anon_14.status as i32 }) & ATA_SENSE != 0 {
        if unsafe { ata_scsi_sense_is_valid(tf.lbah, tf.lbam, tf.lbal) } {
            // Set sense without also setting scsicmd->result
            unsafe {
                scsi_build_sense_buffer(
                    ((*dev).flags & (ATA_DFLAG_D_SENSE as u64)) as i32,
                    (*cmd).sense_buffer,
                    tf.lbah,
                    tf.lbam,
                    tf.lbal,
                )
            };
            unsafe {
                (*qc).flags |= ATA_QCFLAG_SENSE_VALID as u64;
            }
            return true;
        }
    } else {
        unsafe {
            printk__5!(
                c"\x014ata%u.%02u: request sense failed stat %02x emask %x\n".as_ptr()
                    as *mut u8,
                (*(*(*dev).link).ap).print_id,
                ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno),
                tf.__slate_anon_14.status as i32,
                err_mask
            );
        }
    }
    false
}

/// atapi_eh_request_sense - perform ATAPI REQUEST_SENSE
/// @dev: device to perform REQUEST_SENSE to
/// @sense_buf: result sense data buffer (SCSI_SENSE_BUFFERSIZE bytes long)
/// @dfl_sense_key: default sense key to use
///
/// Perform ATAPI REQUEST_SENSE after the device reported CHECK
/// SENSE.  This function is EH helper.
///
/// LOCKING:
/// Kernel thread context (may sleep).
///
/// RETURNS:
/// 0 on success, AC_ERR_* mask on failure
#[unsafe(no_mangle)]
extern "C" fn atapi_eh_request_sense(
    dev: *mut ata_device,
    sense_buf: *mut u8,
    dfl_sense_key: u8,
) -> u32 {
    let mut cdb: __SlateAlign16<[u8; 16]> = __SlateAlign16(
        [
            REQUEST_SENSE as u8,
            0u8,
            0u8,
            0u8,
            SCSI_SENSE_BUFFERSIZE as u8,
            0u8,
            0u8,
            0u8,
            0u8,
            0u8,
            0u8,
            0u8,
            0u8,
            0u8,
            0u8,
            0u8,
        ],
    );
    let ap: *mut ata_port = unsafe { (*(*dev).link).ap };
    let mut tf: ata_taskfile = ata_taskfile::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tf) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    unsafe { memset(sense_buf as *mut (), 0i32, SCSI_SENSE_BUFFERSIZE as u64) };
    // initialize sense_buf with the error register,
    // for the case where they are -not- overwritten
    unsafe {
        *sense_buf.wrapping_offset(0 as isize) = 0x70;
        *sense_buf.wrapping_offset(2 as isize) = dfl_sense_key;
    }
    // some devices time out if garbage left in tf
    ata_tf_init(dev, core::ptr::addr_of_mut!(tf));
    tf.flags |= (ATA_TFLAG_ISADDR | ATA_TFLAG_DEVICE) as u64;
    tf.__slate_anon_14.command = ATA_CMD_PACKET as u8;
    // Do not use DMA if the connected device only supports PIO, even if the
    // port prefers PIO commands via DMA.
    //
    // Ideally, we should call atapi_check_dma() to check if it is safe for
    // the LLD to use DMA for REQUEST_SENSE, but we don't have a qc.
    // Since we can't check the command, perhaps we should only use pio?
    if (unsafe { (*ap).flags }) & (ATA_FLAG_PIO_DMA as u64) != 0
        && (unsafe { (*dev).flags }) & (ATA_DFLAG_PIO as u64) == 0 {
        tf.protocol = ATAPI_PROT_DMA as u8;
        tf.__slate_anon_8.feature = ((unsafe { tf.__slate_anon_8.feature as i32 })
            | ATAPI_PKT_DMA) as u8;
    } else {
        tf.protocol = ATAPI_PROT_PIO as u8;
        tf.lbam = SCSI_SENSE_BUFFERSIZE as u8;
        tf.lbah = 0;
    }
    unsafe {
        ata_exec_internal(
            dev,
            core::ptr::addr_of_mut!(tf),
            cdb.0.as_mut_ptr() as *const u8,
            DMA_FROM_DEVICE,
            sense_buf as *mut (),
            SCSI_SENSE_BUFFERSIZE as u32,
            0u32,
        )
    }
}

/// ata_eh_analyze_serror - analyze SError for a failed port
/// @link: ATA link to analyze SError for
///
/// Analyze SError if available and further determine cause of
/// failure.
///
/// LOCKING:
/// None.
fn ata_eh_analyze_serror(link: *mut ata_link) {
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*link).eh_context)
    };
    let serror: u32 = unsafe { (*ehc).i.serror };
    let mut err_mask: u32 = 0;
    let mut action: u32 = 0;
    let mut hotplug_mask: u32 = 0;
    if serror & ((SERR_PERSISTENT | SERR_DATA) as u32) != 0 {
        err_mask |= AC_ERR_ATA_BUS;
        action |= ATA_EH_RESET as u32;
    }
    if serror & (SERR_PROTOCOL as u32) != 0 {
        err_mask |= AC_ERR_HSM;
        action |= ATA_EH_RESET as u32;
    }
    if serror & (SERR_INTERNAL as u32) != 0 {
        err_mask |= AC_ERR_SYSTEM;
        action |= ATA_EH_RESET as u32;
    }
    // Determine whether a hotplug event has occurred.  Both
    // SError.N/X are considered hotplug events for enabled or
    // host links.  For disabled PMP links, only N bit is
    // considered as X bit is left at 1 for link plugging.
    if (unsafe { (*link).lpm_policy }) > ATA_LPM_MAX_POWER {
        hotplug_mask = 0;
    } else {
        if (unsafe { (*link).flags }) & (ATA_LFLAG_DISABLED as u32) == 0
            || ata_is_host_link(link as *const ata_link) {
            hotplug_mask = (SERR_PHYRDY_CHG | SERR_DEV_XCHG) as u32;
        } else {
            hotplug_mask = SERR_PHYRDY_CHG as u32;
        }
    } // hotplug doesn't work w/ LPM
    if serror & hotplug_mask != 0 {
        ata_ehi_hotplugged(unsafe { core::ptr::addr_of_mut!((*ehc).i) });
    }
    unsafe {
        (*ehc).i.err_mask |= err_mask;
        (*ehc).i.action |= action;
    }
}

/// ata_eh_analyze_tf - analyze taskfile of a failed qc
/// @qc: qc to analyze
///
/// Analyze taskfile of @qc and further determine cause of
/// failure.  This function also requests ATAPI sense data if
/// available.
///
/// LOCKING:
/// Kernel thread context (may sleep).
///
/// RETURNS:
/// Determined recovery action
fn ata_eh_analyze_tf(qc: *mut ata_queued_cmd) -> u32 {
    let tf: *const ata_taskfile = unsafe {
        core::ptr::addr_of_mut!((*qc).result_tf) as *const ata_taskfile
    };
    let mut tmp: u32 = 0;
    let mut action: u32 = 0;
    let mut stat: u8 = unsafe { (*tf).__slate_anon_14.status };
    let err: u8 = unsafe { (*tf).__slate_anon_8.error };
    if (stat as i32) & (ATA_BUSY | ATA_DRQ | ATA_DRDY) != ATA_DRDY {
        unsafe {
            (*qc).err_mask |= AC_ERR_HSM;
        }
        return ATA_EH_RESET as u32;
    }
    if (stat as i32) & (ATA_ERR | ATA_DF) != 0 {
        unsafe {
            (*qc).err_mask |= AC_ERR_DEV;
        }
        // Sense data reporting does not work if the
        // device fault bit is set.
        if (stat as i32) & ATA_DF != 0 {
            stat = ((stat as i32) & !ATA_SENSE) as u8;
        }
    } else {
        return 0;
    }
    match unsafe { (*(*qc).dev).class } {
        1 | 9 => {
            if (unsafe { (*qc).flags }) & (ATA_QCFLAG_SENSE_VALID as u64) == 0
                && (stat as i32) & ATA_SENSE != 0 && ata_eh_request_sense(qc) {
                set_status_byte(
                    unsafe { (*qc).scsicmd },
                    SAM_STAT_CHECK_CONDITION as u8,
                );
            }
            // Fetch the sense data explicitly if:
            // -It was a non-NCQ command that failed, or
            // -It was a NCQ command that failed, but the sense data
            //  was not included in the NCQ command error log
            //  (i.e. NCQ autosense is not supported by the device).
            if (err as i32) & ATA_ICRC != 0 {
                unsafe {
                    (*qc).err_mask |= AC_ERR_ATA_BUS;
                }
            }
            if (err as i32) & (ATA_UNC | ATA_AMNF) != 0 {
                unsafe {
                    (*qc).err_mask |= AC_ERR_MEDIA;
                }
            }
            if (err as i32) & ATA_IDNF != 0 {
                unsafe {
                    (*qc).err_mask |= AC_ERR_INVALID;
                }
            }
        }
        3 => {
            if !ata_port_is_frozen(unsafe { (*qc).ap as *const ata_port }) {
                tmp = unsafe {
                    atapi_eh_request_sense(
                        (*qc).dev,
                        (*(*qc).scsicmd).sense_buffer,
                        (((*qc).result_tf.__slate_anon_8.error as i32) >> 4i32) as u8,
                    )
                };
                if tmp == 0 {
                    unsafe {
                        (*qc).flags |= ATA_QCFLAG_SENSE_VALID as u64;
                    }
                } else {
                    unsafe {
                        (*qc).err_mask |= tmp;
                    }
                }
            }
        }
        _ => {}
    }
    if (unsafe { (*qc).flags }) & (ATA_QCFLAG_SENSE_VALID as u64) != 0 {
        let ret: u32 = ata_eh_decide_disposition(qc);
        // SUCCESS here means that the sense code could be
        // evaluated and should be passed to the upper layers
        // for correct evaluation.
        // FAILED means the sense code could not be interpreted
        // and the device would need to be reset.
        // NEEDS_RETRY and ADD_TO_MLQUEUE means that the
        // command would need to be retried.
        if ret == NEEDS_RETRY || ret == ADD_TO_MLQUEUE {
            unsafe {
                (*qc).flags |= ATA_QCFLAG_RETRY as u64;
                (*qc).err_mask |= AC_ERR_OTHER;
            }
        } else {
            if ret != SUCCESS {
                unsafe {
                    (*qc).err_mask |= AC_ERR_HSM;
                }
            }
        }
    }
    if (unsafe { (*qc).err_mask })
        & (((AC_ERR_HSM as i32) | (AC_ERR_TIMEOUT as i32) | (AC_ERR_ATA_BUS as i32))
            as u32) != 0 {
        action |= ATA_EH_RESET as u32;
    }
    action
}

fn ata_eh_categorize_error(eflags: u32, err_mask: u32, xfer_ok: *mut i32) -> i32 {
    let mut base: i32 = 0;
    if eflags & (ATA_EFLAG_DUBIOUS_XFER as u32) == 0 {
        unsafe {
            *xfer_ok = 1;
        }
    }
    if (unsafe { *xfer_ok }) == 0 {
        base = ATA_ECAT_DUBIOUS_NONE;
    }
    if err_mask & AC_ERR_ATA_BUS != 0 {
        return base.wrapping_add(ATA_ECAT_ATA_BUS);
    }
    if err_mask & AC_ERR_TIMEOUT != 0 {
        return base.wrapping_add(ATA_ECAT_TOUT_HSM);
    }
    if eflags & (ATA_EFLAG_IS_IO as u32) != 0 {
        if err_mask & AC_ERR_HSM != 0 {
            return base.wrapping_add(ATA_ECAT_TOUT_HSM);
        }
        if err_mask
            & (((AC_ERR_DEV as i32) | (AC_ERR_MEDIA as i32) | (AC_ERR_INVALID as i32))
                as u32) == AC_ERR_DEV {
            return base.wrapping_add(ATA_ECAT_UNK_DEV);
        }
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct speed_down_verdict_arg {
    since: u64,
    xfer_ok: i32,
    nr_errors: [i32; 8],
}

impl speed_down_verdict_arg {
    const ZERO: Self = Self {
        since: 0u64,
        xfer_ok: 0i32,
        nr_errors: [0i32; 8],
    };
}

#[unsafe(link_section = ".text.slate_distinct.libata_eh.speed_down_verdict_cb")]
extern "C" fn speed_down_verdict_cb(
    ent: *mut ata_ering_entry,
    void_arg: *mut (),
) -> i32 {
    let arg: *mut speed_down_verdict_arg = void_arg as *mut speed_down_verdict_arg;
    let mut cat: i32 = 0;
    if (unsafe { (*ent).eflags }) & (ATA_EFLAG_OLD_ER as u32) != 0
        || unsafe { (*ent).timestamp < (*arg).since } {
        return -1;
    }
    cat = unsafe {
        ata_eh_categorize_error(
            (*ent).eflags,
            (*ent).err_mask,
            core::ptr::addr_of_mut!((*arg).xfer_ok),
        )
    };
    unsafe {
        *(*arg).nr_errors.as_mut_ptr().wrapping_offset(cat as isize) = (*(*arg).nr_errors
                .as_mut_ptr()
                .wrapping_offset(cat as isize))
            .wrapping_add(1);
    }
    0
}

// ata_eh_speed_down_verdict - Determine speed down verdict
// @dev: Device of interest
//
// This function examines error ring of @dev and determines
// whether NCQ needs to be turned off, transfer speed should be
// stepped down, or falling back to PIO is necessary.
//
// ECAT_ATA_BUS	: ATA_BUS error for any command
//
// ECAT_TOUT_HSM	: TIMEOUT for any command or HSM violation for
// 		  IO commands
//
// ECAT_UNK_DEV	: Unknown DEV error for IO commands
//
// ECAT_DUBIOUS_*	: Identical to above three but occurred while
// 		  data transfer hasn't been verified.
//
// Verdicts are
//
// NCQ_OFF		: Turn off NCQ.
//
// SPEED_DOWN	: Speed down transfer speed but don't fall back
// 		  to PIO.
//
// FALLBACK_TO_PIO	: Fall back to PIO.
//
// Even if multiple verdicts are returned, only one action is
// taken per error.  An action triggered by non-DUBIOUS errors
// clears ering, while one triggered by DUBIOUS_* errors doesn't.
// This is to expedite speed down decisions right after device is
// initially configured.
//
// The following are speed down rules.  #1 and #2 deal with
// DUBIOUS errors.
//
// 1. If more than one DUBIOUS_ATA_BUS or DUBIOUS_TOUT_HSM errors
//    occurred during last 5 mins, SPEED_DOWN and FALLBACK_TO_PIO.
//
// 2. If more than one DUBIOUS_TOUT_HSM or DUBIOUS_UNK_DEV errors
//    occurred during last 5 mins, NCQ_OFF.
//
// 3. If more than 8 ATA_BUS, TOUT_HSM or UNK_DEV errors
//    occurred during last 5 mins, FALLBACK_TO_PIO
//
// 4. If more than 3 TOUT_HSM or UNK_DEV errors occurred
//    during last 10 mins, NCQ_OFF.
//
// 5. If more than 3 ATA_BUS or TOUT_HSM errors, or more than 6
//    UNK_DEV errors occurred during last 10 mins, SPEED_DOWN.
//
// LOCKING:
// Inherited from caller.
//
// RETURNS:
// OR of ATA_EH_SPDN_* flags.
fn ata_eh_speed_down_verdict(dev: *mut ata_device) -> u32 {
    let j5mins: u64 = 5u64.wrapping_mul(60u64).wrapping_mul(HZ as u64);
    let j10mins: u64 = 10u64.wrapping_mul(60u64).wrapping_mul(HZ as u64);
    let j64: u64 = get_jiffies_64();
    let mut arg: speed_down_verdict_arg = speed_down_verdict_arg::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(arg) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 48usize) };
    }
    let mut verdict: u32 = 0;
    // scan past 5 mins of error history
    unsafe {
        memset(
            core::ptr::addr_of_mut!(arg) as *mut (),
            0i32,
            core::mem::size_of::<speed_down_verdict_arg>() as u64,
        )
    };
    let mut __v0: u64;
    let __UNIQUE_ID_x__876: u64 = j64;
    let __UNIQUE_ID_y__877: u64 = j5mins;
    if __types_ok__3!(__UNIQUE_ID_x__876, __UNIQUE_ID_y__877) == 0 {
        unsafe { __compiletime_assert_878() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_x__876 < __UNIQUE_ID_y__877 {
        __UNIQUE_ID_x__876
    } else {
        __UNIQUE_ID_y__877
    };
    arg.since = j64.wrapping_sub(__v0);
    ata_ering_map(
        unsafe { core::ptr::addr_of_mut!((*dev).ering) },
        Some(speed_down_verdict_cb),
        core::ptr::addr_of_mut!(arg) as *mut (),
    );
    if arg.nr_errors[5].wrapping_add(arg.nr_errors[6]) > 1 {
        verdict |= (ATA_EH_SPDN_SPEED_DOWN | ATA_EH_SPDN_FALLBACK_TO_PIO
            | ATA_EH_SPDN_KEEP_ERRORS) as u32;
    }
    if arg.nr_errors[6].wrapping_add(arg.nr_errors[7]) > 1 {
        verdict |= (ATA_EH_SPDN_NCQ_OFF | ATA_EH_SPDN_KEEP_ERRORS) as u32;
    }
    if arg.nr_errors[1].wrapping_add(arg.nr_errors[2]).wrapping_add(arg.nr_errors[3])
        > 6 {
        verdict |= ATA_EH_SPDN_FALLBACK_TO_PIO as u32;
    }
    // scan past 10 mins of error history
    unsafe {
        memset(
            core::ptr::addr_of_mut!(arg) as *mut (),
            0i32,
            core::mem::size_of::<speed_down_verdict_arg>() as u64,
        )
    };
    let mut __v1: u64;
    let __UNIQUE_ID_x__879: u64 = j64;
    let __UNIQUE_ID_y__880: u64 = j10mins;
    if __types_ok__3!(__UNIQUE_ID_x__879, __UNIQUE_ID_y__880) == 0 {
        unsafe { __compiletime_assert_881() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = if __UNIQUE_ID_x__879 < __UNIQUE_ID_y__880 {
        __UNIQUE_ID_x__879
    } else {
        __UNIQUE_ID_y__880
    };
    arg.since = j64.wrapping_sub(__v1);
    ata_ering_map(
        unsafe { core::ptr::addr_of_mut!((*dev).ering) },
        Some(speed_down_verdict_cb),
        core::ptr::addr_of_mut!(arg) as *mut (),
    );
    if arg.nr_errors[2].wrapping_add(arg.nr_errors[3]) > 3 {
        verdict |= ATA_EH_SPDN_NCQ_OFF as u32;
    }
    if arg.nr_errors[1].wrapping_add(arg.nr_errors[2]) > 3 || arg.nr_errors[3] > 6 {
        verdict |= ATA_EH_SPDN_SPEED_DOWN as u32;
    }
    verdict
}

/// ata_eh_speed_down - record error and speed down if necessary
/// @dev: Failed device
/// @eflags: mask of ATA_EFLAG_* flags
/// @err_mask: err_mask of the error
///
/// Record error and examine error history to determine whether
/// adjusting transmission speed is necessary.  It also sets
/// transmission limits appropriately if such adjustment is
/// necessary.
///
/// LOCKING:
/// Kernel thread context (may sleep).
///
/// RETURNS:
/// Determined recovery action.
fn ata_eh_speed_down(dev: *mut ata_device, eflags: u32, err_mask: u32) -> u32 {
    let link: *mut ata_link = unsafe { ata_dev_phys_link(dev) };
    let mut xfer_ok: i32 = 0;
    let mut verdict: u32 = 0;
    let mut action: u32 = 0;
    // don't bother if Cat-0 error
    if ata_eh_categorize_error(eflags, err_mask, core::ptr::addr_of_mut!(xfer_ok)) == 0 {
        return 0;
    }
    // record error and determine whether speed down is necessary
    ata_ering_record(unsafe { core::ptr::addr_of_mut!((*dev).ering) }, eflags, err_mask);
    verdict = ata_eh_speed_down_verdict(dev);
    // turn off NCQ?
    '__slate_break_0: {
        if verdict & (ATA_EH_SPDN_NCQ_OFF as u32) != 0 && ata_ncq_enabled(dev) {
            unsafe {
                (*dev).flags |= ATA_DFLAG_NCQ_OFF as u64;
                printk!(
                    c"\x014ata%u.%02u: NCQ disabled due to excessive errors\n".as_ptr()
                        as *mut u8,
                    (*(*(*dev).link).ap).print_id,
                    ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno)
                );
            }
        } else {
            // speed down?
            if verdict & (ATA_EH_SPDN_SPEED_DOWN as u32) != 0 {
                // speed down SATA link speed if possible
                if (unsafe { sata_down_spd_limit(link, 0u32) }) == 0 {
                    action |= ATA_EH_RESET as u32;
                    break '__slate_break_0;
                }
                // lower transfer mode
                if (unsafe { (*dev).spdn_cnt }) < 2 {
                    let sel: i32 = if (unsafe { (*dev).xfer_shift })
                        != (ATA_SHIFT_PIO as u32) {
                        dma_dnxfer_sel[unsafe { (*dev).spdn_cnt as usize }]
                    } else {
                        pio_dnxfer_sel[unsafe { (*dev).spdn_cnt as usize }]
                    };
                    unsafe {
                        (*dev).spdn_cnt = (*dev).spdn_cnt.wrapping_add(1);
                    }
                    if (unsafe { ata_down_xfermask_limit(dev, sel as u32) }) == 0 {
                        action |= ATA_EH_RESET as u32;
                        break '__slate_break_0;
                    }
                }
            }
            // Fall back to PIO?  Slowing down to PIO is meaningless for
            // SATA ATA devices.  Consider it only for PATA and SATAPI.
            if verdict & (ATA_EH_SPDN_FALLBACK_TO_PIO as u32) != 0
                && (unsafe { (*dev).spdn_cnt }) >= 2
                && ((unsafe { (*(*link).ap).cbl }) != (ATA_CBL_SATA as u32)
                    || (unsafe { (*dev).class }) == (ATA_DEV_ATAPI as u32))
                && (unsafe { (*dev).xfer_shift }) != (ATA_SHIFT_PIO as u32) {
                if (unsafe { ata_down_xfermask_limit(dev, ATA_DNXFER_FORCE_PIO as u32) })
                    == 0 {
                    unsafe {
                        (*dev).spdn_cnt = 0;
                    }
                    action |= ATA_EH_RESET as u32;
                    break '__slate_break_0;
                }
            }
            return 0;
        }
    }
    if verdict & (ATA_EH_SPDN_KEEP_ERRORS as u32) == 0 {
        ata_ering_clear(unsafe { core::ptr::addr_of_mut!((*dev).ering) });
    } // device has been slowed down, blow error history
    action
}

static dma_dnxfer_sel: [i32; 2] = [ATA_DNXFER_DMA, ATA_DNXFER_40C];

static pio_dnxfer_sel: [i32; 2] = [ATA_DNXFER_PIO, ATA_DNXFER_FORCE_PIO0];

/// ata_eh_worth_retry - analyze error and decide whether to retry
/// @qc: qc to possibly retry
///
/// Look at the cause of the error and decide if a retry
/// might be useful or not.  We don't want to retry media errors
/// because the drive itself has probably already taken 10-30 seconds
/// doing its own internal retries before reporting the failure.
fn ata_eh_worth_retry(qc: *mut ata_queued_cmd) -> i32 {
    if (unsafe { (*qc).err_mask }) & AC_ERR_MEDIA != 0 {
        return 0;
    } // don't retry media errors
    if (unsafe { (*qc).flags }) & (ATA_QCFLAG_IO as u64) != 0 {
        return 1;
    } // otherwise retry anything from fs stack
    if (unsafe { (*qc).err_mask }) & AC_ERR_INVALID != 0 {
        return 0;
    } // don't retry these
    return ((unsafe { (*qc).err_mask }) != AC_ERR_DEV) as i32; // retry if not dev error
}

/// ata_eh_quiet - check if we need to be quiet about a command error
/// @qc: qc to check
///
/// Look at the qc flags anbd its scsi command request flags to determine
/// if we need to be quiet about the command failure.
fn ata_eh_quiet(qc: *mut ata_queued_cmd) -> bool {
    if !::slate_support::opaque_is_null(unsafe { (*qc).scsicmd })
        && (unsafe { (*scsi_cmd_to_rq((*qc).scsicmd)).rq_flags }) & RQF_QUIET!() != 0 {
        unsafe {
            (*qc).flags |= ATA_QCFLAG_QUIET as u64;
        }
    }
    (unsafe { (*qc).flags }) & (ATA_QCFLAG_QUIET as u64) != 0
}

fn ata_eh_get_non_ncq_success_sense(link: *mut ata_link) -> i32 {
    let ap: *mut ata_port = unsafe { (*link).ap };
    let mut qc: *mut ata_queued_cmd = core::ptr::null_mut();
    qc = __ata_qc_from_tag(ap, unsafe { (*link).active_tag });
    if ::slate_support::opaque_is_null(qc) {
        return EIO.wrapping_neg();
    }
    if (unsafe { (*qc).flags }) & (ATA_QCFLAG_EH as u64) == 0
        || (unsafe { (*qc).flags }) & (ATA_QCFLAG_EH_SUCCESS_CMD as u64) == 0
        || (unsafe { (*qc).err_mask }) != 0 {
        return EIO.wrapping_neg();
    }
    if !ata_eh_request_sense(qc) {
        return EIO.wrapping_neg();
    }
    // No point in checking the return value, since the command has already
    // completed successfully.
    ata_eh_decide_disposition(qc);
    0
}

fn ata_eh_get_success_sense(link: *mut ata_link) {
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*link).eh_context)
    };
    let dev: *mut ata_device = unsafe { (*link).device.as_mut_ptr() };
    let ap: *mut ata_port = unsafe { (*link).ap };
    let mut qc: *mut ata_queued_cmd = core::ptr::null_mut();
    let mut tag: i32 = 0;
    let mut ret: i32 = 0;
    if (unsafe {
        *(*ehc).i.dev_action.as_mut_ptr().wrapping_offset((*dev).devno as isize)
    }) & (ATA_EH_GET_SUCCESS_SENSE as u32) == 0 {
        return;
    }
    // if frozen, we can't do much
    if ata_port_is_frozen(ap as *const ata_port) {
        unsafe {
            printk!(
                c"\x014ata%u.%02u: successful sense data available but port frozen\n"
                    .as_ptr() as *mut u8,
                (*(*(*dev).link).ap).print_id,
                ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno)
            );
        }
    } else {
        // If the link has sactive set, then we have outstanding NCQ commands
        // and have to read the Successful NCQ Commands log to get the sense
        // data. Otherwise, we are dealing with a non-NCQ command and use
        // request sense ext command to retrieve the sense data.
        if (unsafe { (*link).sactive }) != 0 {
            ret = unsafe { ata_eh_get_ncq_success_sense(link) };
        } else {
            ret = ata_eh_get_non_ncq_success_sense(link);
        }
        if ret == 0 {
            ata_eh_done(link, dev, ATA_EH_GET_SUCCESS_SENSE as u32);
            return;
        }
    }
    tag = 0;
    while tag < ATA_MAX_QUEUE
        && {
            let mut __v2: i32;
            qc = __ata_qc_from_tag(ap, tag as u32);
            __v2 = 1i32;
            __v2 != 0
        } {
        if !((unsafe { (*qc).flags }) & (ATA_QCFLAG_EH as u64) == 0
            || (unsafe { (*qc).flags }) & (ATA_QCFLAG_EH_SUCCESS_CMD as u64) == 0
            || (unsafe { (*qc).err_mask }) != 0
            || (unsafe { ata_dev_phys_link((*qc).dev) }) != link) {
            // We managed to get sense for this success command, skip.
            if (unsafe { (*qc).flags }) & (ATA_QCFLAG_SENSE_VALID as u64) == 0 {
                // This success command did not have any sense data, skip.
                if (unsafe { (*qc).result_tf.__slate_anon_14.status as i32 }) & ATA_SENSE
                    != 0 {
                    // This success command had sense data, but we failed to get.
                    unsafe {
                        ata_scsi_set_sense(
                            dev,
                            (*qc).scsicmd,
                            ABORTED_COMMAND as u8,
                            0u8,
                            0u8,
                        )
                    };
                    unsafe {
                        (*qc).flags |= ATA_QCFLAG_SENSE_VALID as u64;
                    }
                }
            }
        }
        tag = tag.wrapping_add(1);
    }
    // If we failed to get sense data for a successful command that ought to
    // have sense data, we cannot simply return BLK_STS_OK to user space.
    // This is because we can't know if the sense data that we couldn't get
    // was actually "DATA CURRENTLY UNAVAILABLE". Reporting such a command
    // as success to user space would result in a silent data corruption.
    // Thus, add a bogus ABORTED_COMMAND sense data to such commands, such
    // that SCSI will report these commands as BLK_STS_IOERR to user space.
    ata_eh_done(link, dev, ATA_EH_GET_SUCCESS_SENSE as u32);
}

/// Check if a link is established. This is a relaxed version of
/// ata_phys_link_online() which accounts for the fact that this is potentially
/// called after changing the link power management policy, which may not be
/// reflected immediately in the SStatus register (e.g., we may still be seeing
/// the PHY in partial, slumber or devsleep Partial power management state.
/// So check that:
/// - A device is still present, that is, DET is 1h (Device presence detected
///   but Phy communication not established) or 3h (Device presence detected and
///   Phy communication established)
/// - Communication is established, that is, IPM is not 0h, indicating that PHY
///   is online or in a low power state.
fn ata_eh_link_established(link: *mut ata_link) -> bool {
    let mut sstatus: u32 = 0;
    let mut det: u8 = 0;
    let mut ipm: u8 = 0;
    // For old IDE/PATA adapters that do not have a valid scr_read method,
    // or if reading the SStatus register fails, assume that the device is
    // present. Device probe will determine if that is really the case.
    if (unsafe { sata_scr_read(link, SCR_STATUS, core::ptr::addr_of_mut!(sstatus)) })
        != 0 {
        return true;
    }
    det = (sstatus & 0x0f) as u8;
    ipm = (sstatus >> 8i32 & 0x0f) as u8;
    (det as i32) & 0x01 != 0 && ipm != 0
}

/// ata_eh_link_set_lpm - configure SATA interface power management
/// @link: link to configure
/// @policy: the link power management policy
/// @r_failed_dev: out parameter for failed device
///
/// Enable SATA Interface power management.  This will enable
/// Device Interface Power Management (DIPM) for min_power and
/// medium_power_with_dipm policies, and then call driver specific
/// callbacks for enabling Host Initiated Power management.
///
/// LOCKING:
/// EH context.
///
/// RETURNS:
/// 0 on success, -errno on failure.
fn ata_eh_link_set_lpm(
    link: *mut ata_link,
    policy: u32,
    r_failed_dev: *mut *mut ata_device,
) -> i32 {
    let ap: *mut ata_port = if ata_is_host_link(link as *const ata_link) {
        unsafe { (*link).ap }
    } else {
        core::ptr::null_mut::<ata_port>()
    };
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*link).eh_context)
    };
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut link_dev: *mut ata_device = core::ptr::null_mut::<ata_device>();
    let mut lpm_dev: *mut ata_device = core::ptr::null_mut::<ata_device>();
    let old_policy: u32 = unsafe { (*link).lpm_policy };
    let host_has_dipm: bool = (unsafe { (*(*link).ap).flags })
        & (ATA_FLAG_NO_DIPM as u64) == 0;
    let mut hints: u32 = ((ATA_LPM_EMPTY as i32) | (ATA_LPM_HIPM as i32)) as u32;
    let mut err_mask: u32 = 0;
    let mut rc: i32 = 0;
    // if the link or host doesn't do LPM, noop
    if IS_ENABLED__2!() == 0
        || (unsafe { (*link).flags }) & (ATA_LFLAG_NO_LPM as u32) != 0
        || !::slate_support::opaque_is_null(ap)
            && (unsafe { (*(*ap).ops).set_lpm }) == None {
        return 0;
    }
    // This function currently assumes that it will never be supplied policy
    // ATA_LPM_UNKNOWN.
    let mut __v0: i64;
    let __ret_warn_on: i32 = (policy == ATA_LPM_UNKNOWN) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "882: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 882b - ., 3; .popsection\n# {0}",
                const 882i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_ata_eh_link_set_lpm_1,
                sym __slate_asm_string_ata_eh_link_set_lpm_2,
                const 2174i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "883: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 883b - ., 4; .popsection\n# {0}",
                const 883i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return 0;
    }
    if sata_pmp_attached(unsafe { (*link).ap })
        || !::slate_support::opaque_is_null(unsafe { (*(*link).ap).slave_link }) {
        unsafe {
            no_printk!(
                c"\x017ata%u.%02u: Set LPM policy: %d -> %d\n".as_ptr() as *mut u8,
                (*(*link).ap).print_id,
                (*link).pmp,
                old_policy,
                policy
            );
        }
    } else {
        unsafe {
            no_printk!(
                c"\x017ata%u: Set LPM policy: %d -> %d\n".as_ptr() as *mut u8,
                (*(*link).ap).print_id,
                old_policy,
                policy
            );
        }
    }
    // DIPM is enabled only for ATA_LPM_MIN_POWER,
    // ATA_LPM_MIN_POWER_WITH_PARTIAL, and ATA_LPM_MED_POWER_WITH_DIPM, as
    // some devices misbehave when the host NACKs transition to SLUMBER.
    '__slate_break_5: {
        dev = unsafe {
            ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ENABLED)
        };
        while !::slate_support::opaque_is_null(dev) {
            let dev_has_hipm: bool = ata_id_has_hipm(
                unsafe { (*dev).__slate_anon_26.id.as_mut_ptr() as *const u16 },
            );
            let dev_has_dipm: bool = unsafe {
                ata_id_has_dipm!((*dev).__slate_anon_26.id)
            };
            // find the first enabled and LPM enabled devices
            if ::slate_support::opaque_is_null(link_dev) {
                link_dev = dev;
            }
            if ::slate_support::opaque_is_null(lpm_dev)
                && (dev_has_hipm || dev_has_dipm && host_has_dipm) {
                lpm_dev = dev;
            }
            hints &= !(ATA_LPM_EMPTY as i32) as u32;
            if !dev_has_hipm {
                hints &= !(ATA_LPM_HIPM as i32) as u32;
            }
            // disable DIPM before changing link config
            if dev_has_dipm {
                err_mask = unsafe {
                    ata_dev_set_feature(
                        dev,
                        SETFEATURES_SATA_DISABLE as u8,
                        SATA_DIPM as u8,
                    )
                };
                if err_mask != 0 && err_mask != AC_ERR_DEV {
                    unsafe {
                        printk__4!(
                            c"\x014ata%u.%02u: failed to disable DIPM, Emask 0x%x\n"
                                .as_ptr() as *mut u8,
                            (*(*(*dev).link).ap).print_id,
                            ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno),
                            err_mask
                        );
                    }
                    rc = EIO.wrapping_neg();
                    break '__slate_break_5;
                }
            }
            dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ENABLED) };
        }
        if !::slate_support::opaque_is_null(ap) {
            rc = unsafe { (*(*ap).ops).set_lpm.unwrap()(link, policy, hints) };
            if rc == 0 && !::slate_support::opaque_is_null(unsafe { (*ap).slave_link }) {
                rc = unsafe {
                    (*(*ap).ops).set_lpm.unwrap()((*ap).slave_link, policy, hints)
                };
            }
        } else {
            rc = unsafe { sata_pmp_set_lpm(link, policy, hints) };
        }
        // Attribute link config failure to the first (LPM) enabled
        // device on the link.
        if rc != 0 {
            if rc == EOPNOTSUPP.wrapping_neg() {
                unsafe {
                    (*link).flags |= ATA_LFLAG_NO_LPM as u32;
                }
                return 0;
            }
            dev = if !::slate_support::opaque_is_null(lpm_dev) {
                lpm_dev
            } else {
                link_dev
            };
        } else {
            // Low level driver acked the transition.  Issue DIPM command
            // with the new policy set.
            unsafe {
                (*link).lpm_policy = policy;
            }
            if !::slate_support::opaque_is_null(ap)
                && !::slate_support::opaque_is_null(unsafe { (*ap).slave_link }) {
                unsafe {
                    (*(*ap).slave_link).lpm_policy = policy;
                }
            }
            // Host config updated, enable DIPM if transitioning to
            // ATA_LPM_MIN_POWER, ATA_LPM_MIN_POWER_WITH_PARTIAL, or
            // ATA_LPM_MED_POWER_WITH_DIPM.
            dev = unsafe {
                ata_dev_next(
                    core::ptr::null_mut::<ata_device>(),
                    link,
                    ATA_DITER_ENABLED,
                )
            };
            while !::slate_support::opaque_is_null(dev) {
                let dev_has_dipm: bool = unsafe {
                    ata_id_has_dipm!((*dev).__slate_anon_26.id)
                };
                if policy >= ATA_LPM_MED_POWER_WITH_DIPM && host_has_dipm
                    && dev_has_dipm {
                    err_mask = unsafe {
                        ata_dev_set_feature(
                            dev,
                            SETFEATURES_SATA_ENABLE as u8,
                            SATA_DIPM as u8,
                        )
                    };
                    if err_mask != 0 && err_mask != AC_ERR_DEV {
                        unsafe {
                            printk__4!(
                                c"\x014ata%u.%02u: failed to enable DIPM, Emask 0x%x\n"
                                    .as_ptr() as *mut u8,
                                (*(*(*dev).link).ap).print_id,
                                ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno),
                                err_mask
                            );
                        }
                        rc = EIO.wrapping_neg();
                        break '__slate_break_5;
                    }
                }
                dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ENABLED) };
            }
            unsafe {
                (*link).last_lpm_change = core::ptr::read_volatile(
                    core::ptr::addr_of!(jiffies),
                );
                (*link).flags |= ATA_LFLAG_CHANGED as u32;
            }
            return 0;
        }
    }
    unsafe {
        (*link).lpm_policy = old_policy;
    } // restore the old policy
    if !::slate_support::opaque_is_null(ap)
        && !::slate_support::opaque_is_null(unsafe { (*ap).slave_link }) {
        unsafe {
            (*(*ap).slave_link).lpm_policy = old_policy;
        }
    }
    // if no device or only one more chance is left, disable LPM
    if ::slate_support::opaque_is_null(dev)
        || (unsafe { *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize) })
            <= 2 {
        if sata_pmp_attached(unsafe { (*link).ap })
            || !::slate_support::opaque_is_null(unsafe { (*(*link).ap).slave_link }) {
            unsafe {
                printk!(
                    c"\x014ata%u.%02u: disabling LPM on the link\n".as_ptr() as *mut u8,
                    (*(*link).ap).print_id,
                    (*link).pmp
                );
            }
        } else {
            unsafe {
                printk__3!(
                    c"\x014ata%u: disabling LPM on the link\n".as_ptr() as *mut u8,
                    (*(*link).ap).print_id
                );
            }
        }
        unsafe {
            (*link).flags |= ATA_LFLAG_NO_LPM as u32;
        }
    }
    if !::slate_support::opaque_is_null(r_failed_dev) {
        unsafe {
            *r_failed_dev = dev;
        }
    }
    rc
}

/// ata_eh_link_autopsy - analyze error and determine recovery action
/// @link: host link to perform autopsy on
///
/// Analyze why @link failed and determine which recovery actions
/// are needed.  This function also sets more detailed AC_ERR_*
/// values and fills sense data for ATAPI CHECK SENSE.
///
/// LOCKING:
/// Kernel thread context (may sleep).
fn ata_eh_link_autopsy(link: *mut ata_link) {
    let ap: *mut ata_port = unsafe { (*link).ap };
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*link).eh_context)
    };
    let mut qc: *mut ata_queued_cmd = core::ptr::null_mut();
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut all_err_mask: u32 = 0;
    let mut eflags: u32 = 0;
    let mut tag: i32 = 0;
    let mut nr_failed: i32 = 0;
    let mut nr_quiet: i32 = 0;
    let mut serror: u32 = 0;
    let mut rc: i32 = 0;
    if (unsafe { (*ehc).i.flags }) & (ATA_EHI_NO_AUTOPSY as u32) != 0 {
        return;
    }
    // obtain and analyze SError
    rc = unsafe { sata_scr_read(link, SCR_ERROR, core::ptr::addr_of_mut!(serror)) };
    if rc == 0 {
        unsafe {
            (*ehc).i.serror |= serror;
        }
        ata_eh_analyze_serror(link);
    } else {
        if rc != EOPNOTSUPP.wrapping_neg() {
            // SError read failed, force reset and probing
            unsafe {
                (*ehc).i.probe_mask |= ATA_ALL_DEVICES as u32;
                (*ehc).i.action |= ATA_EH_RESET as u32;
                (*ehc).i.err_mask |= AC_ERR_OTHER;
            }
        }
    }
    // analyze NCQ failure
    unsafe { ata_eh_analyze_ncq_error(link) };
    // Check if this was a successful command that simply needs sense data.
    // Since the sense data is not part of the completion, we need to fetch
    // it using an additional command. Since this can't be done from irq
    // context, the sense data for successful commands are fetched by EH.
    ata_eh_get_success_sense(link);
    // any real error trumps AC_ERR_OTHER
    if (unsafe { (*ehc).i.err_mask }) & (!(AC_ERR_OTHER as i32) as u32) != 0 {
        unsafe {
            (*ehc).i.err_mask &= !(AC_ERR_OTHER as i32) as u32;
        }
    }
    all_err_mask |= unsafe { (*ehc).i.err_mask };
    tag = 0;
    while tag < ATA_MAX_QUEUE
        && {
            let mut __v2: i32;
            qc = __ata_qc_from_tag(ap, tag as u32);
            __v2 = 1i32;
            __v2 != 0
        } {
        if !((unsafe { (*qc).flags }) & (ATA_QCFLAG_EH as u64) == 0
            || (unsafe { (*qc).flags }) & (ATA_QCFLAG_RETRY as u64) != 0
            || (unsafe { (*qc).flags }) & (ATA_QCFLAG_EH_SUCCESS_CMD as u64) != 0
            || (unsafe { ata_dev_phys_link((*qc).dev) }) != link) {
            // inherit upper level err_mask
            unsafe {
                (*qc).err_mask |= (*ehc).i.err_mask;
            }
            // analyze TF
            let __v1: u32 = ata_eh_analyze_tf(qc);
            unsafe {
                (*ehc).i.action |= __v1;
            }
            // DEV errors are probably spurious in case of ATA_BUS error
            if (unsafe { (*qc).err_mask }) & AC_ERR_ATA_BUS != 0 {
                unsafe {
                    (*qc).err_mask &= !((AC_ERR_DEV as i32) | (AC_ERR_MEDIA as i32)
                        | (AC_ERR_INVALID as i32)) as u32;
                }
            }
            // any real error trumps unknown error
            if (unsafe { (*qc).err_mask }) & (!(AC_ERR_OTHER as i32) as u32) != 0 {
                unsafe {
                    (*qc).err_mask &= !(AC_ERR_OTHER as i32) as u32;
                }
            }
            // SENSE_VALID trumps dev/unknown error and revalidation. Upper
            // layers will determine whether the command is worth retrying
            // based on the sense data and device class/type. Otherwise,
            // determine directly if the command is worth retrying using its
            // error mask and flags.
            if (unsafe { (*qc).flags }) & (ATA_QCFLAG_SENSE_VALID as u64) != 0 {
                unsafe {
                    (*qc).err_mask &= !((AC_ERR_DEV as i32) | (AC_ERR_OTHER as i32))
                        as u32;
                }
            } else {
                if ata_eh_worth_retry(qc) != 0 {
                    unsafe {
                        (*qc).flags |= ATA_QCFLAG_RETRY as u64;
                    }
                }
            }
            // accumulate error info
            unsafe {
                (*ehc).i.dev = (*qc).dev;
            }
            all_err_mask |= unsafe { (*qc).err_mask };
            if (unsafe { (*qc).flags }) & (ATA_QCFLAG_IO as u64) != 0 {
                eflags |= ATA_EFLAG_IS_IO as u32;
            }
            trace_ata_eh_link_autopsy_qc(qc);
            // Count quiet errors
            if ata_eh_quiet(qc) {
                nr_quiet = nr_quiet.wrapping_add(1);
            }
            nr_failed = nr_failed.wrapping_add(1);
        }
        tag = tag.wrapping_add(1);
    }
    // If all failed commands requested silence, then be quiet
    if nr_quiet == nr_failed {
        unsafe {
            (*ehc).i.flags |= ATA_EHI_QUIET as u32;
        }
    }
    // enforce default EH actions
    if ata_port_is_frozen(ap as *const ata_port)
        || all_err_mask & (((AC_ERR_HSM as i32) | (AC_ERR_TIMEOUT as i32)) as u32) != 0 {
        unsafe {
            (*ehc).i.action |= ATA_EH_RESET as u32;
        }
    } else {
        if eflags & (ATA_EFLAG_IS_IO as u32) != 0 && all_err_mask != 0
            || eflags & (ATA_EFLAG_IS_IO as u32) == 0
                && all_err_mask & (!(AC_ERR_DEV as i32) as u32) != 0 {
            unsafe {
                (*ehc).i.action |= ATA_EH_REVALIDATE as u32;
            }
        }
    }
    // If we have offending qcs and the associated failed device,
    // perform per-dev EH action only on the offending device.
    if !::slate_support::opaque_is_null(unsafe { (*ehc).i.dev }) {
        unsafe {
            *(*ehc).i.dev_action
                .as_mut_ptr()
                .wrapping_offset((*(*ehc).i.dev).devno as isize) |= (*ehc).i.action
                & (ATA_EH_PERDEV_MASK as u32);
            (*ehc).i.action &= !ATA_EH_PERDEV_MASK as u32;
        }
    }
    // propagate timeout to host link
    if all_err_mask & AC_ERR_TIMEOUT != 0 && !ata_is_host_link(link as *const ata_link) {
        unsafe {
            (*ap).link.eh_context.i.err_mask |= AC_ERR_TIMEOUT;
        }
    }
    // record error and consider speeding down
    dev = unsafe { (*ehc).i.dev };
    if ::slate_support::opaque_is_null(dev)
        && (ata_link_max_devices(link as *const ata_link) == 1
            && ata_dev_enabled(
                unsafe { (*link).device.as_mut_ptr() as *const ata_device },
            ) != 0) {
        dev = unsafe { (*link).device.as_mut_ptr() };
    }
    if !::slate_support::opaque_is_null(dev) {
        if (unsafe { (*dev).flags }) & (ATA_DFLAG_DUBIOUS_XFER as u64) != 0 {
            eflags |= ATA_EFLAG_DUBIOUS_XFER as u32;
        }
        let __v3: u32 = ata_eh_speed_down(dev, eflags, all_err_mask);
        unsafe {
            (*ehc).i.action |= __v3;
        }
        trace_ata_eh_link_autopsy(dev, unsafe { (*ehc).i.action }, all_err_mask);
    }
}

/// ata_eh_autopsy - analyze error and determine recovery action
/// @ap: host port to perform autopsy on
///
/// Analyze all links of @ap and determine why they failed and
/// which recovery actions are needed.
///
/// LOCKING:
/// Kernel thread context (may sleep).
#[unsafe(no_mangle)]
extern "C" fn ata_eh_autopsy(ap: *mut ata_port) {
    let mut link: *mut ata_link = core::ptr::null_mut();
    link = unsafe {
        ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_EDGE)
    };
    while !::slate_support::opaque_is_null(link) {
        ata_eh_link_autopsy(link);
        link = unsafe { ata_link_next(link, ap, ATA_LITER_EDGE) };
    }
    // Handle the frigging slave link.  Autopsy is done similarly
    // but actions and flags are transferred over to the master
    // link and handled from there.
    if !::slate_support::opaque_is_null(unsafe { (*ap).slave_link }) {
        let mehc: *mut ata_eh_context = unsafe {
            core::ptr::addr_of_mut!((*ap).link.eh_context)
        };
        let sehc: *mut ata_eh_context = unsafe {
            core::ptr::addr_of_mut!((*(*ap).slave_link).eh_context)
        };
        // transfer control flags from master to slave
        unsafe {
            (*sehc).i.flags |= (*mehc).i.flags & (ATA_EHI_TO_SLAVE_MASK as u32);
        }
        // perform autopsy on the slave link
        ata_eh_link_autopsy(unsafe { (*ap).slave_link });
        // transfer actions from slave to master and clear slave
        ata_eh_about_to_do(
            unsafe { (*ap).slave_link },
            core::ptr::null_mut::<ata_device>(),
            ATA_EH_ALL_ACTIONS as u32,
        );
        unsafe {
            (*mehc).i.action |= (*sehc).i.action;
            *(*mehc).i.dev_action.as_mut_ptr().wrapping_offset(1 as isize) |= *(*sehc).i.dev_action
                .as_mut_ptr()
                .wrapping_offset(1 as isize);
            (*mehc).i.flags |= (*sehc).i.flags;
        }
        ata_eh_done(
            unsafe { (*ap).slave_link },
            core::ptr::null_mut::<ata_device>(),
            ATA_EH_ALL_ACTIONS as u32,
        );
    }
    // Autopsy of fanout ports can affect host link autopsy.
    // Perform host link autopsy last.
    if sata_pmp_attached(ap) {
        ata_eh_link_autopsy(unsafe { core::ptr::addr_of_mut!((*ap).link) });
    }
}

/// ata_get_cmd_name - get name for ATA command
/// @command: ATA command code to get name for
///
/// Return a textual name of the given command or "unknown"
///
/// LOCKING:
/// None
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_get_cmd_name")]
extern "C" fn ata_get_cmd_name(command: u8) -> *const u8 {
    // terminate list
    let mut i: u32 = 0;
    i = 0;
    while !::slate_support::opaque_is_null(cmd_descr.0[i as usize].text) {
        if (cmd_descr.0[i as usize].command as i32) == (command as i32) {
            return cmd_descr.0[i as usize].text;
        }
        i = i.wrapping_add(1);
    }
    c"unknown".as_ptr() as *const u8
}

static cmd_descr: __SlateAlign16<[__SlateRecord_libata_eh_c_2483; 93]> = __SlateAlign16(
    [
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_DEV_RESET as u8,
            text: c"DEVICE RESET".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_CHK_POWER as u8,
            text: c"CHECK POWER MODE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_STANDBY as u8,
            text: c"STANDBY".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_IDLE as u8,
            text: c"IDLE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_EDD as u8,
            text: c"EXECUTE DEVICE DIAGNOSTIC".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_DOWNLOAD_MICRO as u8,
            text: c"DOWNLOAD MICROCODE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_DOWNLOAD_MICRO_DMA as u8,
            text: c"DOWNLOAD MICROCODE DMA".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_NOP as u8,
            text: c"NOP".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_FLUSH as u8,
            text: c"FLUSH CACHE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_FLUSH_EXT as u8,
            text: c"FLUSH CACHE EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_ID_ATA as u8,
            text: c"IDENTIFY DEVICE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_ID_ATAPI as u8,
            text: c"IDENTIFY PACKET DEVICE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SERVICE as u8,
            text: c"SERVICE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ as u8,
            text: c"READ DMA".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_EXT as u8,
            text: c"READ DMA EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_QUEUED as u8,
            text: c"READ DMA QUEUED".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_STREAM_EXT as u8,
            text: c"READ STREAM EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_STREAM_DMA_EXT as u8,
            text: c"READ STREAM DMA EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE as u8,
            text: c"WRITE DMA".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_EXT as u8,
            text: c"WRITE DMA EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_QUEUED as u8,
            text: c"WRITE DMA QUEUED EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_STREAM_EXT as u8,
            text: c"WRITE STREAM EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_STREAM_DMA_EXT as u8,
            text: c"WRITE STREAM DMA EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_FUA_EXT as u8,
            text: c"WRITE DMA FUA EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_QUEUED_FUA_EXT as u8,
            text: c"WRITE DMA QUEUED FUA EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_FPDMA_READ as u8,
            text: c"READ FPDMA QUEUED".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_FPDMA_WRITE as u8,
            text: c"WRITE FPDMA QUEUED".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_NCQ_NON_DATA as u8,
            text: c"NCQ NON-DATA".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_FPDMA_SEND as u8,
            text: c"SEND FPDMA QUEUED".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_FPDMA_RECV as u8,
            text: c"RECEIVE FPDMA QUEUED".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_PIO_READ as u8,
            text: c"READ SECTOR(S)".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_PIO_READ_EXT as u8,
            text: c"READ SECTOR(S) EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_PIO_WRITE as u8,
            text: c"WRITE SECTOR(S)".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_PIO_WRITE_EXT as u8,
            text: c"WRITE SECTOR(S) EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_MULTI as u8,
            text: c"READ MULTIPLE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_MULTI_EXT as u8,
            text: c"READ MULTIPLE EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_MULTI as u8,
            text: c"WRITE MULTIPLE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_MULTI_EXT as u8,
            text: c"WRITE MULTIPLE EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_MULTI_FUA_EXT as u8,
            text: c"WRITE MULTIPLE FUA EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SET_FEATURES as u8,
            text: c"SET FEATURES".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SET_MULTI as u8,
            text: c"SET MULTIPLE MODE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_VERIFY as u8,
            text: c"READ VERIFY SECTOR(S)".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_VERIFY_EXT as u8,
            text: c"READ VERIFY SECTOR(S) EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_UNCORR_EXT as u8,
            text: c"WRITE UNCORRECTABLE EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_STANDBYNOW1 as u8,
            text: c"STANDBY IMMEDIATE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_IDLEIMMEDIATE as u8,
            text: c"IDLE IMMEDIATE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SLEEP as u8,
            text: c"SLEEP".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_INIT_DEV_PARAMS as u8,
            text: c"INITIALIZE DEVICE PARAMETERS".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_NATIVE_MAX as u8,
            text: c"READ NATIVE MAX ADDRESS".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_NATIVE_MAX_EXT as u8,
            text: c"READ NATIVE MAX ADDRESS EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SET_MAX as u8,
            text: c"SET MAX ADDRESS".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SET_MAX_EXT as u8,
            text: c"SET MAX ADDRESS EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_LOG_EXT as u8,
            text: c"READ LOG EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_LOG_EXT as u8,
            text: c"WRITE LOG EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_LOG_DMA_EXT as u8,
            text: c"READ LOG DMA EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_LOG_DMA_EXT as u8,
            text: c"WRITE LOG DMA EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_TRUSTED_NONDATA as u8,
            text: c"TRUSTED NON-DATA".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_TRUSTED_RCV as u8,
            text: c"TRUSTED RECEIVE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_TRUSTED_RCV_DMA as u8,
            text: c"TRUSTED RECEIVE DMA".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_TRUSTED_SND as u8,
            text: c"TRUSTED SEND".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_TRUSTED_SND_DMA as u8,
            text: c"TRUSTED SEND DMA".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_PMP_READ as u8,
            text: c"READ BUFFER".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_PMP_READ_DMA as u8,
            text: c"READ BUFFER DMA".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_PMP_WRITE as u8,
            text: c"WRITE BUFFER".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_PMP_WRITE_DMA as u8,
            text: c"WRITE BUFFER DMA".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_CONF_OVERLAY as u8,
            text: c"DEVICE CONFIGURATION OVERLAY".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SEC_SET_PASS as u8,
            text: c"SECURITY SET PASSWORD".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SEC_UNLOCK as u8,
            text: c"SECURITY UNLOCK".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SEC_ERASE_PREP as u8,
            text: c"SECURITY ERASE PREPARE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SEC_ERASE_UNIT as u8,
            text: c"SECURITY ERASE UNIT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SEC_FREEZE_LOCK as u8,
            text: c"SECURITY FREEZE LOCK".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SEC_DISABLE_PASS as u8,
            text: c"SECURITY DISABLE PASSWORD".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_CONFIG_STREAM as u8,
            text: c"CONFIGURE STREAM".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SMART as u8,
            text: c"SMART".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_MEDIA_LOCK as u8,
            text: c"DOOR LOCK".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_MEDIA_UNLOCK as u8,
            text: c"DOOR UNLOCK".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_DSM as u8,
            text: c"DATA SET MANAGEMENT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_CHK_MED_CRD_TYP as u8,
            text: c"CHECK MEDIA CARD TYPE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_CFA_REQ_EXT_ERR as u8,
            text: c"CFA REQUEST EXTENDED ERROR".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_CFA_WRITE_NE as u8,
            text: c"CFA WRITE SECTORS WITHOUT ERASE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_CFA_TRANS_SECT as u8,
            text: c"CFA TRANSLATE SECTOR".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_CFA_ERASE as u8,
            text: c"CFA ERASE SECTORS".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_CFA_WRITE_MULT_NE as u8,
            text: c"CFA WRITE MULTIPLE WITHOUT ERASE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_REQ_SENSE_DATA as u8,
            text: c"REQUEST SENSE DATA EXT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_SANITIZE_DEVICE as u8,
            text: c"SANITIZE DEVICE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_ZAC_MGMT_IN as u8,
            text: c"ZAC MANAGEMENT IN".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_ZAC_MGMT_OUT as u8,
            text: c"ZAC MANAGEMENT OUT".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_LONG as u8,
            text: c"READ LONG (with retries)".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_READ_LONG_ONCE as u8,
            text: c"READ LONG (without retries)".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_LONG as u8,
            text: c"WRITE LONG (with retries)".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_WRITE_LONG_ONCE as u8,
            text: c"WRITE LONG (without retries)".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: ATA_CMD_RESTORE as u8,
            text: c"RECALIBRATE".as_ptr() as *const u8,
        },
        __SlateRecord_libata_eh_c_2483 {
            command: 0u8,
            text: core::ptr::null::<u8>(),
        },
    ],
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_get_cmd_name_884: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u8) -> *const u8>, *mut ()>(
        Some(ata_get_cmd_name),
    )
};

/// ata_eh_link_report - report error handling to user
/// @link: ATA link EH is going on
///
/// Report EH to user.
///
/// LOCKING:
/// None.
fn ata_eh_link_report(link: *mut ata_link) {
    let ap: *mut ata_port = unsafe { (*link).ap };
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*link).eh_context)
    };
    let mut qc: *mut ata_queued_cmd = core::ptr::null_mut();
    let mut frozen: *const u8 = core::ptr::null();
    let mut desc: *const u8 = core::ptr::null();
    let mut tries_buf: __SlateAlign16<[u8; 16]> = __SlateAlign16(
        *b"\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
    );
    let mut tag: i32 = 0;
    let mut nr_failed: i32 = 0;
    if (unsafe { (*ehc).i.flags }) & (ATA_EHI_QUIET as u32) != 0 {
        return;
    }
    desc = core::ptr::null::<u8>();
    if (unsafe { *(*ehc).i.desc.as_mut_ptr().wrapping_offset(0 as isize) as i32 })
        != (b'\0' as i32) {
        desc = unsafe { (*ehc).i.desc.as_mut_ptr() as *const u8 };
    }
    tag = 0;
    while tag < ATA_MAX_QUEUE
        && {
            let mut __v2: i32;
            qc = __ata_qc_from_tag(ap, tag as u32);
            __v2 = 1i32;
            __v2 != 0
        } {
        let __v0: bool = (unsafe { (*qc).flags }) & (ATA_QCFLAG_EH as u64) == 0
            || (unsafe { ata_dev_phys_link((*qc).dev) }) != link;
        if !(__v0
            || (unsafe { (*qc).flags }) & (ATA_QCFLAG_QUIET as u64) != 0
                && (unsafe { (*qc).err_mask }) == AC_ERR_DEV) {
            if !((unsafe { (*qc).flags }) & (ATA_QCFLAG_SENSE_VALID as u64) != 0
                && (unsafe { (*qc).err_mask }) == 0) {
                nr_failed = nr_failed.wrapping_add(1);
            }
        }
        tag = tag.wrapping_add(1);
    }
    if nr_failed == 0 && (unsafe { (*ehc).i.err_mask }) == 0 {
        return;
    }
    frozen = c"".as_ptr() as *const u8;
    if ata_port_is_frozen(ap as *const ata_port) {
        frozen = c" frozen".as_ptr() as *const u8;
    }
    if (unsafe { (*ap).eh_tries }) < ATA_EH_MAX_TRIES {
        unsafe {
            snprintf(
                tries_buf.0.as_mut_ptr(),
                core::mem::size_of::<[u8; 16]>() as u64,
                c" t%d".as_ptr() as *const u8,
                (*ap).eh_tries,
            )
        };
    }
    if !::slate_support::opaque_is_null(unsafe { (*ehc).i.dev }) {
        unsafe {
            printk__8!(
                c"\x013ata%u.%02u: exception Emask 0x%x SAct 0x%x SErr 0x%x action 0x%x%s%s\n"
                    .as_ptr() as *mut u8,
                (*(*(*(*ehc).i.dev).link).ap).print_id,
                ((*(*(*ehc).i.dev).link).pmp as u32).wrapping_add((*(*ehc).i.dev).devno),
                (*ehc).i.err_mask,
                (*link).sactive,
                (*ehc).i.serror,
                (*ehc).i.action,
                frozen,
                tries_buf.0.as_mut_ptr()
            );
        }
        if !::slate_support::opaque_is_null(desc) {
            unsafe {
                printk__4!(
                    c"\x013ata%u.%02u: %s\n".as_ptr() as *mut u8,
                    (*(*(*(*ehc).i.dev).link).ap).print_id,
                    ((*(*(*ehc).i.dev).link).pmp as u32)
                        .wrapping_add((*(*ehc).i.dev).devno),
                    desc
                );
            }
        }
    } else {
        if sata_pmp_attached(unsafe { (*link).ap })
            || !::slate_support::opaque_is_null(unsafe { (*(*link).ap).slave_link }) {
            unsafe {
                printk__8!(
                    c"\x013ata%u.%02u: exception Emask 0x%x SAct 0x%x SErr 0x%x action 0x%x%s%s\n"
                        .as_ptr() as *mut u8,
                    (*(*link).ap).print_id,
                    (*link).pmp,
                    (*ehc).i.err_mask,
                    (*link).sactive,
                    (*ehc).i.serror,
                    (*ehc).i.action,
                    frozen,
                    tries_buf.0.as_mut_ptr()
                );
            }
        } else {
            unsafe {
                printk__7!(
                    c"\x013ata%u: exception Emask 0x%x SAct 0x%x SErr 0x%x action 0x%x%s%s\n"
                        .as_ptr() as *mut u8,
                    (*(*link).ap).print_id,
                    (*ehc).i.err_mask,
                    (*link).sactive,
                    (*ehc).i.serror,
                    (*ehc).i.action,
                    frozen,
                    tries_buf.0.as_mut_ptr()
                );
            }
        }
        if !::slate_support::opaque_is_null(desc) {
            if sata_pmp_attached(unsafe { (*link).ap })
                || !::slate_support::opaque_is_null(
                    unsafe { (*(*link).ap).slave_link },
                ) {
                unsafe {
                    printk__4!(
                        c"\x013ata%u.%02u: %s\n".as_ptr() as *mut u8,
                        (*(*link).ap).print_id,
                        (*link).pmp,
                        desc
                    );
                }
            } else {
                unsafe {
                    printk!(
                        c"\x013ata%u: %s\n".as_ptr() as *mut u8,
                        (*(*link).ap).print_id,
                        desc
                    );
                }
            }
        }
    }
    if (unsafe { (*ehc).i.serror }) != 0 {
        if sata_pmp_attached(unsafe { (*link).ap })
            || !::slate_support::opaque_is_null(unsafe { (*(*link).ap).slave_link }) {
            unsafe {
                printk__16!(
                    c"\x013ata%u.%02u: SError: { %s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s}\n"
                        .as_ptr() as *mut u8,
                    (*(*link).ap).print_id,
                    (*link).pmp,
                    if (*ehc).i.serror & (SERR_DATA_RECOVERED as u32) != 0 {
                        c"RecovData ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_COMM_RECOVERED as u32) != 0 {
                        c"RecovComm ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_DATA as u32) != 0 {
                        c"UnrecovData ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_PERSISTENT as u32) != 0 {
                        c"Persist ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_PROTOCOL as u32) != 0 {
                        c"Proto ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_INTERNAL as u32) != 0 {
                        c"HostInt ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_PHYRDY_CHG as u32) != 0 {
                        c"PHYRdyChg ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_PHY_INT_ERR as u32) != 0 {
                        c"PHYInt ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_COMM_WAKE as u32) != 0 {
                        c"CommWake ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_10B_8B_ERR as u32) != 0 {
                        c"10B8B ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_DISPARITY as u32) != 0 {
                        c"Dispar ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_CRC as u32) != 0 {
                        c"BadCRC ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_HANDSHAKE as u32) != 0 {
                        c"Handshk ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_LINK_SEQ_ERR as u32) != 0 {
                        c"LinkSeq ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_TRANS_ST_ERROR as u32) != 0 {
                        c"TrStaTrns ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_UNRECOG_FIS as u32) != 0 {
                        c"UnrecFIS ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_DEV_XCHG as u32) != 0 {
                        c"DevExch ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    }
                );
            }
        } else {
            unsafe {
                printk__12!(
                    c"\x013ata%u: SError: { %s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s}\n"
                        .as_ptr() as *mut u8,
                    (*(*link).ap).print_id,
                    if (*ehc).i.serror & (SERR_DATA_RECOVERED as u32) != 0 {
                        c"RecovData ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_COMM_RECOVERED as u32) != 0 {
                        c"RecovComm ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_DATA as u32) != 0 {
                        c"UnrecovData ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_PERSISTENT as u32) != 0 {
                        c"Persist ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_PROTOCOL as u32) != 0 {
                        c"Proto ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_INTERNAL as u32) != 0 {
                        c"HostInt ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_PHYRDY_CHG as u32) != 0 {
                        c"PHYRdyChg ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_PHY_INT_ERR as u32) != 0 {
                        c"PHYInt ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_COMM_WAKE as u32) != 0 {
                        c"CommWake ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_10B_8B_ERR as u32) != 0 {
                        c"10B8B ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_DISPARITY as u32) != 0 {
                        c"Dispar ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_CRC as u32) != 0 {
                        c"BadCRC ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_HANDSHAKE as u32) != 0 {
                        c"Handshk ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_LINK_SEQ_ERR as u32) != 0 {
                        c"LinkSeq ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_TRANS_ST_ERROR as u32) != 0 {
                        c"TrStaTrns ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_UNRECOG_FIS as u32) != 0 {
                        c"UnrecFIS ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    },
                    if (*ehc).i.serror & (SERR_DEV_XCHG as u32) != 0 {
                        c"DevExch ".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    }
                );
            }
        }
    }
    tag = 0;
    while tag < ATA_MAX_QUEUE
        && {
            let mut __v19: i32;
            qc = __ata_qc_from_tag(ap, tag as u32);
            __v19 = 1i32;
            __v19 != 0
        } {
        let cmd: *mut ata_taskfile = unsafe { core::ptr::addr_of_mut!((*qc).tf) };
        let res: *mut ata_taskfile = unsafe { core::ptr::addr_of_mut!((*qc).result_tf) };
        let mut data_buf: __SlateAlign16<[u8; 20]> = __SlateAlign16(
            *b"\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
        );
        let mut cdb_buf: __SlateAlign16<[u8; 70]> = __SlateAlign16(
            *b"\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
        );
        let __v11: bool = (unsafe { (*qc).flags }) & (ATA_QCFLAG_EH as u64) == 0
            || (unsafe { ata_dev_phys_link((*qc).dev) }) != link;
        if !(__v11 || (unsafe { (*qc).err_mask }) == 0) {
            if (unsafe { (*qc).dma_dir }) != (DMA_NONE as i32) {
                let mut prot_str: *const u8 = core::ptr::null::<u8>();
                match unsafe { (*qc).tf.protocol as i32 } {
                    255 => {
                        prot_str = c"unknown".as_ptr() as *const u8;
                    }
                    0 => {
                        prot_str = c"nodata".as_ptr() as *const u8;
                    }
                    1 => {
                        prot_str = c"pio".as_ptr() as *const u8;
                    }
                    2 => {
                        prot_str = c"dma".as_ptr() as *const u8;
                    }
                    6 => {
                        prot_str = c"ncq dma".as_ptr() as *const u8;
                    }
                    4 => {
                        prot_str = c"ncq nodata".as_ptr() as *const u8;
                    }
                    8 => {
                        prot_str = c"nodata".as_ptr() as *const u8;
                    }
                    9 => {
                        prot_str = c"pio".as_ptr() as *const u8;
                    }
                    10 => {
                        prot_str = c"dma".as_ptr() as *const u8;
                    }
                    _ => {}
                }
                unsafe {
                    snprintf(
                        data_buf.0.as_mut_ptr(),
                        core::mem::size_of::<[u8; 20]>() as u64,
                        c" %s %u %s".as_ptr() as *const u8,
                        prot_str,
                        (*qc).nbytes,
                        dma_str.0[(*qc).dma_dir as usize],
                    )
                };
            }
            if ata_is_atapi(unsafe { (*qc).tf.protocol }) {
                let mut cdb: *const u8 = unsafe { (*qc).cdb.as_mut_ptr() as *const u8 };
                let mut cdb_len: u64 = unsafe { (*(*qc).dev).cdb_len as u64 };
                if !::slate_support::opaque_is_null(unsafe { (*qc).scsicmd }) {
                    cdb = unsafe { (*(*qc).scsicmd).cmnd.as_mut_ptr() as *const u8 };
                    cdb_len = unsafe { (*(*qc).scsicmd).cmd_len as u64 };
                }
                unsafe {
                    __scsi_format_command(
                        cdb_buf.0.as_mut_ptr(),
                        core::mem::size_of::<[u8; 70]>() as u64,
                        cdb,
                        cdb_len,
                    )
                };
            } else {
                unsafe {
                    printk__4!(
                        c"\x013ata%u.%02u: failed command: %s\n".as_ptr() as *mut u8,
                        (*(*(*(*qc).dev).link).ap).print_id,
                        ((*(*(*qc).dev).link).pmp as u32)
                            .wrapping_add((*(*qc).dev).devno),
                        ata_get_cmd_name((*cmd).__slate_anon_14.command)
                    );
                }
            }
            unsafe {
                printk__15!(
                    c"\x013ata%u.%02u: cmd %02x/%02x:%02x:%02x:%02x:%02x/%02x:%02x:%02x:%02x:%02x/%02x tag %d%s\n         %sres %02x/%02x:%02x:%02x:%02x:%02x/%02x:%02x:%02x:%02x:%02x/%02x Emask 0x%x (%s)%s\n"
                        .as_ptr() as *mut u8,
                    (*(*(*(*qc).dev).link).ap).print_id,
                    ((*(*(*qc).dev).link).pmp as u32).wrapping_add((*(*qc).dev).devno),
                    (*cmd).__slate_anon_14.command as i32,
                    (*cmd).__slate_anon_8.feature as i32,
                    (*cmd).nsect as i32,
                    (*cmd).lbal as i32,
                    (*cmd).lbam as i32,
                    (*cmd).lbah as i32,
                    (*cmd).hob_feature as i32,
                    (*cmd).hob_nsect as i32,
                    (*cmd).hob_lbal as i32,
                    (*cmd).hob_lbam as i32,
                    (*cmd).hob_lbah as i32,
                    (*cmd).device as i32,
                    (*qc).tag,
                    data_buf.0.as_mut_ptr(),
                    cdb_buf.0.as_mut_ptr(),
                    (*res).__slate_anon_14.status as i32,
                    (*res).__slate_anon_8.error as i32,
                    (*res).nsect as i32,
                    (*res).lbal as i32,
                    (*res).lbam as i32,
                    (*res).lbah as i32,
                    (*res).hob_feature as i32,
                    (*res).hob_nsect as i32,
                    (*res).hob_lbal as i32,
                    (*res).hob_lbam as i32,
                    (*res).hob_lbah as i32,
                    (*res).device as i32,
                    (*qc).err_mask,
                    ata_err_string((*qc).err_mask),
                    if (*qc).err_mask & AC_ERR_NCQ != 0 {
                        c" <F>".as_ptr() as *mut u8
                    } else {
                        c"".as_ptr() as *mut u8
                    }
                );
            }
            if (unsafe { (*res).__slate_anon_14.status as i32 })
                & (ATA_BUSY | ATA_DRDY | ATA_DF | ATA_DRQ | ATA_SENSE | ATA_ERR) != 0 {
                if (unsafe { (*res).__slate_anon_14.status as i32 }) & ATA_BUSY != 0 {
                    unsafe {
                        printk!(
                            c"\x013ata%u.%02u: status: { Busy }\n".as_ptr() as *mut u8,
                            (*(*(*(*qc).dev).link).ap).print_id,
                            ((*(*(*qc).dev).link).pmp as u32)
                                .wrapping_add((*(*qc).dev).devno)
                        );
                    }
                } else {
                    unsafe {
                        printk__7!(
                            c"\x013ata%u.%02u: status: { %s%s%s%s%s}\n".as_ptr()
                                as *mut u8,
                            (*(*(*(*qc).dev).link).ap).print_id,
                            ((*(*(*qc).dev).link).pmp as u32)
                                .wrapping_add((*(*qc).dev).devno),
                            if ((*res).__slate_anon_14.status as i32) & ATA_DRDY != 0 {
                                c"DRDY ".as_ptr() as *mut u8
                            } else {
                                c"".as_ptr() as *mut u8
                            },
                            if ((*res).__slate_anon_14.status as i32) & ATA_DF != 0 {
                                c"DF ".as_ptr() as *mut u8
                            } else {
                                c"".as_ptr() as *mut u8
                            },
                            if ((*res).__slate_anon_14.status as i32) & ATA_DRQ != 0 {
                                c"DRQ ".as_ptr() as *mut u8
                            } else {
                                c"".as_ptr() as *mut u8
                            },
                            if ((*res).__slate_anon_14.status as i32) & ATA_SENSE != 0 {
                                c"SENSE ".as_ptr() as *mut u8
                            } else {
                                c"".as_ptr() as *mut u8
                            },
                            if ((*res).__slate_anon_14.status as i32) & ATA_ERR != 0 {
                                c"ERR ".as_ptr() as *mut u8
                            } else {
                                c"".as_ptr() as *mut u8
                            }
                        );
                    }
                }
            }
            if (unsafe { (*cmd).__slate_anon_14.command as i32 }) != ATA_CMD_PACKET
                && (unsafe { (*res).__slate_anon_8.error as i32 })
                    & (ATA_ICRC | ATA_UNC | ATA_AMNF | ATA_IDNF | ATA_ABORTED) != 0 {
                unsafe {
                    printk__7!(
                        c"\x013ata%u.%02u: error: { %s%s%s%s%s}\n".as_ptr() as *mut u8,
                        (*(*(*(*qc).dev).link).ap).print_id,
                        ((*(*(*qc).dev).link).pmp as u32)
                            .wrapping_add((*(*qc).dev).devno),
                        if ((*res).__slate_anon_8.error as i32) & ATA_ICRC != 0 {
                            c"ICRC ".as_ptr() as *mut u8
                        } else {
                            c"".as_ptr() as *mut u8
                        },
                        if ((*res).__slate_anon_8.error as i32) & ATA_UNC != 0 {
                            c"UNC ".as_ptr() as *mut u8
                        } else {
                            c"".as_ptr() as *mut u8
                        },
                        if ((*res).__slate_anon_8.error as i32) & ATA_AMNF != 0 {
                            c"AMNF ".as_ptr() as *mut u8
                        } else {
                            c"".as_ptr() as *mut u8
                        },
                        if ((*res).__slate_anon_8.error as i32) & ATA_IDNF != 0 {
                            c"IDNF ".as_ptr() as *mut u8
                        } else {
                            c"".as_ptr() as *mut u8
                        },
                        if ((*res).__slate_anon_8.error as i32) & ATA_ABORTED != 0 {
                            c"ABRT ".as_ptr() as *mut u8
                        } else {
                            c"".as_ptr() as *mut u8
                        }
                    );
                }
            }
        }
        tag = tag.wrapping_add(1);
    }
}

static mut dma_str: __SlateAlign16<[*const u8; 3]> = __SlateAlign16(
    [
        c"bidi".as_ptr() as *const u8,
        c"out".as_ptr() as *const u8,
        c"in".as_ptr() as *const u8,
    ],
);

/// ata_eh_report - report error handling to user
/// @ap: ATA port to report EH about
///
/// Report EH to user.
///
/// LOCKING:
/// None.
#[unsafe(no_mangle)]
extern "C" fn ata_eh_report(ap: *mut ata_port) {
    let mut link: *mut ata_link = core::ptr::null_mut();
    link = unsafe {
        ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_HOST_FIRST)
    };
    while !::slate_support::opaque_is_null(link) {
        ata_eh_link_report(link);
        link = unsafe { ata_link_next(link, ap, ATA_LITER_HOST_FIRST) };
    }
}

fn ata_do_reset(
    link: *mut ata_link,
    reset: Option<unsafe extern "C" fn(*mut ata_link, *mut u32, u64) -> i32>,
    classes: *mut u32,
    deadline: u64,
    clear_classes: bool,
) -> i32 {
    let mut dev: *mut ata_device = core::ptr::null_mut();
    if clear_classes {
        dev = unsafe {
            ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
        };
        while !::slate_support::opaque_is_null(dev) {
            unsafe {
                *classes.wrapping_offset((*dev).devno as isize) = ATA_DEV_UNKNOWN as u32;
            }
            dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
        }
    }
    unsafe { reset.unwrap()(link, classes, deadline) }
}

fn ata_eh_followup_srst_needed(link: *mut ata_link, rc: i32) -> bool {
    if (unsafe { (*link).flags }) & (ATA_LFLAG_NO_SRST as u32) != 0
        || unsafe { ata_link_offline(link) } {
        return false;
    }
    if rc == EAGAIN.wrapping_neg() {
        return true;
    }
    if sata_pmp_supported(unsafe { (*link).ap })
        && ata_is_host_link(link as *const ata_link) {
        return true;
    }
    false
}

#[unsafe(no_mangle)]
extern "C" fn ata_eh_reset(
    ap: *mut ata_port,
    link: *mut ata_link,
    classify: i32,
    reset_ops: *mut ata_reset_operations,
) -> i32 {
    let slave: *mut ata_link = unsafe { (*ap).slave_link };
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*link).eh_context)
    };
    let sehc: *mut ata_eh_context = if !::slate_support::opaque_is_null(slave) {
        unsafe { core::ptr::addr_of_mut!((*slave).eh_context) }
    } else {
        core::ptr::null_mut::<ata_eh_context>()
    };
    let mut hardreset: Option<unsafe extern "C" fn(*mut ata_link, *mut u32, u64) -> i32> = unsafe {
        (*reset_ops).hardreset
    };
    let mut softreset: Option<unsafe extern "C" fn(*mut ata_link, *mut u32, u64) -> i32> = unsafe {
        (*reset_ops).softreset
    };
    let prereset: Option<unsafe extern "C" fn(*mut ata_link, u64) -> i32> = unsafe {
        (*reset_ops).prereset
    };
    let postreset: Option<unsafe extern "C" fn(*mut ata_link, *mut u32)> = unsafe {
        (*reset_ops).postreset
    };
    let classes: *mut u32 = unsafe { (*ehc).classes.as_mut_ptr() };
    let mut lflags: u32 = unsafe { (*link).flags };
    let verbose: bool = (unsafe { (*ehc).i.flags }) & (ATA_EHI_QUIET as u32) == 0;
    let mut max_tries: i32 = 0;
    let mut r#try: i32 = 0;
    let mut failed_link: *mut ata_link = core::ptr::null_mut();
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut deadline: u64 = 0;
    let mut now: u64 = 0;
    let mut reset: Option<unsafe extern "C" fn(*mut ata_link, *mut u32, u64) -> i32> = None;
    let mut flags: u64 = 0;
    let mut sstatus: u32 = 0;
    let mut nr_unknown: i32 = 0;
    let mut rc: i32 = 0;
    // Prepare to reset
    while ata_eh_reset_timeouts.0[max_tries as usize] != UINT_MAX {
        max_tries = max_tries.wrapping_add(1);
    }
    if (unsafe { (*link).flags }) & (ATA_LFLAG_RST_ONCE as u32) != 0 {
        max_tries = 1;
    }
    if (unsafe { (*link).flags }) & (ATA_LFLAG_NO_HRST as u32) != 0 {
        hardreset = None;
    }
    if (unsafe { (*link).flags }) & (ATA_LFLAG_NO_SRST as u32) != 0 {
        softreset = None;
    }
    // make sure each reset attempt is at least COOL_DOWN apart
    if (unsafe { (*ehc).i.flags }) & (ATA_EHI_DID_RESET as u32) != 0 {
        now = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(jiffies)) };
        let __ret_warn_on: i32 = unsafe { time_after!((*ehc).last_reset, now) as i32 };
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
            unsafe {
                core::arch::asm!(
                    "885: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 885b - ., 3; .popsection\n# {0}",
                    const 885i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_ata_eh_reset_4,
                    sym __slate_asm_string_ata_eh_reset_5,
                    const 2867i32,
                    const 2305i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "886: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 886b - ., 4; .popsection\n# {0}",
                    const 886i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
        deadline = ata_deadline(
            unsafe { (*ehc).last_reset },
            ATA_EH_RESET_COOL_DOWN as u32,
        );
        if time_before!(now, deadline) {
            unsafe {
                schedule_timeout_uninterruptible(deadline.wrapping_sub(now) as i64)
            };
        }
    }
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
        (*ap).pflags |= ATA_PFLAG_RESETTING as u32;
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
    ata_eh_about_to_do(link, core::ptr::null_mut::<ata_device>(), ATA_EH_RESET as u32);
    dev = unsafe {
        ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
    };
    while !::slate_support::opaque_is_null(dev) {
        // If we issue an SRST then an ATA drive (not ATAPI)
        // may change configuration and be in PIO0 timing. If
        // we do a hard reset (or are coming from power on)
        // this is true for ATA or ATAPI. Until we've set a
        // suitable controller mode we should not touch the
        // bus as we may be talking too fast.
        unsafe {
            (*dev).pio_mode = XFER_PIO_0 as u8;
            (*dev).dma_mode = 255;
        }
        // If the controller has a pio mode setup function
        // then use it to set the chipset to rights. Don't
        // touch the DMA setup as that will be dealt with when
        // configuring devices.
        if (unsafe { (*(*ap).ops).set_piomode }) != None {
            unsafe { (*(*ap).ops).set_piomode.unwrap()(ap, dev) };
        }
        dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
    }
    // prefer hardreset
    reset = None;
    unsafe {
        (*ehc).i.action &= !ATA_EH_RESET as u32;
    }
    if hardreset != None {
        reset = hardreset;
        unsafe {
            (*ehc).i.action |= ATA_EH_HARDRESET as u32;
        }
    } else {
        if softreset != None {
            reset = softreset;
            unsafe {
                (*ehc).i.action |= ATA_EH_SOFTRESET as u32;
            }
        }
    }
    let mut delta: u64 = 0;
    let mut tmp_1: i32 = 0;
    let mut tmp: i32 = 0;
    let mut deadline_1: u64 = 0;
    '__join_28: {
        if prereset != None {
            deadline_1 = ata_deadline(
                unsafe { core::ptr::read_volatile(core::ptr::addr_of!(jiffies)) },
                ATA_EH_PRERESET_TIMEOUT as u32,
            );
            if !::slate_support::opaque_is_null(slave) {
                unsafe {
                    (*sehc).i.action &= !ATA_EH_RESET as u32;
                    (*sehc).i.action |= (*ehc).i.action;
                }
            }
            rc = unsafe { prereset.unwrap()(link, deadline_1) };
            // If present, do prereset on slave link too.  Reset
            // is skipped iff both master and slave links report
            // -ENOENT or clear ATA_EH_RESET.
            if !::slate_support::opaque_is_null(slave)
                && (rc == 0 || rc == ENOENT.wrapping_neg()) {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut i32)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize)
                };
                tmp = unsafe { prereset.unwrap()(slave, deadline_1) };
                if tmp != ENOENT.wrapping_neg() {
                    rc = tmp;
                }
                unsafe {
                    (*ehc).i.action |= (*sehc).i.action;
                }
            }
            if rc != 0 {
                if rc == ENOENT.wrapping_neg() {
                    if sata_pmp_attached(unsafe { (*link).ap })
                        || !::slate_support::opaque_is_null(
                            unsafe { (*(*link).ap).slave_link },
                        ) {
                        no_printk__3!();
                    } else {
                        no_printk__3!();
                    }
                    unsafe {
                        (*ehc).i.action &= !ATA_EH_RESET as u32;
                    }
                    dev = unsafe {
                        ata_dev_next(
                            core::ptr::null_mut::<ata_device>(),
                            link,
                            ATA_DITER_ALL,
                        )
                    };
                    while !::slate_support::opaque_is_null(dev) {
                        unsafe {
                            *classes.wrapping_offset((*dev).devno as isize) = ATA_DEV_NONE
                                as u32;
                        }
                        dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
                    }
                    rc = 0;
                    break '__join_28;
                } else {
                    if sata_pmp_attached(unsafe { (*link).ap })
                        || !::slate_support::opaque_is_null(
                            unsafe { (*(*link).ap).slave_link },
                        ) {
                        unsafe {
                            printk__4!(
                                c"\x013ata%u.%02u: prereset failed (errno=%d)\n".as_ptr()
                                    as *mut u8,
                                (*(*link).ap).print_id,
                                (*link).pmp,
                                rc
                            );
                        }
                        break '__join_28;
                    } else {
                        unsafe {
                            printk!(
                                c"\x013ata%u: prereset failed (errno=%d)\n".as_ptr()
                                    as *mut u8,
                                (*(*link).ap).print_id,
                                rc
                            );
                        }
                        break '__join_28;
                    }
                }
            } else {
                // prereset() might have cleared ATA_EH_RESET.  If so,
                // bang classes, thaw and return.
                if reset != None
                    && (unsafe { (*ehc).i.action }) & (ATA_EH_RESET as u32) == 0 {
                    dev = unsafe {
                        ata_dev_next(
                            core::ptr::null_mut::<ata_device>(),
                            link,
                            ATA_DITER_ALL,
                        )
                    };
                    while !::slate_support::opaque_is_null(dev) {
                        unsafe {
                            *classes.wrapping_offset((*dev).devno as isize) = ATA_DEV_NONE
                                as u32;
                        }
                        dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
                    }
                    if ata_port_is_frozen(ap as *const ata_port)
                        && ata_is_host_link(link as *const ata_link) {
                        ata_eh_thaw_port(ap);
                    }
                    rc = 0;
                    break '__join_28;
                }
            }
        }
        '__join_22: {
            '__join_8: {
                '__join_31: {
                    '__loop_108: loop {
                        if ata_is_host_link(link as *const ata_link) {
                            ata_eh_freeze_port(ap);
                        }
                        '__join_25: {
                            // Perform reset
                            let mut __v11: i32 = r#try;
                            r#try = __v11.wrapping_add(1);
                            deadline = ata_deadline(
                                unsafe {
                                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                                },
                                ata_eh_reset_timeouts.0[__v11 as usize],
                            );
                            if reset != None {
                                if verbose {
                                    if sata_pmp_attached(unsafe { (*link).ap })
                                        || !::slate_support::opaque_is_null(
                                            unsafe { (*(*link).ap).slave_link },
                                        ) {
                                        unsafe {
                                            printk__4!(
                                                c"\x016ata%u.%02u: %s resetting link\n".as_ptr() as *mut u8,
                                                (*(*link).ap).print_id,
                                                (*link).pmp,
                                                if reset == softreset {
                                                    c"soft".as_ptr() as *mut u8
                                                } else {
                                                    c"hard".as_ptr() as *mut u8
                                                }
                                            );
                                        }
                                    } else {
                                        unsafe {
                                            printk!(
                                                c"\x016ata%u: %s resetting link\n".as_ptr() as *mut u8,
                                                (*(*link).ap).print_id,
                                                if reset == softreset {
                                                    c"soft".as_ptr() as *mut u8
                                                } else {
                                                    c"hard".as_ptr() as *mut u8
                                                }
                                            );
                                        }
                                    }
                                }
                                // mark that this EH session started with reset
                                unsafe {
                                    (*ehc).last_reset = core::ptr::read_volatile(
                                        core::ptr::addr_of!(jiffies),
                                    );
                                }
                                if reset == hardreset {
                                    unsafe {
                                        (*ehc).i.flags |= ATA_EHI_DID_HARDRESET as u32;
                                    }
                                    trace_ata_link_hardreset_begin(link, classes, deadline);
                                } else {
                                    unsafe {
                                        (*ehc).i.flags |= ATA_EHI_DID_SOFTRESET as u32;
                                    }
                                    trace_ata_link_softreset_begin(link, classes, deadline);
                                }
                                rc = ata_do_reset(link, reset, classes, deadline, true);
                                if reset == hardreset {
                                    trace_ata_link_hardreset_end(link, classes, rc);
                                } else {
                                    trace_ata_link_softreset_end(link, classes, rc);
                                }
                                if rc != 0 && rc != EAGAIN.wrapping_neg() {
                                    failed_link = link;
                                    break '__join_25;
                                } else {
                                    // hardreset slave link if existent
                                    if !::slate_support::opaque_is_null(slave)
                                        && reset == hardreset {
                                        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp_1)
                                            as *mut i32) as *mut u8;
                                        unsafe {
                                            core::ptr::write_bytes(
                                                __slate_auto_bytes.add(0usize),
                                                0u8,
                                                4usize,
                                            )
                                        };
                                        if verbose {
                                            if sata_pmp_attached(unsafe { (*slave).ap })
                                                || !::slate_support::opaque_is_null(
                                                    unsafe { (*(*slave).ap).slave_link },
                                                ) {
                                                unsafe {
                                                    printk!(
                                                        c"\x016ata%u.%02u: hard resetting link\n".as_ptr()
                                                            as *mut u8,
                                                        (*(*slave).ap).print_id,
                                                        (*slave).pmp
                                                    );
                                                }
                                            } else {
                                                unsafe {
                                                    printk__3!(
                                                        c"\x016ata%u: hard resetting link\n".as_ptr() as *mut u8,
                                                        (*(*slave).ap).print_id
                                                    );
                                                }
                                            }
                                        }
                                        ata_eh_about_to_do(
                                            slave,
                                            core::ptr::null_mut::<ata_device>(),
                                            ATA_EH_RESET as u32,
                                        );
                                        trace_ata_slave_hardreset_begin(slave, classes, deadline);
                                        tmp_1 = ata_do_reset(
                                            slave,
                                            reset,
                                            classes,
                                            deadline,
                                            false,
                                        );
                                        trace_ata_slave_hardreset_end(slave, classes, tmp_1);
                                        if tmp_1 == -11 {
                                            rc = EAGAIN.wrapping_neg();
                                        } else {
                                            if tmp_1 != 0 {
                                                failed_link = slave;
                                                rc = tmp_1;
                                                break '__join_25;
                                            }
                                        }
                                    }
                                    // perform follow-up SRST if necessary
                                    if reset == hardreset
                                        && ata_eh_followup_srst_needed(link, rc) {
                                        reset = softreset;
                                        if reset == None {
                                            if sata_pmp_attached(unsafe { (*link).ap })
                                                || !::slate_support::opaque_is_null(
                                                    unsafe { (*(*link).ap).slave_link },
                                                ) {
                                                unsafe {
                                                    printk!(
                                                        c"\x013ata%u.%02u: follow-up softreset required but no softreset available\n"
                                                            .as_ptr() as *mut u8,
                                                        (*(*link).ap).print_id,
                                                        (*link).pmp
                                                    );
                                                }
                                            } else {
                                                unsafe {
                                                    printk__3!(
                                                        c"\x013ata%u: follow-up softreset required but no softreset available\n"
                                                            .as_ptr() as *mut u8,
                                                        (*(*link).ap).print_id
                                                    );
                                                }
                                            }
                                            failed_link = link;
                                            rc = EINVAL.wrapping_neg();
                                            break '__join_25;
                                        } else {
                                            ata_eh_about_to_do(
                                                link,
                                                core::ptr::null_mut::<ata_device>(),
                                                ATA_EH_RESET as u32,
                                            );
                                            trace_ata_link_softreset_begin(link, classes, deadline);
                                            rc = ata_do_reset(link, reset, classes, deadline, true);
                                            trace_ata_link_softreset_end(link, classes, rc);
                                            if rc != 0 {
                                                failed_link = link;
                                                break '__join_25;
                                            }
                                        }
                                    }
                                }
                            } else {
                                if verbose {
                                    if sata_pmp_attached(unsafe { (*link).ap })
                                        || !::slate_support::opaque_is_null(
                                            unsafe { (*(*link).ap).slave_link },
                                        ) {
                                        unsafe {
                                            printk!(
                                                c"\x016ata%u.%02u: no reset method available, skipping reset\n"
                                                    .as_ptr() as *mut u8,
                                                (*(*link).ap).print_id,
                                                (*link).pmp
                                            );
                                        }
                                    } else {
                                        unsafe {
                                            printk__3!(
                                                c"\x016ata%u: no reset method available, skipping reset\n"
                                                    .as_ptr() as *mut u8,
                                                (*(*link).ap).print_id
                                            );
                                        }
                                    }
                                }
                                if lflags & (ATA_LFLAG_ASSUME_CLASS as u32) == 0 {
                                    lflags |= ATA_LFLAG_ASSUME_ATA as u32;
                                }
                            }
                            // Post-reset processing
                            dev = unsafe {
                                ata_dev_next(
                                    core::ptr::null_mut::<ata_device>(),
                                    link,
                                    ATA_DITER_ALL,
                                )
                            };
                            while !::slate_support::opaque_is_null(dev) {
                                // After the reset, the device state is PIO 0 and the
                                // controller state is undefined.  Reset also wakes up
                                // drives from sleeping mode.
                                unsafe {
                                    (*dev).pio_mode = XFER_PIO_0 as u8;
                                    (*dev).flags &= !ATA_DFLAG_SLEEPING as u64;
                                }
                                if !unsafe {
                                    ata_phys_link_offline(ata_dev_phys_link(dev))
                                } {
                                    // apply class override
                                    if lflags & (ATA_LFLAG_ASSUME_ATA as u32) != 0 {
                                        unsafe {
                                            *classes.wrapping_offset((*dev).devno as isize) = ATA_DEV_ATA
                                                as u32;
                                        }
                                    } else {
                                        if lflags & (ATA_LFLAG_ASSUME_SEMB as u32) != 0 {
                                            unsafe {
                                                *classes.wrapping_offset((*dev).devno as isize) = ATA_DEV_SEMB_UNSUP
                                                    as u32;
                                            }
                                        }
                                    }
                                }
                                dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
                            }
                            // record current link speed
                            if (unsafe {
                                sata_scr_read(
                                    link,
                                    SCR_STATUS,
                                    core::ptr::addr_of_mut!(sstatus),
                                )
                            }) == 0 {
                                unsafe {
                                    (*link).sata_spd = sstatus >> 4i32 & 0xf;
                                }
                            }
                            if !::slate_support::opaque_is_null(slave)
                                && (unsafe {
                                    sata_scr_read(
                                        slave,
                                        SCR_STATUS,
                                        core::ptr::addr_of_mut!(sstatus),
                                    )
                                }) == 0 {
                                unsafe {
                                    (*slave).sata_spd = sstatus >> 4i32 & 0xf;
                                }
                            }
                            // thaw the port
                            if ata_is_host_link(link as *const ata_link) {
                                ata_eh_thaw_port(ap);
                            }
                            // postreset() should clear hardware SError.  Although SError
                            // is cleared during link resume, clearing SError here is
                            // necessary as some PHYs raise hotplug events after SRST.
                            // This introduces race condition where hotplug occurs between
                            // reset and here.  This race is mediated by cross checking
                            // link onlineness and classification result later.
                            if postreset != None {
                                unsafe { postreset.unwrap()(link, classes) };
                                trace_ata_link_postreset(link, classes, rc);
                                if !::slate_support::opaque_is_null(slave) {
                                    unsafe { postreset.unwrap()(slave, classes) };
                                    trace_ata_slave_postreset(slave, classes, rc);
                                }
                            }
                            // clear cached SError
                            unsafe {
                                spin_lock_irqsave!((*(*link).ap).lock, flags);
                                (*link).eh_info.serror = 0;
                            }
                            if !::slate_support::opaque_is_null(slave) {
                                unsafe {
                                    (*slave).eh_info.serror = 0;
                                }
                            }
                            spin_unlock_irqrestore(unsafe { (*(*link).ap).lock }, flags);
                            // Make sure onlineness and classification result correspond.
                            // Hotplug could have happened during reset and some
                            // controllers fail to wait while a drive is spinning up after
                            // being hotplugged causing misdetection.  By cross checking
                            // link on/offlineness and classification result, those
                            // conditions can be reliably detected and retried.
                            nr_unknown = 0;
                            dev = unsafe {
                                ata_dev_next(
                                    core::ptr::null_mut::<ata_device>(),
                                    link,
                                    ATA_DITER_ALL,
                                )
                            };
                            while !::slate_support::opaque_is_null(dev) {
                                if unsafe { ata_phys_link_online(ata_dev_phys_link(dev)) } {
                                    if (unsafe {
                                        *classes.wrapping_offset((*dev).devno as isize)
                                    }) == (ATA_DEV_UNKNOWN as u32) {
                                        no_printk__3!();
                                        unsafe {
                                            *classes.wrapping_offset((*dev).devno as isize) = ATA_DEV_NONE
                                                as u32;
                                        }
                                        nr_unknown = nr_unknown.wrapping_add(1);
                                    }
                                } else {
                                    if unsafe {
                                        ata_phys_link_offline(ata_dev_phys_link(dev))
                                    } {
                                        if ata_class_enabled(
                                            unsafe { *classes.wrapping_offset((*dev).devno as isize) },
                                        ) != 0 {
                                            no_printk__3!();
                                        }
                                        unsafe {
                                            *classes.wrapping_offset((*dev).devno as isize) = ATA_DEV_NONE
                                                as u32;
                                        }
                                    } else {
                                        if (unsafe {
                                            *classes.wrapping_offset((*dev).devno as isize)
                                        }) == (ATA_DEV_UNKNOWN as u32) {
                                            no_printk__3!();
                                            unsafe {
                                                *classes.wrapping_offset((*dev).devno as isize) = ATA_DEV_NONE
                                                    as u32;
                                            }
                                        }
                                    }
                                }
                                dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
                            }
                            if classify != 0 && nr_unknown != 0 {
                                if r#try < max_tries {
                                    if sata_pmp_attached(unsafe { (*link).ap })
                                        || !::slate_support::opaque_is_null(
                                            unsafe { (*(*link).ap).slave_link },
                                        ) {
                                        unsafe {
                                            printk__4!(
                                                c"\x014ata%u.%02u: link online but %d devices misclassified, retrying\n"
                                                    .as_ptr() as *mut u8,
                                                (*(*link).ap).print_id,
                                                (*link).pmp,
                                                nr_unknown
                                            );
                                        }
                                    } else {
                                        unsafe {
                                            printk!(
                                                c"\x014ata%u: link online but %d devices misclassified, retrying\n"
                                                    .as_ptr() as *mut u8,
                                                (*(*link).ap).print_id,
                                                nr_unknown
                                            );
                                        }
                                    }
                                    failed_link = link;
                                    rc = EAGAIN.wrapping_neg();
                                } else {
                                    break '__loop_108;
                                }
                            } else {
                                break '__join_31;
                            }
                        }
                        if !ata_is_host_link(link as *const ata_link)
                            && (unsafe {
                                sata_scr_read(
                                    link,
                                    SCR_STATUS,
                                    core::ptr::addr_of_mut!(sstatus),
                                )
                            }) != 0 {
                            rc = ERESTART.wrapping_neg();
                        } // if SCR isn't accessible on a fan-out port, PMP needs to be reset
                        if r#try >= max_tries || rc == ENODEV.wrapping_neg() {
                            break '__join_22;
                        } else {
                            now = unsafe {
                                core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                            };
                            if time_before!(now, deadline) {
                                delta = deadline.wrapping_sub(now);
                                if sata_pmp_attached(unsafe { (*failed_link).ap })
                                    || !::slate_support::opaque_is_null(
                                        unsafe { (*(*failed_link).ap).slave_link },
                                    ) {
                                    unsafe {
                                        printk__5!(
                                            c"\x014ata%u.%02u: reset failed (errno=%d), retrying in %u secs\n"
                                                .as_ptr() as *mut u8,
                                            (*(*failed_link).ap).print_id,
                                            (*failed_link).pmp,
                                            rc,
                                            jiffies_to_msecs(delta).wrapping_add(1000).wrapping_sub(1)
                                                / 1000
                                        );
                                    }
                                } else {
                                    unsafe {
                                        printk__4!(
                                            c"\x014ata%u: reset failed (errno=%d), retrying in %u secs\n"
                                                .as_ptr() as *mut u8,
                                            (*(*failed_link).ap).print_id,
                                            rc,
                                            jiffies_to_msecs(delta).wrapping_add(1000).wrapping_sub(1)
                                                / 1000
                                        );
                                    }
                                }
                                ata_eh_release(ap);
                                while delta != 0 {
                                    delta = unsafe {
                                        schedule_timeout_uninterruptible(delta as i64) as u64
                                    };
                                }
                                ata_eh_acquire(ap);
                            }
                            // While disks spinup behind PMP, some controllers fail sending SRST.
                            // They need to be reset - as well as the PMP - before retrying.
                            if rc == ERESTART.wrapping_neg() {
                                break '__join_8;
                            } else {
                                if r#try == max_tries.wrapping_sub(1) {
                                    unsafe { sata_down_spd_limit(link, 0u32) };
                                    if !::slate_support::opaque_is_null(slave) {
                                        unsafe { sata_down_spd_limit(slave, 0u32) };
                                    }
                                } else {
                                    if rc == EPIPE.wrapping_neg() {
                                        unsafe { sata_down_spd_limit(failed_link, 0u32) };
                                    }
                                }
                                if hardreset != None {
                                    reset = hardreset;
                                }
                            }
                        }
                    }
                    if sata_pmp_attached(unsafe { (*link).ap })
                        || !::slate_support::opaque_is_null(
                            unsafe { (*(*link).ap).slave_link },
                        ) {
                        unsafe {
                            printk__4!(
                                c"\x014ata%u.%02u: link online but %d devices misclassified, device detection might fail\n"
                                    .as_ptr() as *mut u8,
                                (*(*link).ap).print_id,
                                (*link).pmp,
                                nr_unknown
                            );
                        }
                    } else {
                        unsafe {
                            printk!(
                                c"\x014ata%u: link online but %d devices misclassified, device detection might fail\n"
                                    .as_ptr() as *mut u8,
                                (*(*link).ap).print_id,
                                nr_unknown
                            );
                        }
                    }
                }
                // reset successful, schedule revalidation
                ata_eh_done(
                    link,
                    core::ptr::null_mut::<ata_device>(),
                    ATA_EH_RESET as u32,
                );
                if !::slate_support::opaque_is_null(slave) {
                    ata_eh_done(
                        slave,
                        core::ptr::null_mut::<ata_device>(),
                        ATA_EH_RESET as u32,
                    );
                }
                unsafe {
                    (*ehc).last_reset = core::ptr::read_volatile(
                        core::ptr::addr_of!(jiffies),
                    );
                } // update to completion time
                unsafe {
                    (*ehc).i.action |= ATA_EH_REVALIDATE as u32;
                    (*link).lpm_policy = ATA_LPM_UNKNOWN;
                } // reset LPM state
                rc = 0;
                break '__join_28;
            }
            if ata_is_host_link(link as *const ata_link) {
                ata_eh_thaw_port(ap);
                break '__join_28;
            } else {
                break '__join_28;
            }
        }
        // Thaw host port even if reset failed, so that the port
        // can be retried on the next phy event.  This risks
        // repeated EH runs but seems to be a better tradeoff than
        // shutting down a port after a botched hotplug attempt.
        if ata_is_host_link(link as *const ata_link) {
            ata_eh_thaw_port(ap);
        }
        if sata_pmp_attached(unsafe { (*link).ap })
            || !::slate_support::opaque_is_null(unsafe { (*(*link).ap).slave_link }) {
            unsafe {
                printk__4!(
                    c"\x014ata%u.%02u: %s failed\n".as_ptr() as *mut u8,
                    (*(*link).ap).print_id,
                    (*link).pmp,
                    if reset == hardreset {
                        c"hardreset".as_ptr() as *mut u8
                    } else {
                        c"softreset".as_ptr() as *mut u8
                    }
                );
            }
        } else {
            unsafe {
                printk!(
                    c"\x014ata%u: %s failed\n".as_ptr() as *mut u8,
                    (*(*link).ap).print_id,
                    if reset == hardreset {
                        c"hardreset".as_ptr() as *mut u8
                    } else {
                        c"softreset".as_ptr() as *mut u8
                    }
                );
            }
        }
    }
    unsafe {
        (*ehc).i.flags &= !ATA_EHI_HOTPLUGGED as u32;
    } // clear hotplug flag
    if !::slate_support::opaque_is_null(slave) {
        unsafe {
            (*sehc).i.flags &= !ATA_EHI_HOTPLUGGED as u32;
        }
    }
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
        (*ap).pflags &= !ATA_PFLAG_RESETTING as u32;
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
    rc
}

fn ata_eh_pull_park_action(ap: *mut ata_port) {
    let mut link: *mut ata_link = core::ptr::null_mut();
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut flags: u64 = 0;
    // This function can be thought of as an extended version of
    // ata_eh_about_to_do() specially crafted to accommodate the
    // requirements of ATA_EH_PARK handling. Since the EH thread
    // does not leave the do {} while () loop in ata_eh_recover as
    // long as the timeout for a park request to *one* device on
    // the port has not expired, and since we still want to pick
    // up park requests to other devices on the same port or
    // timeout updates for the same device, we have to pull
    // ATA_EH_PARK actions from eh_info into eh_context.i
    // ourselves at the beginning of each pass over the loop.
    //
    // Additionally, all write accesses to &ap->park_req_pending
    // through reinit_completion() (see below) or complete_all()
    // (see ata_scsi_park_store()) are protected by the host lock.
    // As a result we have that park_req_pending.done is zero on
    // exit from this function, i.e. when ATA_EH_PARK actions for
    // *all* devices on port ap have been pulled into the
    // respective eh_context structs. If, and only if,
    // park_req_pending.done is non-zero by the time we reach
    // wait_for_completion_timeout(), another ATA_EH_PARK action
    // has been scheduled for at least one of the devices on port
    // ap and we have to cycle over the do {} while () loop in
    // ata_eh_recover() again.
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
    }
    reinit_completion(unsafe { core::ptr::addr_of_mut!((*ap).park_req_pending) });
    link = unsafe {
        ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_EDGE)
    };
    while !::slate_support::opaque_is_null(link) {
        dev = unsafe {
            ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
        };
        while !::slate_support::opaque_is_null(dev) {
            let ehi: *mut ata_eh_info = unsafe {
                core::ptr::addr_of_mut!((*link).eh_info)
            };
            unsafe {
                *(*link).eh_context.i.dev_action
                    .as_mut_ptr()
                    .wrapping_offset((*dev).devno as isize) |= *(*ehi).dev_action
                    .as_mut_ptr()
                    .wrapping_offset((*dev).devno as isize) & (ATA_EH_PARK as u32);
            }
            ata_eh_clear_action(link, dev, ehi, ATA_EH_PARK as u32);
            dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
        }
        link = unsafe { ata_link_next(link, ap, ATA_LITER_EDGE) };
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
}

fn ata_eh_park_issue_cmd(dev: *mut ata_device, park: i32) {
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*(*dev).link).eh_context)
    };
    let mut tf: ata_taskfile = ata_taskfile::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tf) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut err_mask: u32 = 0;
    ata_tf_init(dev, core::ptr::addr_of_mut!(tf));
    if park != 0 {
        unsafe {
            (*ehc).unloaded_mask |= (1i32 << (*dev).devno) as u32;
        }
        tf.__slate_anon_14.command = ATA_CMD_IDLEIMMEDIATE as u8;
        tf.__slate_anon_8.feature = 0x44;
        tf.lbal = 0x4c;
        tf.lbam = 0x4e;
        tf.lbah = 0x55;
    } else {
        unsafe {
            (*ehc).unloaded_mask &= !(1i32 << (*dev).devno) as u32;
        }
        tf.__slate_anon_14.command = ATA_CMD_CHK_POWER as u8;
    }
    tf.flags |= (ATA_TFLAG_DEVICE | ATA_TFLAG_ISADDR) as u64;
    tf.protocol = ATA_PROT_NODATA as u8;
    err_mask = unsafe {
        ata_exec_internal(
            dev,
            core::ptr::addr_of_mut!(tf),
            core::ptr::null::<u8>(),
            DMA_NONE,
            core::ptr::null_mut::<()>(),
            0u32,
            0u32,
        )
    };
    if park != 0 && (err_mask != 0 || (tf.lbal as i32) != 0xc4) {
        unsafe {
            printk!(
                c"\x013ata%u.%02u: head unload failed!\n".as_ptr() as *mut u8,
                (*(*(*dev).link).ap).print_id,
                ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno)
            );
            (*ehc).unloaded_mask &= !(1i32 << (*dev).devno) as u32;
        }
    }
}

fn ata_eh_revalidate_and_attach(
    link: *mut ata_link,
    r_failed_dev: *mut *mut ata_device,
) -> i32 {
    let ap: *mut ata_port = unsafe { (*link).ap };
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*link).eh_context)
    };
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut new_mask: u32 = 0;
    let mut flags: u64 = 0;
    let mut rc: i32 = 0;
    // For PATA drive side cable detection to work, IDENTIFY must
    // be done backwards such that PDIAG- is released by the slave
    // device before the master device is identified.
    '__slate_break_0: {
        dev = unsafe {
            ata_dev_next(
                core::ptr::null_mut::<ata_device>(),
                link,
                ATA_DITER_ALL_REVERSE,
            )
        };
        while !::slate_support::opaque_is_null(dev) {
            let action: u32 = ata_eh_dev_action(dev);
            let mut readid_flags: u32 = 0;
            if (unsafe { (*ehc).i.flags }) & (ATA_EHI_DID_RESET as u32) != 0 {
                readid_flags |= ATA_READID_POSTRESET as u32;
            }
            if action & (ATA_EH_REVALIDATE as u32) != 0
                && ata_dev_enabled(dev as *const ata_device) != 0 {
                let __ret_warn_on: i32 = ((unsafe { (*dev).class })
                    == (ATA_DEV_PMP as u32)) as i32;
                if unlikely__2!(__ret_warn_on) != 0 {
                    let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                    unsafe {
                        core::arch::asm!(
                            "887: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 887b - ., 3; .popsection\n# {0}",
                            const 887i32,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                            sym __slate_asm_string_ata_eh_revalidate_and_attach_1,
                            sym __slate_asm_string_ata_eh_revalidate_and_attach_2,
                            const 3325i32,
                            const 2305i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "888: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 888b - ., 4; .popsection\n# {0}",
                            const 888i32,
                            options(nostack, att_syntax),
                        );
                    }
                }
                (__ret_warn_on != 0) as i64;
                // The link may be in a deep sleep, wake it up.
                //
                // If the link is in deep sleep, ata_phys_link_offline()
                // will return true, causing the revalidation to fail,
                // which leads to a (potentially) needless hard reset.
                //
                // ata_eh_recover() will later restore the link policy
                // to ap->target_lpm_policy after revalidation is done.
                if (unsafe { (*link).lpm_policy }) > ATA_LPM_MAX_POWER {
                    rc = ata_eh_link_set_lpm(link, ATA_LPM_MAX_POWER, r_failed_dev);
                    if rc != 0 {
                        break '__slate_break_0;
                    }
                }
                if !ata_eh_link_established(unsafe { ata_dev_phys_link(dev) }) {
                    rc = EIO.wrapping_neg();
                    break '__slate_break_0;
                }
                ata_eh_about_to_do(link, dev, ATA_EH_REVALIDATE as u32);
                rc = unsafe {
                    ata_dev_revalidate(
                        dev,
                        *(*ehc).classes
                            .as_mut_ptr()
                            .wrapping_offset((*dev).devno as isize),
                        readid_flags,
                    )
                };
                if rc != 0 {
                    break '__slate_break_0;
                }
                ata_eh_done(link, dev, ATA_EH_REVALIDATE as u32);
                // Configuration may have changed, reconfigure
                // transfer mode.
                unsafe {
                    (*ehc).i.flags |= ATA_EHI_SETMODE as u32;
                }
                // schedule the scsi_rescan_device() here
                schedule_delayed_work(
                    unsafe { core::ptr::addr_of_mut!((*ap).scsi_rescan_task) },
                    0u64,
                );
            } else {
                if (unsafe { (*dev).class }) == (ATA_DEV_UNKNOWN as u32)
                    && (unsafe {
                        *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize)
                    }) != 0
                    && ata_class_enabled(
                        unsafe {
                            *(*ehc).classes
                                .as_mut_ptr()
                                .wrapping_offset((*dev).devno as isize)
                        },
                    ) != 0 {
                    // Temporarily set dev->class, it will be
                    // permanently set once all configurations are
                    // complete.  This is necessary because new
                    // device configuration is done in two
                    // separate loops.
                    unsafe {
                        (*dev).class = *(*ehc).classes
                            .as_mut_ptr()
                            .wrapping_offset((*dev).devno as isize);
                    }
                    if (unsafe { (*dev).class }) == (ATA_DEV_PMP as u32) {
                        rc = unsafe { sata_pmp_attach(dev) };
                    } else {
                        rc = unsafe {
                            ata_dev_read_id(
                                dev,
                                core::ptr::addr_of_mut!((*dev).class),
                                readid_flags,
                                (*dev).__slate_anon_26.id.as_mut_ptr(),
                            )
                        };
                    }
                    // read_id might have changed class, store and reset
                    unsafe {
                        *(*ehc).classes
                            .as_mut_ptr()
                            .wrapping_offset((*dev).devno as isize) = (*dev).class;
                        (*dev).class = ATA_DEV_UNKNOWN as u32;
                    }
                    match rc {
                        0 => {
                            ata_ering_clear(
                                unsafe { core::ptr::addr_of_mut!((*dev).ering) },
                            ); // clear error info accumulated during probe
                            new_mask |= (1i32 << unsafe { (*dev).devno }) as u32;
                        }
                        -2 => {
                            ata_eh_thaw_port(ap);
                            // IDENTIFY was issued to non-existent
                            // device.  No need to reset.  Just
                            // thaw and ignore the device.
                        }
                        _ => {
                            break '__slate_break_0;
                        }
                    }
                }
            }
            dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL_REVERSE) };
        }
        // PDIAG- should have been released, ask cable type if post-reset
        if (unsafe { (*ehc).i.flags }) & (ATA_EHI_DID_RESET as u32) != 0
            && ata_is_host_link(link as *const ata_link) {
            if (unsafe { (*(*ap).ops).cable_detect }) != None {
                unsafe {
                    (*ap).cbl = (*(*ap).ops).cable_detect.unwrap()(ap) as u32;
                }
            }
            unsafe { ata_force_cbl(ap) };
        }
        // Configure new devices forward such that user doesn't see
        // device detection messages backwards.
        dev = unsafe {
            ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
        };
        while !::slate_support::opaque_is_null(dev) {
            if new_mask & ((1i32 << unsafe { (*dev).devno }) as u32) != 0 {
                unsafe {
                    (*dev).class = *(*ehc).classes
                        .as_mut_ptr()
                        .wrapping_offset((*dev).devno as isize);
                }
                if (unsafe { (*dev).class }) != (ATA_DEV_PMP as u32) {
                    unsafe {
                        (*ehc).i.flags |= ATA_EHI_PRINTINFO as u32;
                    }
                    rc = unsafe { ata_dev_configure(dev) };
                    unsafe {
                        (*ehc).i.flags &= !ATA_EHI_PRINTINFO as u32;
                    }
                    if rc != 0 {
                        unsafe {
                            (*dev).class = ATA_DEV_UNKNOWN as u32;
                        }
                        break '__slate_break_0;
                    }
                    unsafe {
                        spin_lock_irqsave!((*ap).lock, flags);
                        (*ap).pflags |= ATA_PFLAG_SCSI_HOTPLUG as u32;
                    }
                    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
                    // new device discovered, configure xfermode
                    unsafe {
                        (*ehc).i.flags |= ATA_EHI_SETMODE as u32;
                    }
                }
            }
            dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
        }
        return 0;
    }
    unsafe {
        (*dev).flags &= !ATA_DFLAG_RESUMING as u64;
        *r_failed_dev = dev;
    }
    rc
}

/// ata_eh_set_mode - Program timings and issue SET FEATURES - XFER
/// @link: link on which timings will be programmed
/// @r_failed_dev: out parameter for failed device
///
/// Set ATA device disk transfer mode (PIO3, UDMA6, etc.).  If
/// ata_eh_set_mode() fails, pointer to the failing device is
/// returned in @r_failed_dev.
///
/// LOCKING:
/// PCI/etc. bus probe sem.
///
/// RETURNS:
/// 0 on success, negative errno otherwise
fn ata_eh_set_mode(link: *mut ata_link, r_failed_dev: *mut *mut ata_device) -> i32 {
    let ap: *mut ata_port = unsafe { (*link).ap };
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut rc: i32 = 0;
    // if data transfer is verified, clear DUBIOUS_XFER on ering top
    dev = unsafe {
        ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ENABLED)
    };
    while !::slate_support::opaque_is_null(dev) {
        if (unsafe { (*dev).flags }) & (ATA_DFLAG_DUBIOUS_XFER as u64) == 0 {
            let mut ent: *mut ata_ering_entry = core::ptr::null_mut();
            ent = ata_ering_top(unsafe { core::ptr::addr_of_mut!((*dev).ering) });
            if !::slate_support::opaque_is_null(ent) {
                unsafe {
                    (*ent).eflags &= !ATA_EFLAG_DUBIOUS_XFER as u32;
                }
            }
        }
        dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ENABLED) };
    }
    // has private set_mode?
    if (unsafe { (*(*ap).ops).set_mode }) != None {
        rc = unsafe { (*(*ap).ops).set_mode.unwrap()(link, r_failed_dev) };
    } else {
        rc = unsafe { ata_set_mode(link, r_failed_dev) };
    }
    // if transfer mode has changed, set DUBIOUS_XFER on device
    dev = unsafe {
        ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ENABLED)
    };
    while !::slate_support::opaque_is_null(dev) {
        let ehc: *mut ata_eh_context = unsafe {
            core::ptr::addr_of_mut!((*link).eh_context)
        };
        let saved_xfer_mode: u8 = unsafe {
            *(*ehc).saved_xfer_mode.as_mut_ptr().wrapping_offset((*dev).devno as isize)
        };
        let saved_ncq: u8 = ((unsafe { (*ehc).saved_ncq_enabled })
            & ((1i32 << unsafe { (*dev).devno }) as u32) != 0) as u8;
        if (unsafe { (*dev).xfer_mode as i32 }) != (saved_xfer_mode as i32)
            || (ata_ncq_enabled(dev) as i32) != (saved_ncq as i32) {
            unsafe {
                (*dev).flags |= ATA_DFLAG_DUBIOUS_XFER as u64;
            }
        }
        dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ENABLED) };
    }
    rc
}

/// atapi_eh_clear_ua - Clear ATAPI UNIT ATTENTION after reset
/// @dev: ATAPI device to clear UA for
///
/// Resets and other operations can make an ATAPI device raise
/// UNIT ATTENTION which causes the next operation to fail.  This
/// function clears UA.
///
/// LOCKING:
/// EH context (may sleep).
///
/// RETURNS:
/// 0 on success, -errno on failure.
fn atapi_eh_clear_ua(dev: *mut ata_device) -> i32 {
    for i in 0..ATA_EH_UA_TRIES {
        let sense_buffer: *mut u8 = unsafe { (*dev).sector_buf.as_mut_ptr() };
        let mut sense_key: u8 = 0;
        let mut err_mask: u32 = 0;
        err_mask = atapi_eh_tur(dev, core::ptr::addr_of_mut!(sense_key));
        if err_mask != 0 && err_mask != AC_ERR_DEV {
            unsafe {
                printk__4!(
                    c"\x014ata%u.%02u: TEST_UNIT_READY failed (err_mask=0x%x)\n".as_ptr()
                        as *mut u8,
                    (*(*(*dev).link).ap).print_id,
                    ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno),
                    err_mask
                );
            }
            return EIO.wrapping_neg();
        }
        if err_mask == 0 || (sense_key as i32) != UNIT_ATTENTION {
            return 0;
        }
        err_mask = atapi_eh_request_sense(dev, sense_buffer, sense_key);
        if err_mask != 0 {
            unsafe {
                printk__4!(
                    c"\x014ata%u.%02u: failed to clear UNIT ATTENTION (err_mask=0x%x)\n"
                        .as_ptr() as *mut u8,
                    (*(*(*dev).link).ap).print_id,
                    ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno),
                    err_mask
                );
            }
            return EIO.wrapping_neg();
        }
    }
    unsafe {
        printk__4!(
            c"\x014ata%u.%02u: UNIT ATTENTION persists after %d tries\n".as_ptr()
                as *mut u8,
            (*(*(*dev).link).ap).print_id,
            ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno),
            ATA_EH_UA_TRIES
        );
    }
    0
}

// ata_eh_maybe_retry_flush - Retry FLUSH if necessary
// @dev: ATA device which may need FLUSH retry
//
// If @dev failed FLUSH, it needs to be reported upper layer
// immediately as it means that @dev failed to remap and already
// lost at least a sector and further FLUSH retrials won't make
// any difference to the lost sector.  However, if FLUSH failed
// for other reasons, for example transmission error, FLUSH needs
// to be retried.
//
// This function determines whether FLUSH failure retry is
// necessary and performs it if so.
//
// RETURNS:
// 0 if EH can continue, -errno if EH needs to be repeated.
fn ata_eh_maybe_retry_flush(dev: *mut ata_device) -> i32 {
    let link: *mut ata_link = unsafe { (*dev).link };
    let ap: *mut ata_port = unsafe { (*link).ap };
    let mut qc: *mut ata_queued_cmd = core::ptr::null_mut();
    let mut tf: ata_taskfile = ata_taskfile::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tf) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut err_mask: u32 = 0;
    let mut rc: i32 = 0;
    // did flush fail for this device?
    if !ata_tag_valid(unsafe { (*link).active_tag }) {
        return 0;
    }
    qc = __ata_qc_from_tag(ap, unsafe { (*link).active_tag });
    if (unsafe { (*qc).dev }) != dev
        || (unsafe { (*qc).tf.__slate_anon_14.command as i32 }) != ATA_CMD_FLUSH_EXT
            && (unsafe { (*qc).tf.__slate_anon_14.command as i32 }) != ATA_CMD_FLUSH {
        return 0;
    }
    // if the device failed it, it should be reported to upper layers
    if (unsafe { (*qc).err_mask }) & AC_ERR_DEV != 0 {
        return 0;
    }
    // flush failed for some other reason, give it another shot
    ata_tf_init(dev, core::ptr::addr_of_mut!(tf));
    tf.__slate_anon_14.command = unsafe { (*qc).tf.__slate_anon_14.command };
    tf.flags |= ATA_TFLAG_DEVICE as u64;
    tf.protocol = ATA_PROT_NODATA as u8;
    unsafe {
        printk__5!(
            c"\x014ata%u.%02u: retrying FLUSH 0x%x Emask 0x%x\n".as_ptr() as *mut u8,
            (*(*(*dev).link).ap).print_id,
            ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno),
            tf.__slate_anon_14.command as i32,
            (*qc).err_mask
        );
    }
    err_mask = unsafe {
        ata_exec_internal(
            dev,
            core::ptr::addr_of_mut!(tf),
            core::ptr::null::<u8>(),
            DMA_NONE,
            core::ptr::null_mut::<()>(),
            0u32,
            0u32,
        )
    };
    if err_mask == 0 {
        // FLUSH is complete but there's no way to
        // successfully complete a failed command from EH.
        // Making sure retry is allowed at least once and
        // retrying it should do the trick - whatever was in
        // the cache is already on the platter and this won't
        // cause infinite loop.
        let mut __v1: i32;
        let __UNIQUE_ID_x__889: i32 = unsafe { (*(*qc).scsicmd).allowed };
        let __UNIQUE_ID_y__890: i32 = 1;
        if __types_ok!(__UNIQUE_ID_x__889, __UNIQUE_ID_y__890) == 0 {
            unsafe { __compiletime_assert_891() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = if __UNIQUE_ID_x__889 > __UNIQUE_ID_y__890 {
            __UNIQUE_ID_x__889
        } else {
            __UNIQUE_ID_y__890
        };
        unsafe {
            (*(*qc).scsicmd).allowed = __v1;
        }
    } else {
        unsafe {
            printk__4!(
                c"\x014ata%u.%02u: FLUSH failed Emask 0x%x\n".as_ptr() as *mut u8,
                (*(*(*dev).link).ap).print_id,
                ((*(*dev).link).pmp as u32).wrapping_add((*dev).devno),
                err_mask
            );
        }
        rc = EIO.wrapping_neg();
        // if device failed it, report it to upper layers
        if err_mask & AC_ERR_DEV != 0 {
            unsafe {
                (*qc).err_mask |= AC_ERR_DEV;
                (*qc).result_tf = tf;
            }
            if !ata_port_is_frozen(ap as *const ata_port) {
                rc = 0;
            }
        }
    }
    rc
}

#[unsafe(no_mangle)]
extern "C" fn ata_link_nr_enabled(link: *mut ata_link) -> i32 {
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut cnt: i32 = 0;
    dev = unsafe {
        ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ENABLED)
    };
    while !::slate_support::opaque_is_null(dev) {
        cnt = cnt.wrapping_add(1);
        dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ENABLED) };
    }
    cnt
}

fn ata_link_nr_vacant(link: *mut ata_link) -> i32 {
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut cnt: i32 = 0;
    dev = unsafe {
        ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
    };
    while !::slate_support::opaque_is_null(dev) {
        if (unsafe { (*dev).class }) == (ATA_DEV_UNKNOWN as u32) {
            cnt = cnt.wrapping_add(1);
        }
        dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
    }
    cnt
}

fn ata_eh_skip_recovery(link: *mut ata_link) -> i32 {
    let ap: *mut ata_port = unsafe { (*link).ap };
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*link).eh_context)
    };
    let mut dev: *mut ata_device = core::ptr::null_mut();
    // skip disabled links
    if (unsafe { (*link).flags }) & (ATA_LFLAG_DISABLED as u32) != 0 {
        return 1;
    }
    // skip if explicitly requested
    if (unsafe { (*ehc).i.flags }) & (ATA_EHI_NO_RECOVERY as u32) != 0 {
        return 1;
    }
    // thaw frozen port and recover failed devices
    if ata_port_is_frozen(ap as *const ata_port) || ata_link_nr_enabled(link) != 0 {
        return 0;
    }
    // reset at least once if reset is requested
    if (unsafe { (*ehc).i.action }) & (ATA_EH_RESET as u32) != 0
        && (unsafe { (*ehc).i.flags }) & (ATA_EHI_DID_RESET as u32) == 0 {
        return 0;
    }
    // skip if class codes for all vacant slots are ATA_DEV_NONE
    dev = unsafe {
        ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
    };
    while !::slate_support::opaque_is_null(dev) {
        if (unsafe { (*dev).class }) == (ATA_DEV_UNKNOWN as u32)
            && (unsafe {
                *(*ehc).classes.as_mut_ptr().wrapping_offset((*dev).devno as isize)
            }) != (ATA_DEV_NONE as u32) {
            return 0;
        }
        dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
    }
    1
}

#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_count_probe_trials_cb")]
extern "C" fn ata_count_probe_trials_cb(
    ent: *mut ata_ering_entry,
    void_arg: *mut (),
) -> i32 {
    let interval: u64 = msecs_to_jiffies(ATA_EH_PROBE_TRIAL_INTERVAL as u32);
    let now: u64 = get_jiffies_64();
    let trials: *mut i32 = void_arg as *mut i32;
    let __v0: bool = if (unsafe { (*ent).eflags }) & (ATA_EFLAG_OLD_ER as u32) != 0 {
        true
    } else {
        let __v1: u64 = unsafe { (*ent).timestamp };
        let mut __v2: u64;
        let __UNIQUE_ID_x__892: u64 = now;
        let __UNIQUE_ID_y__893: u64 = interval;
        if __types_ok__3!(__UNIQUE_ID_x__892, __UNIQUE_ID_y__893) == 0 {
            unsafe { __compiletime_assert_894() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = if __UNIQUE_ID_x__892 < __UNIQUE_ID_y__893 {
            __UNIQUE_ID_x__892
        } else {
            __UNIQUE_ID_y__893
        };
        __v1 < now.wrapping_sub(__v2)
    };
    if __v0 {
        return -1;
    }
    unsafe {
        *trials = (*trials).wrapping_add(1);
    }
    0
}

fn ata_eh_schedule_probe(dev: *mut ata_device) -> i32 {
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*(*dev).link).eh_context)
    };
    let link: *mut ata_link = unsafe { ata_dev_phys_link(dev) };
    let mut trials: i32 = 0;
    if (unsafe { (*ehc).i.probe_mask }) & ((1i32 << unsafe { (*dev).devno }) as u32) == 0
        || (unsafe { (*ehc).did_probe_mask })
            & ((1i32 << unsafe { (*dev).devno }) as u32) != 0 {
        return 0;
    }
    ata_eh_detach_dev(dev);
    unsafe { ata_dev_init(dev) };
    unsafe {
        (*ehc).did_probe_mask |= (1i32 << (*dev).devno) as u32;
        (*ehc).i.action |= ATA_EH_RESET as u32;
        *(*ehc).saved_xfer_mode.as_mut_ptr().wrapping_offset((*dev).devno as isize) = 0;
        (*ehc).saved_ncq_enabled &= !(1i32 << (*dev).devno) as u32;
    }
    // the link maybe in a deep sleep, wake it up
    if (unsafe { (*link).lpm_policy }) > ATA_LPM_MAX_POWER {
        if ata_is_host_link(link as *const ata_link) {
            unsafe {
                (*(*(*link).ap).ops).set_lpm
                    .unwrap()(link, ATA_LPM_MAX_POWER, ATA_LPM_EMPTY)
            };
        } else {
            unsafe { sata_pmp_set_lpm(link, ATA_LPM_MAX_POWER, ATA_LPM_EMPTY) };
        }
    }
    // Record and count probe trials on the ering.  The specific
    // error mask used is irrelevant.  Because a successful device
    // detection clears the ering, this count accumulates only if
    // there are consecutive failed probes.
    //
    // If the count is equal to or higher than ATA_EH_PROBE_TRIALS
    // in the last ATA_EH_PROBE_TRIAL_INTERVAL, link speed is
    // forced to 1.5Gbps.
    //
    // This is to work around cases where failed link speed
    // negotiation results in device misdetection leading to
    // infinite DEVXCHG or PHRDY CHG events.
    ata_ering_record(
        unsafe { core::ptr::addr_of_mut!((*dev).ering) },
        0u32,
        AC_ERR_OTHER,
    );
    ata_ering_map(
        unsafe { core::ptr::addr_of_mut!((*dev).ering) },
        Some(ata_count_probe_trials_cb),
        core::ptr::addr_of_mut!(trials) as *mut (),
    );
    if trials > ATA_EH_PROBE_TRIALS {
        unsafe { sata_down_spd_limit(link, 1u32) };
    }
    1
}

fn ata_eh_handle_dev_fail(dev: *mut ata_device, err: i32) -> i32 {
    let ehc: *mut ata_eh_context = unsafe {
        core::ptr::addr_of_mut!((*(*dev).link).eh_context)
    };
    // -EAGAIN from EH routine indicates retry without prejudice.
    // The requester is responsible for ensuring forward progress.
    if err != EAGAIN.wrapping_neg() {
        unsafe {
            *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize) = (*(*ehc).tries
                    .as_mut_ptr()
                    .wrapping_offset((*dev).devno as isize))
                .wrapping_sub(1);
        }
    }
    match err {
        -19 => {
            unsafe {
                (*ehc).i.probe_mask |= (1i32 << (*dev).devno) as u32;
            } // device missing or wrong IDENTIFY data, schedule probing
            let mut __t1: i32;
            let __UNIQUE_ID_x__895: i32 = unsafe {
                *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize)
            };
            let __UNIQUE_ID_y__896: i32 = 1;
            if __types_ok!(__UNIQUE_ID_x__895, __UNIQUE_ID_y__896) == 0 {
                unsafe { __compiletime_assert_897() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __t1 = if __UNIQUE_ID_x__895 < __UNIQUE_ID_y__896 {
                __UNIQUE_ID_x__895
            } else {
                __UNIQUE_ID_y__896
            };
            unsafe {
                *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize) = __t1;
            } // give it just one more chance
            if (unsafe {
                *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize)
            }) == 1 {
                // This is the last chance, better to slow
                // down than lose it.
                unsafe { sata_down_spd_limit(ata_dev_phys_link(dev), 0u32) };
                if (unsafe { (*dev).pio_mode as i32 }) > XFER_PIO_0 {
                    unsafe { ata_down_xfermask_limit(dev, ATA_DNXFER_PIO as u32) };
                }
            }
        }
        -22 => {
            let mut __v0: i32;
            let __UNIQUE_ID_x__895: i32 = unsafe {
                *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize)
            };
            let __UNIQUE_ID_y__896: i32 = 1;
            if __types_ok!(__UNIQUE_ID_x__895, __UNIQUE_ID_y__896) == 0 {
                unsafe { __compiletime_assert_897() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v0 = if __UNIQUE_ID_x__895 < __UNIQUE_ID_y__896 {
                __UNIQUE_ID_x__895
            } else {
                __UNIQUE_ID_y__896
            };
            unsafe {
                *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize) = __v0;
            } // give it just one more chance
            if (unsafe {
                *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize)
            }) == 1 {
                // This is the last chance, better to slow
                // down than lose it.
                unsafe { sata_down_spd_limit(ata_dev_phys_link(dev), 0u32) };
                if (unsafe { (*dev).pio_mode as i32 }) > XFER_PIO_0 {
                    unsafe { ata_down_xfermask_limit(dev, ATA_DNXFER_PIO as u32) };
                }
            }
        }
        -5 => {
            if (unsafe {
                *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize)
            }) == 1 {
                // This is the last chance, better to slow
                // down than lose it.
                unsafe { sata_down_spd_limit(ata_dev_phys_link(dev), 0u32) };
                if (unsafe { (*dev).pio_mode as i32 }) > XFER_PIO_0 {
                    unsafe { ata_down_xfermask_limit(dev, ATA_DNXFER_PIO as u32) };
                }
            }
        }
        _ => {}
    }
    if ata_dev_enabled(dev as *const ata_device) != 0
        && (unsafe { *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize) })
            == 0 {
        // disable device if it has used up all its chances
        ata_dev_disable(dev);
        // detach if offline
        if unsafe { ata_phys_link_offline(ata_dev_phys_link(dev)) } {
            ata_eh_detach_dev(dev);
        }
        // schedule probe if necessary
        if ata_eh_schedule_probe(dev) != 0 {
            unsafe {
                *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize) = ATA_EH_DEV_TRIES;
            }
            unsafe {
                memset(
                    (*(*ehc).cmd_timeout_idx
                            .as_mut_ptr()
                            .wrapping_offset((*dev).devno as isize))
                        .as_mut_ptr() as *mut (),
                    0i32,
                    core::mem::size_of::<[i32; 9]>() as u64,
                )
            };
        }
        return 1;
    } else {
        unsafe {
            (*ehc).i.action |= ATA_EH_RESET as u32;
        }
        return 0;
    }
}

/// ata_eh_recover - recover host port after error
/// @ap: host port to recover
/// @reset_ops: The set of reset operations to use
/// @r_failed_link: out parameter for failed link
///
/// This is the alpha and omega, eum and yang, heart and soul of
/// libata exception handling.  On entry, actions required to
/// recover each link and hotplug requests are recorded in the
/// link's eh_context.  This function executes all the operations
/// with appropriate retrials and fallbacks to resurrect failed
/// devices, detach goners and greet newcomers.
///
/// LOCKING:
/// Kernel thread context (may sleep).
///
/// RETURNS:
/// 0 on success, -errno on failure.
#[unsafe(no_mangle)]
extern "C" fn ata_eh_recover(
    ap: *mut ata_port,
    reset_ops: *mut ata_reset_operations,
    r_failed_link: *mut *mut ata_link,
) -> i32 {
    let mut link: *mut ata_link = core::ptr::null_mut();
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut rc: i32 = 0;
    let mut nr_fails: i32 = 0;
    let mut flags: u64 = 0;
    let mut deadline: u64 = 0;
    // prep for recovery
    link = unsafe {
        ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_EDGE)
    };
    while !::slate_support::opaque_is_null(link) {
        let ehc: *mut ata_eh_context = unsafe {
            core::ptr::addr_of_mut!((*link).eh_context)
        };
        // re-enable link?
        if (unsafe { (*ehc).i.action }) & (ATA_EH_ENABLE_LINK as u32) != 0 {
            ata_eh_about_to_do(
                link,
                core::ptr::null_mut::<ata_device>(),
                ATA_EH_ENABLE_LINK as u32,
            );
            unsafe {
                spin_lock_irqsave!((*ap).lock, flags);
                (*link).flags &= !ATA_LFLAG_DISABLED as u32;
            }
            spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
            ata_eh_done(
                link,
                core::ptr::null_mut::<ata_device>(),
                ATA_EH_ENABLE_LINK as u32,
            );
        }
        dev = unsafe {
            ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
        };
        while !::slate_support::opaque_is_null(dev) {
            if (unsafe { (*link).flags }) & (ATA_LFLAG_NO_RETRY as u32) != 0 {
                unsafe {
                    *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize) = 1;
                }
            } else {
                unsafe {
                    *(*ehc).tries.as_mut_ptr().wrapping_offset((*dev).devno as isize) = ATA_EH_DEV_TRIES;
                }
            }
            // collect port action mask recorded in dev actions
            unsafe {
                (*ehc).i.action |= *(*ehc).i.dev_action
                    .as_mut_ptr()
                    .wrapping_offset((*dev).devno as isize)
                    & (!ATA_EH_PERDEV_MASK as u32);
                *(*ehc).i.dev_action
                    .as_mut_ptr()
                    .wrapping_offset((*dev).devno as isize) &= ATA_EH_PERDEV_MASK as u32;
            }
            // process hotplug request
            if (unsafe { (*dev).flags }) & (ATA_DFLAG_DETACH as u64) != 0 {
                ata_eh_detach_dev(dev);
            }
            // schedule probe if necessary
            if ata_dev_enabled(dev as *const ata_device) == 0 {
                ata_eh_schedule_probe(dev);
            }
            dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
        }
        link = unsafe { ata_link_next(link, ap, ATA_LITER_EDGE) };
    }
    '__slate_break_3: loop {
        rc = 0;
        // if UNLOADING, finish immediately
        if (unsafe { (*ap).pflags }) & (ATA_PFLAG_UNLOADING as u32) != 0 {
            break '__slate_break_3;
        }
        // prep for EH
        link = unsafe {
            ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_EDGE)
        };
        while !::slate_support::opaque_is_null(link) {
            let ehc: *mut ata_eh_context = unsafe {
                core::ptr::addr_of_mut!((*link).eh_context)
            };
            // skip EH if possible.
            if ata_eh_skip_recovery(link) != 0 {
                unsafe {
                    (*ehc).i.action = 0;
                }
            }
            dev = unsafe {
                ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
            };
            while !::slate_support::opaque_is_null(dev) {
                unsafe {
                    *(*ehc).classes
                        .as_mut_ptr()
                        .wrapping_offset((*dev).devno as isize) = ATA_DEV_UNKNOWN as u32;
                }
                dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
            }
            link = unsafe { ata_link_next(link, ap, ATA_LITER_EDGE) };
        }
        // reset
        link = unsafe {
            ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_EDGE)
        };
        while !::slate_support::opaque_is_null(link) {
            let ehc: *mut ata_eh_context = unsafe {
                core::ptr::addr_of_mut!((*link).eh_context)
            };
            if (unsafe { (*ehc).i.action }) & (ATA_EH_RESET as u32) != 0 {
                rc = ata_eh_reset(ap, link, ata_link_nr_vacant(link), reset_ops);
                if rc != 0 {
                    if sata_pmp_attached(unsafe { (*link).ap })
                        || !::slate_support::opaque_is_null(
                            unsafe { (*(*link).ap).slave_link },
                        ) {
                        unsafe {
                            printk!(
                                c"\x013ata%u.%02u: reset failed, giving up\n".as_ptr()
                                    as *mut u8,
                                (*(*link).ap).print_id,
                                (*link).pmp
                            );
                        }
                    } else {
                        unsafe {
                            printk__3!(
                                c"\x013ata%u: reset failed, giving up\n".as_ptr()
                                    as *mut u8,
                                (*(*link).ap).print_id
                            );
                        }
                    }
                    break '__slate_break_3;
                }
            }
            link = unsafe { ata_link_next(link, ap, ATA_LITER_EDGE) };
        }
        loop {
            let mut now: u64 = 0;
            // clears ATA_EH_PARK in eh_info and resets
            // ap->park_req_pending
            ata_eh_pull_park_action(ap);
            deadline = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(jiffies)) };
            link = unsafe {
                ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_EDGE)
            };
            while !::slate_support::opaque_is_null(link) {
                dev = unsafe {
                    ata_dev_next(
                        core::ptr::null_mut::<ata_device>(),
                        link,
                        ATA_DITER_ALL,
                    )
                };
                while !::slate_support::opaque_is_null(dev) {
                    '__slate_continue_9: {
                        let ehc: *mut ata_eh_context = unsafe {
                            core::ptr::addr_of_mut!((*link).eh_context)
                        };
                        let mut tmp: u64 = 0;
                        if !((unsafe { (*dev).class }) != (ATA_DEV_ATA as u32)
                            && (unsafe { (*dev).class }) != (ATA_DEV_ZAC as u32)) {
                            if (unsafe {
                                *(*ehc).i.dev_action
                                    .as_mut_ptr()
                                    .wrapping_offset((*dev).devno as isize)
                            }) & (ATA_EH_PARK as u32) != 0 {
                                tmp = unsafe { (*dev).unpark_deadline };
                                if time_before!(deadline, tmp) {
                                    deadline = tmp;
                                } else {
                                    if unsafe {
                                        time_before_eq!(
                                            tmp,
                                            core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                                        )
                                    } {
                                        break '__slate_continue_9;
                                    }
                                }
                                if (unsafe { (*ehc).unloaded_mask })
                                    & ((1i32 << unsafe { (*dev).devno }) as u32) == 0 {
                                    ata_eh_park_issue_cmd(dev, 1i32);
                                }
                            }
                        }
                    }
                    dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
                }
                link = unsafe { ata_link_next(link, ap, ATA_LITER_EDGE) };
            }
            now = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(jiffies)) };
            if time_before_eq!(deadline, now) {
                break;
            }
            ata_eh_release(ap);
            deadline = unsafe {
                wait_for_completion_timeout(
                    core::ptr::addr_of_mut!((*ap).park_req_pending),
                    deadline.wrapping_sub(now),
                )
            };
            ata_eh_acquire(ap);
            if deadline == 0 {
                break;
            }
        }
        link = unsafe {
            ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_EDGE)
        };
        while !::slate_support::opaque_is_null(link) {
            dev = unsafe {
                ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
            };
            while !::slate_support::opaque_is_null(dev) {
                if (unsafe { (*link).eh_context.unloaded_mask })
                    & ((1i32 << unsafe { (*dev).devno }) as u32) != 0 {
                    ata_eh_park_issue_cmd(dev, 0i32);
                    ata_eh_done(link, dev, ATA_EH_PARK as u32);
                }
                dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
            }
            link = unsafe { ata_link_next(link, ap, ATA_LITER_EDGE) };
        }
        // the rest
        nr_fails = 0;
        link = unsafe {
            ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_PMP_FIRST)
        };
        '__slate_break_27: while !::slate_support::opaque_is_null(link) {
            '__slate_continue_27: {
                let ehc: *mut ata_eh_context = unsafe {
                    core::ptr::addr_of_mut!((*link).eh_context)
                };
                '__slate_break_23: {
                    if !(sata_pmp_attached(ap)
                        && ata_is_host_link(link as *const ata_link)) {
                        // revalidate existing devices and attach new ones
                        rc = ata_eh_revalidate_and_attach(
                            link,
                            core::ptr::addr_of_mut!(dev),
                        );
                        if rc != 0 {
                            break '__slate_break_23;
                        }
                        // if PMP got attached, return, pmp EH will take care of it
                        if (unsafe { (*(*link).device.as_mut_ptr()).class })
                            == (ATA_DEV_PMP as u32) {
                            unsafe {
                                (*ehc).i.action = 0;
                            }
                            return 0;
                        }
                        // configure transfer mode if necessary
                        if (unsafe { (*ehc).i.flags }) & (ATA_EHI_SETMODE as u32) != 0 {
                            rc = ata_eh_set_mode(link, core::ptr::addr_of_mut!(dev));
                            if rc != 0 {
                                break '__slate_break_23;
                            }
                            unsafe {
                                (*ehc).i.flags &= !ATA_EHI_SETMODE as u32;
                            }
                        }
                        // If reset has been issued, clear UA to avoid
                        // disrupting the current users of the device.
                        if (unsafe { (*ehc).i.flags }) & (ATA_EHI_DID_RESET as u32)
                            != 0 {
                            dev = unsafe {
                                ata_dev_next(
                                    core::ptr::null_mut::<ata_device>(),
                                    link,
                                    ATA_DITER_ALL,
                                )
                            };
                            while !::slate_support::opaque_is_null(dev) {
                                if (unsafe { (*dev).class }) == (ATA_DEV_ATAPI as u32) {
                                    rc = atapi_eh_clear_ua(dev);
                                    if rc != 0 {
                                        break '__slate_break_23;
                                    }
                                    if zpodd_dev_enabled(dev) {
                                        zpodd_post_poweron(dev);
                                    }
                                }
                                dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
                            }
                        }
                        // Make sure to transition devices to the active power mode
                        // if needed (e.g. if we were scheduled on system resume).
                        dev = unsafe {
                            ata_dev_next(
                                core::ptr::null_mut::<ata_device>(),
                                link,
                                ATA_DITER_ENABLED,
                            )
                        };
                        while !::slate_support::opaque_is_null(dev) {
                            if (unsafe {
                                *(*ehc).i.dev_action
                                    .as_mut_ptr()
                                    .wrapping_offset((*dev).devno as isize)
                            }) & (ATA_EH_SET_ACTIVE as u32) != 0 {
                                unsafe { ata_dev_power_set_active(dev) };
                                ata_eh_done(link, dev, ATA_EH_SET_ACTIVE as u32);
                            }
                            dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ENABLED) };
                        }
                        // retry flush if necessary
                        dev = unsafe {
                            ata_dev_next(
                                core::ptr::null_mut::<ata_device>(),
                                link,
                                ATA_DITER_ALL,
                            )
                        };
                        while !::slate_support::opaque_is_null(dev) {
                            if !((unsafe { (*dev).class }) != (ATA_DEV_ATA as u32)
                                && (unsafe { (*dev).class }) != (ATA_DEV_ZAC as u32)) {
                                rc = ata_eh_maybe_retry_flush(dev);
                                if rc != 0 {
                                    break '__slate_break_23;
                                }
                            }
                            dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
                        }
                    }
                    if unsafe { (*link).lpm_policy != (*ap).target_lpm_policy } {
                        rc = ata_eh_link_set_lpm(
                            link,
                            unsafe { (*ap).target_lpm_policy },
                            core::ptr::addr_of_mut!(dev),
                        );
                        if rc != 0 {
                            break '__slate_break_23;
                        }
                    } // configure link power saving
                    // this link is okay now
                    unsafe {
                        (*ehc).i.flags = 0;
                    }
                    break '__slate_continue_27;
                }
                nr_fails = nr_fails.wrapping_add(1);
                if !::slate_support::opaque_is_null(dev) {
                    ata_eh_handle_dev_fail(dev, rc);
                }
                if ata_port_is_frozen(ap as *const ata_port) {
                    // PMP reset requires working host port.
                    // Can't retry if it's frozen.
                    if sata_pmp_attached(ap) {
                        break '__slate_break_3;
                    }
                    break '__slate_break_27;
                }
            }
            link = unsafe { ata_link_next(link, ap, ATA_LITER_PMP_FIRST) };
        }
        if nr_fails == 0 {
            break;
        }
    }
    if rc != 0 && !::slate_support::opaque_is_null(r_failed_link) {
        unsafe {
            *r_failed_link = link;
        }
    }
    rc
}

/// ata_eh_finish - finish up EH
/// @ap: host port to finish EH for
///
/// Recovery is complete.  Clean up EH states and retry or finish
/// failed qcs.
///
/// LOCKING:
/// None.
#[unsafe(no_mangle)]
extern "C" fn ata_eh_finish(ap: *mut ata_port) {
    let mut qc: *mut ata_queued_cmd = core::ptr::null_mut();
    let mut tag: i32 = 0;
    // retry or finish qcs
    tag = 0;
    while tag < ATA_MAX_QUEUE
        && {
            let mut __v1: i32;
            qc = __ata_qc_from_tag(ap, tag as u32);
            __v1 = 1i32;
            __v1 != 0
        } {
        if (unsafe { (*qc).flags }) & (ATA_QCFLAG_EH as u64) != 0 {
            if (unsafe { (*qc).err_mask }) != 0 {
                // FIXME: Once EH migration is complete,
                // generate sense data in this function,
                // considering both err_mask and tf.
                if (unsafe { (*qc).flags }) & (ATA_QCFLAG_RETRY as u64) != 0 {
                    // Since qc->err_mask is set, ata_eh_qc_retry()
                    // will not increment scmd->allowed, so upper
                    // layer will only retry the command if it has
                    // not already been retried too many times.
                    ata_eh_qc_retry(qc);
                } else {
                    ata_eh_qc_complete(qc);
                }
            } else {
                if (unsafe { (*qc).flags }) & (ATA_QCFLAG_SENSE_VALID as u64) != 0
                    || (unsafe { (*qc).flags }) & (ATA_QCFLAG_EH_SUCCESS_CMD as u64)
                        != 0 {
                    ata_eh_qc_complete(qc);
                } else {
                    // feed zero TF to sense generation
                    unsafe {
                        memset(
                            core::ptr::addr_of_mut!((*qc).result_tf) as *mut (),
                            0i32,
                            core::mem::size_of::<ata_taskfile>() as u64,
                        )
                    };
                    // Since qc->err_mask is not set,
                    // ata_eh_qc_retry() will increment
                    // scmd->allowed, so upper layer is guaranteed
                    // to retry the command.
                    ata_eh_qc_retry(qc);
                }
            }
        }
        tag = tag.wrapping_add(1);
    }
    // make sure nr_active_links is zero after EH
    let __ret_warn_on: i32 = ((unsafe { (*ap).nr_active_links }) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "898: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 898b - ., 3; .popsection\n# {0}",
                const 898i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_ata_eh_finish_2,
                sym __slate_asm_string_ata_eh_finish_3,
                const 4098i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "899: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 899b - ., 4; .popsection\n# {0}",
                const 899i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        (*ap).nr_active_links = 0;
    }
}

/// ata_std_error_handler - standard error handler
/// @ap: host port to handle error for
///
/// Perform standard error handling sequence.
///
/// LOCKING:
/// Kernel thread context (may sleep).
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.libata_eh.ata_std_error_handler")]
extern "C" fn ata_std_error_handler(ap: *mut ata_port) {
    let reset_ops: *mut ata_reset_operations = unsafe {
        core::ptr::addr_of_mut!((*(*ap).ops).reset)
    };
    let link: *mut ata_link = unsafe { core::ptr::addr_of_mut!((*ap).link) };
    let mut rc: i32 = 0;
    // Ignore built-in hardresets if SCR access is not available
    if (unsafe {
        (*reset_ops).hardreset
            == core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut ata_link, *mut u32, u64) -> i32>>(
                sata_std_hardreset as *const (),
            )
            || (*reset_ops).hardreset
                == core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut ata_link, *mut u32, u64) -> i32>>(
                    sata_sff_hardreset as *const (),
                )
    }) && (unsafe { sata_scr_valid(link) }) == 0 {
        unsafe {
            (*link).flags |= ATA_LFLAG_NO_HRST as u32;
        }
    }
    ata_eh_autopsy(ap);
    ata_eh_report(ap);
    rc = ata_eh_recover(ap, reset_ops, core::ptr::null_mut::<*mut ata_link>());
    if rc != 0 {
        let mut dev: *mut ata_device = core::ptr::null_mut();
        dev = unsafe {
            ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
        };
        while !::slate_support::opaque_is_null(dev) {
            ata_dev_disable(dev);
            dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
        }
    }
    ata_eh_finish(ap);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_ata_std_error_handler_900: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ata_port)>, *mut ()>(
        Some(ata_std_error_handler),
    )
};

/// ata_eh_handle_port_suspend - perform port suspend operation
/// @ap: port to suspend
///
/// Suspend @ap.
///
/// LOCKING:
/// Kernel thread context (may sleep).
fn ata_eh_handle_port_suspend(ap: *mut ata_port) {
    let mut flags: u64 = 0;
    let mut rc: i32 = 0;
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut link: *mut ata_link = core::ptr::null_mut();
    // are we suspending?
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
    }
    if (unsafe { (*ap).pflags }) & (ATA_PFLAG_PM_PENDING as u32) == 0
        || (unsafe { (*ap).pm_mesg.event }) & PM_EVENT_RESUME != 0 {
        spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
        return;
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
    let __ret_warn_on: i32 = ((unsafe { (*ap).pflags }) & (ATA_PFLAG_SUSPENDED as u32)
        != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "901: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 901b - ., 3; .popsection\n# {0}",
                const 901i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_ata_eh_handle_port_suspend_1,
                sym __slate_asm_string_ata_eh_handle_port_suspend_2,
                const 4165i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "902: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 902b - ., 4; .popsection\n# {0}",
                const 902i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // We will reach this point for all of the PM events:
    // PM_EVENT_SUSPEND (if runtime pm, PM_EVENT_AUTO will also be set)
    // PM_EVENT_FREEZE, and PM_EVENT_HIBERNATE.
    //
    // We do not want to perform disk spin down for PM_EVENT_FREEZE.
    // (Spin down will be performed by the subsequent PM_EVENT_HIBERNATE.)
    if (unsafe { (*ap).pm_mesg.event }) & PM_EVENT_FREEZE == 0 {
        // Set all devices attached to the port in standby mode
        link = unsafe {
            ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_HOST_FIRST)
        };
        while !::slate_support::opaque_is_null(link) {
            dev = unsafe {
                ata_dev_next(
                    core::ptr::null_mut::<ata_device>(),
                    link,
                    ATA_DITER_ENABLED,
                )
            };
            while !::slate_support::opaque_is_null(dev) {
                unsafe { ata_dev_power_set_standby(dev) };
                dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ENABLED) };
            }
            link = unsafe { ata_link_next(link, ap, ATA_LITER_HOST_FIRST) };
        }
    }
    // If we have a ZPODD attached, check its zero
    // power ready status before the port is frozen.
    // Only needed for runtime suspend.
    if unsafe { PMSG_IS_AUTO!((*ap).pm_mesg) } {
        dev = unsafe {
            ata_dev_next(
                core::ptr::null_mut::<ata_device>(),
                core::ptr::addr_of_mut!((*ap).link),
                ATA_DITER_ENABLED,
            )
        };
        while !::slate_support::opaque_is_null(dev) {
            if zpodd_dev_enabled(dev) {
                zpodd_on_suspend(dev);
            }
            dev = unsafe {
                ata_dev_next(dev, core::ptr::addr_of_mut!((*ap).link), ATA_DITER_ENABLED)
            };
        }
    }
    // suspend
    ata_eh_freeze_port(ap);
    if (unsafe { (*(*ap).ops).port_suspend }) != None {
        rc = unsafe { (*(*ap).ops).port_suspend.unwrap()(ap, (*ap).pm_mesg) };
    }
    unsafe { ata_acpi_set_state(ap, (*ap).pm_mesg) };
    // update the flags
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
        (*ap).pflags &= !ATA_PFLAG_PM_PENDING as u32;
    }
    if rc == 0 {
        unsafe {
            (*ap).pflags |= ATA_PFLAG_SUSPENDED as u32;
        }
    } else {
        if ata_port_is_frozen(ap as *const ata_port) {
            ata_port_schedule_eh(ap);
        }
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
    return;
}

/// ata_eh_handle_port_resume - perform port resume operation
/// @ap: port to resume
///
/// Resume @ap.
///
/// LOCKING:
/// Kernel thread context (may sleep).
fn ata_eh_handle_port_resume(ap: *mut ata_port) {
    let mut link: *mut ata_link = core::ptr::null_mut();
    let mut dev: *mut ata_device = core::ptr::null_mut();
    let mut flags: u64 = 0;
    // are we resuming?
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
    }
    if (unsafe { (*ap).pflags }) & (ATA_PFLAG_PM_PENDING as u32) == 0
        || (unsafe { (*ap).pm_mesg.event }) & PM_EVENT_RESUME == 0 {
        spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
        return;
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
    let __ret_warn_on: i32 = ((unsafe { (*ap).pflags }) & (ATA_PFLAG_SUSPENDED as u32)
        == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "903: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 903b - ., 3; .popsection\n# {0}",
                const 903i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_ata_eh_handle_port_resume_1,
                sym __slate_asm_string_ata_eh_handle_port_resume_2,
                const 4241i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "904: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 904b - ., 4; .popsection\n# {0}",
                const 904i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // Error timestamps are in jiffies which doesn't run while
    // suspended and PHY events during resume isn't too uncommon.
    // When the two are combined, it can lead to unnecessary speed
    // downs if the machine is suspended and resumed repeatedly.
    // Clear error history.
    link = unsafe {
        ata_link_next(core::ptr::null_mut::<ata_link>(), ap, ATA_LITER_HOST_FIRST)
    };
    while !::slate_support::opaque_is_null(link) {
        dev = unsafe {
            ata_dev_next(core::ptr::null_mut::<ata_device>(), link, ATA_DITER_ALL)
        };
        while !::slate_support::opaque_is_null(dev) {
            ata_ering_clear(unsafe { core::ptr::addr_of_mut!((*dev).ering) });
            dev = unsafe { ata_dev_next(dev, link, ATA_DITER_ALL) };
        }
        link = unsafe { ata_link_next(link, ap, ATA_LITER_HOST_FIRST) };
    }
    unsafe { ata_acpi_set_state(ap, (*ap).pm_mesg) };
    if (unsafe { (*(*ap).ops).port_resume }) != None {
        unsafe { (*(*ap).ops).port_resume.unwrap()(ap) };
    }
    // tell ACPI that we're resuming
    unsafe { ata_acpi_on_resume(ap) };
    // update the flags
    unsafe {
        spin_lock_irqsave!((*ap).lock, flags);
        (*ap).pflags &= !(ATA_PFLAG_PM_PENDING | ATA_PFLAG_SUSPENDED) as u32;
        (*ap).pflags |= ATA_PFLAG_RESUMING as u32;
    }
    spin_unlock_irqrestore(unsafe { (*ap).lock }, flags);
}

static mut __slate_compound_ata_eh_cmd_timeout_table_0: [u8; 3] = [
    ATA_CMD_ID_ATA as u8,
    ATA_CMD_ID_ATAPI as u8,
    0,
];

static mut __slate_compound_ata_eh_cmd_timeout_table_1: [u8; 3] = [
    ATA_CMD_READ_LOG_EXT as u8,
    ATA_CMD_READ_LOG_DMA_EXT as u8,
    0,
];

static mut __slate_compound_ata_eh_cmd_timeout_table_2: [u8; 3] = [
    ATA_CMD_READ_NATIVE_MAX as u8,
    ATA_CMD_READ_NATIVE_MAX_EXT as u8,
    0,
];

static mut __slate_compound_ata_eh_cmd_timeout_table_3: [u8; 3] = [
    ATA_CMD_SET_MAX as u8,
    ATA_CMD_SET_MAX_EXT as u8,
    0,
];

static mut __slate_compound_ata_eh_cmd_timeout_table_4: [u8; 2] = [
    ATA_CMD_SET_FEATURES as u8,
    0,
];

static mut __slate_compound_ata_eh_cmd_timeout_table_5: [u8; 2] = [
    ATA_CMD_INIT_DEV_PARAMS as u8,
    0,
];

static mut __slate_compound_ata_eh_cmd_timeout_table_6: [u8; 3] = [
    ATA_CMD_FLUSH as u8,
    ATA_CMD_FLUSH_EXT as u8,
    0,
];

static mut __slate_compound_ata_eh_cmd_timeout_table_7: [u8; 2] = [
    ATA_CMD_STANDBYNOW1 as u8,
    0,
];

static mut __slate_compound_ata_eh_cmd_timeout_table_8: [u8; 2] = [
    ATA_CMD_VERIFY as u8,
    0,
];

static __slate_asm_string___ata_eh_qc_complete_1: [u8; 1] = *b"\0";

static __slate_asm_string___ata_eh_qc_complete_2: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_eh_acquire_0: [u8; 1] = *b"\0";

static __slate_asm_string_ata_eh_acquire_1: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_eh_clear_action_1: [u8; 1] = *b"\0";

static __slate_asm_string_ata_eh_clear_action_2: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_eh_finish_2: [u8; 1] = *b"\0";

static __slate_asm_string_ata_eh_finish_3: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_eh_handle_port_resume_1: [u8; 1] = *b"\0";

static __slate_asm_string_ata_eh_handle_port_resume_2: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_eh_handle_port_suspend_1: [u8; 1] = *b"\0";

static __slate_asm_string_ata_eh_handle_port_suspend_2: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_eh_link_set_lpm_1: [u8; 1] = *b"\0";

static __slate_asm_string_ata_eh_link_set_lpm_2: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_eh_release_0: [u8; 1] = *b"\0";

static __slate_asm_string_ata_eh_release_1: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_eh_reset_4: [u8; 1] = *b"\0";

static __slate_asm_string_ata_eh_reset_5: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_eh_revalidate_and_attach_1: [u8; 1] = *b"\0";

static __slate_asm_string_ata_eh_revalidate_and_attach_2: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_ering_record_0: [u8; 1] = *b"\0";

static __slate_asm_string_ata_ering_record_1: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_port_desc_0: [u8; 1] = *b"\0";

static __slate_asm_string_ata_port_desc_1: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_ata_scsi_error_1: [u8; 1] = *b"\0";

static __slate_asm_string_ata_scsi_error_2: [u8; 53] = *b"/home/takashi/c-corpus/linux/drivers/ata/libata-eh.c\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";
