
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
//! linux/fs/jbd2/transaction.c
//!
//! Written by Stephen C. Tweedie <sct@redhat.com>, 1998
//!
//! Copyright 1998 Red Hat corp --- All Rights Reserved
//!
//! Generic filesystem transaction handling code; part of the ext2fs
//! journaling system.
//!
//! This file manages transactions (compound commits managed by the
//! journaling code) and handles (individual atomic operations by the
//! filesystem).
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
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
//! LLVM integrated assembler cam merge adjacent string literals (like
//! C and GNU-as) passed to '.ascii', but not to '.asciz' and chokes on:
//!
//!   .asciz "MODULE_" "kvm" ;
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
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
//! AUX clock support. AUXiliary clocks are dynamically configured by
//! enabling a clock ID. These clock can be steered independently of the
//! core timekeeper. The kernel can support up to 8 auxiliary clocks, but
//! the actual limit depends on eventual architecture constraints vs. VDSO.
//! Sign Flag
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
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! error conditions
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
//! virt_to_page(kaddr) returns a valid pointer if and only if
//! virt_addr_valid(kaddr) returns true.
//! Prevent speculative execution past this barrier.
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
//! GFP_ZONE_BAD is a bitmap for all combinations of __GFP_DMA, __GFP_DMA32
//! __GFP_HIGHMEM and __GFP_MOVABLE that are not permitted. One flag per
//! entry starting with bit 0. Bit is set if the combination is not
//! allowed.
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
//! Must be a compile-time constant, so implement it as a macro
//! Resource type
//! Bits set in the VMA until the stack is in its final location
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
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
//! Maximum number of blkcg policies allowed to be registered concurrently.
//! Defined here to simplify include dependency.
//! 31 pointers + header align the folio_batch structure to a power of two
//! Flags in backing_dev_info::capability
//!
//! BDI_CAP_WRITEBACK:		Supports dirty page writeback, and dirty pages
//! 				should contribute to accounting
//! BDI_CAP_STRICTLIMIT:		Keep number of dirty pages below bdi threshold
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
// Make the optimizer believe the variable can be manipulated arbitrarily.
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
// Overflow Flag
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
// warning conditions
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
// __swahw32 - return a word-swapped 32-bit value
// @x: value to wordswap
//
// __swahw32(0x12340000) is 0x00001234
// __swahb32 - return a high and low byte-swapped 32-bit value
// @x: value to byteswap
//
// __swahb32(0x12345678) is 0x34127856
// pr_emerg - Print an emergency-level message
// @fmt: format string
// @...: arguments for the format string
//
// This macro expands to a printk with KERN_EMERG loglevel. It uses pr_fmt() to
// generate the format string.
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
// Atomic operations are already serializing on x86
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
// No such device or address
// Argument list too long
// Try again
// Bad address
// Text file busy
// Operation not supported on transport endpoint
// Memory page has hardware error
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
// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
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
// Generate SD flag bits
// Implementation specific max size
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

const BJ_Forget: i32 = 2i32;

const BJ_Metadata: i32 = 1i32;

const BJ_None: i32 = 0i32;

const BJ_Reserved: i32 = 4i32;

const BJ_Shadow: i32 = 3i32;

const BJ_Types: i32 = 5i32;

macro_rules! BUFFER_TRACE {
    () => {};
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

const EBUSY: i32 = 16i32;

const EINVAL: i32 = 22i32;

const EIO: i32 = 5i32;

const ENOMEM: i32 = 12i32;

const ENOSPC: i32 = 28i32;

const EROFS: i32 = 30i32;

const EUCLEAN: i32 = 117i32;

macro_rules! GFP_NOFS {
    () => {
        ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32)
            | BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
            | (BIT!(___GFP_IO_BIT as i32) as u32)
    };
}

const HZ: i32 = 1000i32;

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

const JBD2_ABORT: i32 = 0x002i32;

const JBD2_ACK_ERR: i32 = 0x004i32;

const JBD2_UNMOUNT: i32 = 0x001i32;

macro_rules! JBUFFER_TRACE {
    () => {};
}

const JI_WAIT_DATA: i32 = 1i32 << 2i32;

const JI_WRITE_DATA: i32 = 1i32 << 1i32;

/// Maximum size for which we actually use a slab cache
macro_rules! KMALLOC_MAX_CACHE_SIZE {
    () => {
        1u64 << 12i32.wrapping_add(1i32)
    };
}

const KMALLOC_MIN_SIZE: i32 = 1i32 << 3i32;

const KMALLOC_SHIFT_LOW: i32 = 3i32;

const LLONG_MAX: i64 = (!0u64 >> 1i32) as i64;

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

const PF_MEMALLOC_NOFS: i32 = 0x00040000i32;

const PF_MEMALLOC: i32 = 0x00000800i32;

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

/// define SLAB_HWCACHE_ALIGN - Align objects on cache line boundaries.
///
/// Sufficiently large objects are aligned on cache line boundary. For object
/// size smaller than a half of cache line size, the alignment is on the half of
/// cache line size. In general, if object size is smaller than 1/2^n of cache
/// line size, the alignment is adjusted to 1/2^n.
///
/// If explicit alignment is also requested by the respective
/// &struct kmem_cache_args field, the greater of both is alignments is applied.
macro_rules! SLAB_HWCACHE_ALIGN {
    () => {
        __SLAB_FLAG_BIT!(_SLAB_HWCACHE_ALIGN as i32)
    };
}

/// Objects are short-lived
macro_rules! SLAB_TEMPORARY {
    () => {
        __SLAB_FLAG_BIT!(_SLAB_RECLAIM_ACCOUNT as i32)
    };
}

const SRCU_READ_FLAVOR_FAST: i32 = 0x4i32;

const TASK_UNINTERRUPTIBLE: i32 = 0x00000002i32;

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! VM_BUG_ON_PGFLAGS {
    () => {
        BUILD_BUG_ON_INVALID!();
    };
}

macro_rules! ZERO_OR_NULL_PTR {
    ($x:expr) => {
        (($x) as u64) <= ((16i32 as *mut ()) as u64)
    };
}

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

macro_rules! __GFP_NOFAIL {
    () => {
        BIT!(___GFP_NOFAIL_BIT as i32) as u32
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

macro_rules! __SLAB_FLAG_BIT {
    ($nr:expr) => {
        (1u32 << $nr) as u32
    };
}

macro_rules! __WRITE_ONCE__24 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut transaction_s,
                $val,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__25 {
    ($x:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut transaction_s,
                core::ptr::null_mut::<transaction_s>(),
            )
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

macro_rules! __WRITE_ONCE__8 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut u64, $val)
        };
    };
}

macro_rules! __WRITE_ONCE__5 {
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

macro_rules! __cmp_once__3 {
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

macro_rules! __cmp_once__4 {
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
macro_rules! __native_word__21 {
    () => {
        ((const { core::mem::size_of::<*mut transaction_s>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut transaction_s>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut transaction_s>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut transaction_s>() }) as u64)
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
macro_rules! __native_word__7 {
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
macro_rules! __native_word__10 {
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
macro_rules! __native_word__6 {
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
macro_rules! __native_word {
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

macro_rules! __types_ok {
    ($ux:expr, $uy:expr) => {
        __sign_use!($ux) & __sign_use!($uy)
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
macro_rules! __verify_pcpu_ptr__3 {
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

/// Remapping spinlock architecture specific functions to the corresponding
/// queued spinlock functions.
macro_rules! arch_spin_is_locked {
    ($l:expr) => {
        queued_spin_is_locked($l)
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
        {
            let __v: i32 = if 1i32 != 0i32
                && unsafe { __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0) }
                && (($addr) as u64) != 0
                && unsafe { __slate_intrinsic_f217c4720f04f6db(*$addr) } {
                generic_test_bit_acquire(($nr) as u64, ($addr) as *const u64) as i32
            } else {
                _test_bit_acquire(($nr) as u64, ($addr) as *const u64) as i32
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
macro_rules! bitop__16 {
    ($nr:expr, $addr:expr) => {
        {
            let __v: i32 = if (unsafe {
                __slate_intrinsic_a39e427d3b6c2df4($nr)
                    && __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0)
            }) && (($addr) as u64) != 0
                && unsafe {
                    __slate_intrinsic_f217c4720f04f6db(*(($addr) as *const u64))
                } {
                generic_test_bit_acquire(($nr) as u64, ($addr) as *const u64) as i32
            } else {
                _test_bit_acquire(($nr) as u64, ($addr) as *const u64) as i32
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
macro_rules! bitop__2 {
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
macro_rules! bitop__4 {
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
macro_rules! data_race__3 {
    ($expr:expr) => {
        {
            let mut __v: *mut transaction_s;
            __kcsan_disable_current();
            let __v2: *mut transaction_s = $expr;
            __kcsan_enable_current();
            __v = __v2;
            __v
        }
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
            let mut __v: i32;
            __kcsan_disable_current();
            let __v2: i32 = ($expr) as i32;
            __kcsan_enable_current();
            __v = __v2;
            __v
        }
    };
}

macro_rules! debug_normal_state_change {
    () => {};
}

macro_rules! folio_buffers {
    ($folio:expr) => {
        folio_get_private(($folio) as *const folio)
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type {
    () => {
        (1i32.wrapping_neg() as u64) < (1i32 as u64)
    };
}

macro_rules! jbd2_debug__3 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        no_printk!($fmt, $__VA_ARGS____0, $__VA_ARGS____1);
    };
}

macro_rules! jbd2_debug {
    () => {
        no_printk__2!();
    };
}

macro_rules! jbd2_debug__2 {
    ($fmt:expr, $__VA_ARGS____0:expr) => {
        no_printk!($fmt, $__VA_ARGS____0);
    };
}

macro_rules! jbd2_debug__7 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr) => {
        no_printk!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3
        );
    };
}

macro_rules! jbd2_might_wait_for_commit {
    () => {
        rwsem_acquire!();
        rwsem_release!();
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

macro_rules! kmalloc_index {
    ($s:expr) => {
        __kmalloc_index($s, 1i32 != 0i32)
    };
}

/// kmem_cache_create - Create a kmem cache.
/// @__name: A string which is used in /proc/slabinfo to identify this cache.
/// @__object_size: The size of objects to be created in this cache.
/// @__args: Optional arguments, see &struct kmem_cache_args. Passing %NULL
/// 	    means defaults will be used for all the arguments.
///
/// This is currently implemented as a macro using ``_Generic()`` to call
/// either the new variant of the function, or a legacy one.
///
/// The new variant has 4 parameters:
/// ``kmem_cache_create(name, object_size, args, flags)``
///
/// See __kmem_cache_create_args() which implements this.
///
/// The legacy variant has 5 parameters:
/// ``kmem_cache_create(name, object_size, align, flags, ctor)``
///
/// The align and ctor parameters map to the respective fields of
/// &struct kmem_cache_args
///
/// Context: Cannot be called within a interrupt, but can be interrupted.
///
/// Return: a pointer to the cache on success, NULL on failure.
macro_rules! kmem_cache_create__2 {
    ($__name:expr, $__object_size:expr, $__args:expr, $__VA_ARGS____0:expr) => {
        __kmem_cache_create(
            ($__name) as *const u8,
            ($__object_size) as u32,
            ($__args) as u32,
            $__VA_ARGS____0,
            None,
        )
    };
}

/// Add a ktime_t variable and a scalar nanosecond value.
/// res = kt + nsval:
macro_rules! ktime_add_ns {
    ($kt:expr, $nsval:expr) => {
        (($kt) as u64).wrapping_add($nsval)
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

macro_rules! lock_acquire {
    () => {};
}

macro_rules! lock_acquire_exclusive {
    () => {
        lock_acquire!();
    };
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
macro_rules! max_t {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once__4!($type, $x, $y)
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
macro_rules! min_t__3 {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once__3!($type, $x, $y)
    };
}

/// Dummy printk for disabled debugging statements to use whilst maintaining
/// gcc's format checking.
macro_rules! no_printk__2 {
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

macro_rules! page_address {
    ($page:expr) => {
        lowmem_page_address($page)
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
macro_rules! printk__10 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr, $__VA_ARGS____6:expr, $__VA_ARGS____7:expr, $__VA_ARGS____8:expr) => {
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
            $__VA_ARGS____8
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
macro_rules! printk__8 {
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

macro_rules! raw_spin_is_locked {
    ($lock:expr) => {
        unsafe { arch_spin_is_locked!(core::ptr::addr_of_mut!((*$lock).raw_lock)) }
    };
}

macro_rules! raw_spin_lock {
    ($lock:expr) => {
        unsafe { _raw_spin_lock($lock) };
    };
}

macro_rules! raw_spin_unlock {
    ($lock:expr) => {
        unsafe { _raw_spin_unlock($lock) };
    };
}

macro_rules! rcu_lock_acquire {
    () => {};
}

macro_rules! rcu_lock_release {
    () => {};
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

macro_rules! rwsem_acquire {
    () => {
        lock_acquire_exclusive!();
    };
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

const small_cpumask_bits: u32 = 64i32 as u32;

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

macro_rules! test_bit {
    ($nr:expr, $addr:expr) => {
        bitop__2!($nr, $addr)
    };
}

macro_rules! test_bit__2 {
    ($nr:expr, $addr:expr) => {
        bitop__3!($nr, $addr)
    };
}

macro_rules! test_bit__4 {
    ($nr:expr, $addr:expr) => {
        bitop!($nr, $addr)
    };
}

macro_rules! test_bit__3 {
    ($nr:expr, $addr:expr) => {
        bitop__4!($nr, $addr)
    };
}

macro_rules! test_bit_acquire {
    ($nr:expr, $addr:expr) => {
        bitop__5!($nr, $addr)
    };
}

macro_rules! test_bit_acquire__2 {
    ($nr:expr, $addr:expr) => {
        bitop__16!($nr, $addr)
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

macro_rules! trace_set_current_state {
    ($state_value:expr) => {
        if tracepoint_enabled__2!() != 0 {
            unsafe { __trace_set_current_state($state_value) };
        }
    };
}

macro_rules! tracepoint_enabled__2 {
    () => {
        unsafe {
            static_branch_unlikely!(
                core::ptr::addr_of_mut!(__tracepoint_sched_set_state_tp.key)
            )
        }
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

macro_rules! write_lock {
    ($lock:expr) => {
        unsafe { _raw_write_lock($lock) };
    };
}

macro_rules! write_unlock {
    ($lock:expr) => {
        unsafe { _raw_write_unlock($lock) };
    };
}

unsafe extern "C" {
    static mut __SCK__WARN_trap: static_call_key;
    static kmsg_fops: file_operations;
    static mut this_cpu_off: u64;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut page_offset_base: u64;
    static mut vmemmap_base: u64;
    static mut __SCK__might_resched: static_call_key;
    static mut __cpu_online_mask: cpumask;
    static mut cpu_number: i32;
    static mut __tracepoint_sched_set_state_tp: tracepoint;
    static mut jiffies: u64;
    static mut sighand_cachep: *mut kmem_cache;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static mut jbd2_handle_cache: *mut kmem_cache;
    static mut tracepoint_srcu: srcu_struct;
    static mut __SCK__tp_func_jbd2_handle_start: static_call_key;
    static mut __tracepoint_jbd2_handle_start: tracepoint;
    static mut __SCK__tp_func_jbd2_handle_restart: static_call_key;
    static mut __tracepoint_jbd2_handle_restart: tracepoint;
    static mut __SCK__tp_func_jbd2_handle_extend: static_call_key;
    static mut __tracepoint_jbd2_handle_extend: tracepoint;
    static mut __SCK__tp_func_jbd2_handle_stats: static_call_key;
    static mut __tracepoint_jbd2_handle_stats: tracepoint;
    static mut __SCK__tp_func_jbd2_lock_buffer_stall: static_call_key;
    static mut __tracepoint_jbd2_lock_buffer_stall: tracepoint;
    fn __WARN_trap(arg0: *mut bug_entry, ...);
    fn __SCT__WARN_trap(arg0: *mut bug_entry, ...);
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_0();
    fn __compiletime_assert_1();
    fn __compiletime_assert_2();
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn ____wrong_branch_error() -> bool;
    fn __xchg_wrong_size();
    fn __cmpxchg_wrong_size();
    fn __xadd_wrong_size();
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn __cond_resched() -> i32;
    fn __SCT__might_resched() -> i32;
    fn __compiletime_assert_14();
    fn __compiletime_assert_15();
    fn __compiletime_assert_16();
    fn _raw_spin_lock(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock(arg0: *mut raw_spinlock);
    fn _raw_read_lock(arg0: *mut rwlock);
    fn _raw_write_lock(arg0: *mut rwlock);
    fn _raw_read_unlock(arg0: *mut rwlock);
    fn _raw_write_unlock(arg0: *mut rwlock);
    fn schedule();
    fn __trace_set_current_state(arg0: i32);
    fn errseq_check(arg0: *mut u32, arg1: u32) -> i32;
    fn __wake_up(arg0: *mut wait_queue_head, arg1: u32, arg2: i32, arg3: *mut ()) -> i32;
    fn init_wait_entry(arg0: *mut wait_queue_entry, arg1: i32);
    fn prepare_to_wait(
        arg0: *mut wait_queue_head,
        arg1: *mut wait_queue_entry,
        arg2: i32,
    );
    fn prepare_to_wait_exclusive(
        arg0: *mut wait_queue_head,
        arg1: *mut wait_queue_entry,
        arg2: i32,
    ) -> bool;
    fn prepare_to_wait_event(
        arg0: *mut wait_queue_head,
        arg1: *mut wait_queue_entry,
        arg2: i32,
    ) -> i64;
    fn finish_wait(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn autoremove_wake_function(
        arg0: *mut wait_queue_entry,
        arg1: u32,
        arg2: i32,
        arg3: *mut (),
    ) -> i32;
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_unlock(arg0: *mut mutex);
    fn __rcu_read_lock();
    fn __rcu_read_unlock();
    fn rcu_is_watching() -> bool;
    fn ktime_get() -> i64;
    fn add_timer(arg0: *mut timer_list);
    fn round_jiffies_up(arg0: u64) -> u64;
    fn __compiletime_assert_167();
    fn __srcu_check_read_flavor(arg0: *mut srcu_struct, arg1: i32);
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn schedule_hrtimeout(arg0: *mut i64, arg1: u32) -> i32;
    fn __compiletime_assert_359();
    fn out_of_line_wait_on_bit(
        arg0: *mut u64,
        arg1: i32,
        arg2: Option<unsafe extern "C" fn(*mut wait_bit_key, i32) -> i32>,
        arg3: u32,
    ) -> i32;
    fn bit_wait_io(arg0: *mut wait_bit_key, arg1: i32) -> i32;
    fn __compiletime_assert_384();
    fn __kmem_cache_create_args(
        arg0: *const u8,
        arg1: u32,
        arg2: *mut kmem_cache_args,
        arg3: u32,
    ) -> *mut kmem_cache;
    fn kmem_cache_destroy(arg0: *mut kmem_cache);
    fn kfree(arg0: *const ());
    fn __compiletime_assert_390();
    fn __builtin_unreachable();
    fn kmem_cache_alloc_noprof(arg0: *mut kmem_cache, arg1: u32) -> *mut ();
    fn kmem_cache_free(arg0: *mut kmem_cache, arg1: *mut ());
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn cache_get_priv_group(arg0: *mut cacheinfo) -> *const attribute_group;
    fn filemap_fdatawrite_range(arg0: *mut address_space, arg1: i64, arg2: i64) -> i32;
    fn mark_buffer_dirty(arg0: *mut buffer_head);
    fn __wait_on_buffer(arg0: *mut buffer_head);
    fn __brelse(arg0: *mut buffer_head);
    fn __bforget(arg0: *mut buffer_head);
    fn unlock_buffer(arg0: *mut buffer_head);
    fn __lock_buffer(arg0: *mut buffer_head);
    fn try_to_free_buffers(arg0: *mut folio) -> bool;
    fn __jbd2_journal_remove_checkpoint(arg0: *mut journal_head) -> i32;
    fn jbd2_journal_try_remove_checkpoint(arg0: *mut journal_head) -> i32;
    fn jbd2_journal_abort(arg0: *mut journal_s, arg1: i32);
    fn jbd2_journal_add_journal_head(arg0: *mut buffer_head) -> *mut journal_head;
    fn jbd2_journal_grab_journal_head(arg0: *mut buffer_head) -> *mut journal_head;
    fn jbd2_journal_put_journal_head(arg0: *mut journal_head);
    fn jbd2_journal_cancel_revoke(
        arg0: *mut jbd2_journal_handle,
        arg1: *mut journal_head,
    );
    fn jbd2_log_start_commit(arg0: *mut journal_s, arg1: u32) -> i32;
    fn jbd2_log_wait_commit(arg0: *mut journal_s, arg1: u32) -> i32;
    fn __jbd2_log_wait_for_space(arg0: *mut journal_s);
    fn __compiletime_assert_597();
    fn __traceiter_jbd2_handle_start(
        arg0: *mut (),
        arg1: u32,
        arg2: u32,
        arg3: u32,
        arg4: u32,
        arg5: i32,
    ) -> i32;
    fn __SCT__tp_func_jbd2_handle_start(
        arg0: *mut (),
        arg1: u32,
        arg2: u32,
        arg3: u32,
        arg4: u32,
        arg5: i32,
    ) -> i32;
    fn __compiletime_assert_667();
    fn __traceiter_jbd2_handle_restart(
        arg0: *mut (),
        arg1: u32,
        arg2: u32,
        arg3: u32,
        arg4: u32,
        arg5: i32,
    ) -> i32;
    fn __SCT__tp_func_jbd2_handle_restart(
        arg0: *mut (),
        arg1: u32,
        arg2: u32,
        arg3: u32,
        arg4: u32,
        arg5: i32,
    ) -> i32;
    fn __compiletime_assert_674();
    fn __traceiter_jbd2_handle_extend(
        arg0: *mut (),
        arg1: u32,
        arg2: u32,
        arg3: u32,
        arg4: u32,
        arg5: i32,
        arg6: i32,
    ) -> i32;
    fn __SCT__tp_func_jbd2_handle_extend(
        arg0: *mut (),
        arg1: u32,
        arg2: u32,
        arg3: u32,
        arg4: u32,
        arg5: i32,
        arg6: i32,
    ) -> i32;
    fn __compiletime_assert_681();
    fn __traceiter_jbd2_handle_stats(
        arg0: *mut (),
        arg1: u32,
        arg2: u32,
        arg3: u32,
        arg4: u32,
        arg5: i32,
        arg6: i32,
        arg7: i32,
        arg8: i32,
    ) -> i32;
    fn __SCT__tp_func_jbd2_handle_stats(
        arg0: *mut (),
        arg1: u32,
        arg2: u32,
        arg3: u32,
        arg4: u32,
        arg5: i32,
        arg6: i32,
        arg7: i32,
        arg8: i32,
    ) -> i32;
    fn __compiletime_assert_688();
    fn __traceiter_jbd2_lock_buffer_stall(arg0: *mut (), arg1: u32, arg2: u64) -> i32;
    fn __SCT__tp_func_jbd2_lock_buffer_stall(arg0: *mut (), arg1: u32, arg2: u64) -> i32;
    fn __compiletime_assert_723();
    fn __compiletime_assert_756();
    fn __compiletime_assert_783();
    fn __compiletime_assert_790();
    fn __compiletime_assert_791();
    fn __compiletime_assert_792();
    fn __compiletime_assert_837();
    fn __compiletime_assert_838();
    fn __compiletime_assert_840();
    fn __compiletime_assert_844();
    fn __compiletime_assert_843();
    fn __compiletime_assert_848();
    fn __compiletime_assert_847();
    fn __compiletime_assert_849();
    fn __compiletime_assert_850();
    fn __compiletime_assert_855();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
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

fn __kcsan_enable_current() {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct range {
    start: u64,
    end: u64,
}

#[inline(always)]
fn generic_test_bit_acquire(nr: u64, addr: *const u64) -> bool {
    let p: *mut u64 = (addr as *mut u64).wrapping_offset(BIT_WORD!(nr) as isize);
    let mut __v0: u64;
    let mut __v1: u64;
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_1() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe { core::ptr::read_volatile(p as *const u64) };
    let ___p1: u64 = __v1;
    if !__native_word__3!() {
        unsafe { __compiletime_assert_2() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    1 & __v0 >> (nr & (BITS_PER_LONG.wrapping_sub(1) as u64)) != 0
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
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
fn arch_test_and_clear_bit(nr: i64, addr: *mut u64) -> bool {
    let mut __v0: bool;
    let mut c: bool = false;
    {
        let __t0: u8;
        unsafe {
            core::arch::asm!(
                "lock  btrq  {2:r}, ({0:r})\nsetc {1}",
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
union __SlateRecord_jump_label_h_95 {
    r#type: u64,
    entries: *mut jump_entry,
    next: *mut static_key_mod,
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
struct static_key_mod {}

#[inline(always)]
fn arch_test_bit_acquire(nr: u64, addr: *const u64) -> bool {
    variable_test_bit(nr as i64, addr)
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

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

#[inline(always)]
fn test_and_clear_bit(nr: i64, addr: *mut u64) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_and_clear_bit(nr, addr)
}

#[inline(always)]
fn _test_bit(nr: u64, addr: *const u64) -> bool {
    instrument_atomic_read(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_bit(nr, addr)
}

#[inline(always)]
fn _test_bit_acquire(nr: u64, addr: *const u64) -> bool {
    instrument_atomic_read(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_bit_acquire(nr, addr)
}

fn test_and_set_bit_lock(nr: i64, addr: *mut u64) -> bool {
    instrument_atomic_read_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_and_set_bit_lock(nr, addr)
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pgtable_64_types_h_21 {
    pte: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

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
    __slate_bits_0: __slate_bits::__SlateBits117U0,
}

// IS_ERR_VALUE - Detect an error pointer.
// @x: The pointer to check.
//
// Like IS_ERR(), but does not generate a compiler warning if result is unused.
#[inline(always)]
fn ERR_PTR(error: i64) -> *mut () {
    error as *mut ()
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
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
struct mutex_waiter {}

#[inline(always)]
fn arch_static_branch__const2(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_jbd2_handle_start,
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
fn arch_static_branch__const3(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_jbd2_handle_restart,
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
            sym __tracepoint_jbd2_handle_extend,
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
fn arch_static_branch__const5(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_jbd2_handle_stats,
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
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_jbd2_lock_buffer_stall,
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
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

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
    __slate_bits_0: __slate_bits::__SlateBits124U0,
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
        __WRITE_ONCE__5!((*v).counter, i);
    }
}

#[inline(always)]
fn arch_atomic_sub(i: i32, v: *mut __SlateRecord_types_h_188) {
    unsafe {
        core::arch::asm!(
            "lock subl {1:e}, ({0:r})",
            in(reg) core::ptr::addr_of_mut!((*v).counter),
            in(reg) i,
            options(nostack, att_syntax),
        );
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
fn raw_atomic_add_return(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_add_return(i, v)
}

#[inline(always)]
fn raw_atomic_sub(i: i32, v: *mut __SlateRecord_types_h_188) {
    arch_atomic_sub(i, v);
}

#[inline(always)]
fn raw_atomic_inc(v: *mut __SlateRecord_types_h_188) {
    arch_atomic_inc(v);
}

#[inline(always)]
fn raw_atomic_dec_and_test(v: *mut __SlateRecord_types_h_188) -> bool {
    arch_atomic_dec_and_test(v)
}

#[inline(always)]
fn raw_atomic64_inc(v: *mut __SlateRecord_types_h_195) {
    arch_atomic64_inc(v);
}

#[inline(always)]
fn raw_atomic_long_inc(v: *mut __SlateRecord_types_h_195) {
    raw_atomic64_inc(v);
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
fn atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_read(v)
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
fn atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    instrument_atomic_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_set(v, i);
}

#[inline(always)]
fn atomic_add_return(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_add_return(i, v)
}

#[inline(always)]
fn atomic_sub(i: i32, v: *mut __SlateRecord_types_h_188) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_sub(i, v);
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
fn atomic_dec_and_test(v: *mut __SlateRecord_types_h_188) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_dec_and_test(v)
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
static mut __UNIQUE_ID_addressable___SCK__might_resched_13: *mut () = core::ptr::addr_of_mut!(__SCK__might_resched)
    as *mut ();

fn INIT_LIST_HEAD(list: *mut list_head) {
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_14() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).next, list);
    }
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_15() };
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
        unsafe { __compiletime_assert_16() };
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
#[inline(always)]
fn cpu_max_bits_warn(cpu: u32, bits: u32) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

#[inline(always)]
fn cpumask_check(cpu: u32) -> u32 {
    cpu_max_bits_warn(cpu, small_cpumask_bits);
    cpu
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

// for_each_cpu - iterate over every cpu in a mask
// @cpu: the (optionally unsigned) integer iterator
// @mask: the cpumask pointer
//
// After the loop, cpu is >= nr_cpu_ids.
#[inline(always)]
fn cpumask_test_cpu(cpu: i32, cpumask: *const cpumask) -> bool {
    (unsafe { test_bit__4!(cpumask_check(cpu as u32), (*cpumask).bits.as_ptr()) }) != 0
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
    __slate_bits_0: __slate_bits::__SlateBits125U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct audit_context {}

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
struct seq_file {}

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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
struct rq_flags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rb_root_cached {
    rb_root: rb_root,
    rb_leftmost: *mut rb_node,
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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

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
struct vm_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernel_siginfo {
    __slate_anon_0: __SlateRecord_signal_types_h_13,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {}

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
    __slate_bits_0: __slate_bits::__SlateBits218U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mem_cgroup {}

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
fn queued_spin_is_locked(lock: *mut qspinlock) -> i32 {
    // Any !0 state indicates it is locked, even if _Q_LOCKED_VAL
    // isn't immediately observable.
    atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*lock).__slate_anon_0.val)
                as *const __SlateRecord_types_h_188
        },
    )
}

// Always evaluate the 'subclass' argument to avoid that the compiler
// warns about set-but-not-used variables when building with
// CONFIG_DEBUG_LOCK_ALLOC=n and with W=1.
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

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
struct irq_work {
    node: __call_single_node,
    func: Option<unsafe extern "C" fn(*mut irq_work)>,
    irqwait: rcuwait,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe_xol_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct work_struct {
    data: __SlateRecord_types_h_195,
    entry: list_head,
    func: Option<unsafe extern "C" fn(*mut work_struct)>,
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
struct sched_mm_cid {
    active: u32,
    cid: u32,
    node: hlist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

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
struct ldt_struct {}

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
union unwind_task_id {
    __slate_anon_0: __SlateRecord_unwind_deferred_types_h_28,
    id: u64,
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
struct unwind_task_info {
    unwind_mask: __SlateRecord_types_h_195,
    cache: *mut unwind_cache,
    work: callback_head,
    id: unwind_task_id,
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
    __slate_bits_0: __slate_bits::__SlateBits281U0,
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
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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

// Per process flags
// I'm a virtual CPU
// I am an IDLE thread
// Kernel thread cloned from userspace thread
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
struct kmem_cache {}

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
struct mnt_idmap {}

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
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swait_queue_head {
    lock: raw_spinlock,
    task_list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

#[repr(C)]
#[derive(Clone, Copy)]
struct completion {
    done: u32,
    wait: swait_queue_head,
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
struct rcu_gp_seq {
    norm: u64,
    exp: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
    rcu: callback_head,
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
#[inline(always)]
fn rcu_read_lock() {
    unsafe { __rcu_read_lock() };
    __acquire_shared!();
    rcu_lock_acquire!();
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pidfs_attr {}

fn rcu_read_unlock() {
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
    rcu_lock_release!(); // Keep acq info for rls diags.
    __release_shared!();
    unsafe { __rcu_read_unlock() };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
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

fn jiffies_to_msecs(j: u64) -> u32 {
    ((MSEC_PER_SEC / (HZ as i64)) as u64).wrapping_mul(j) as u32
}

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
struct tty_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct taskstats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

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

fn __srcu_read_lock_fast(ssp: *mut srcu_struct) -> *mut srcu_ctr {
    let mut __v0: *mut srcu_ctr;
    if !(__native_word__10!()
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
        __verify_pcpu_ptr__3!();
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
        __verify_pcpu_ptr__2!();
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
}

fn __srcu_read_unlock_fast(ssp: *mut srcu_struct, scp: *mut srcu_ctr) {
    __release_shared!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    } // Avoid leaking the critical section.
    if IS_ENABLED!() == 0 {
        __verify_pcpu_ptr__3!();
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
        __verify_pcpu_ptr__2!();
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
struct percpu_counter {
    lock: raw_spinlock,
    count: i64,
    list: list_head,
    counters: *mut i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xattr_handler {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fserror_event {}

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

fn folio_get_private(folio: *const folio) -> *mut () {
    unsafe { (*folio).__slate_anon_0.__slate_anon_0.__slate_anon_4.private }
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
struct fs_context {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mmap_action {
    __slate_anon_0: __SlateRecord_mm_types_h_830,
    r#type: u32,
    error_override: i32,
    __slate_bits_0: __slate_bits::__SlateBits410U0,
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
// page_folio - Converts from page to folio.
// @p: The page.
//
// Every page is part of a folio.  This function cannot be called on a
// NULL pointer.
//
// Context: No reference, nor lock is required on @page.  If the caller
// does not hold a reference, this call may race with a folio split, so
// it should re-check the folio still contains this page after gaining
// a reference on the folio.
// Return: The folio which contains this page.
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
fn folio_test_locked(folio: *const folio) -> bool {
    test_bit__2!(PG_locked as i32, const_folio_flags(folio, 0u32)) != 0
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
    test_bit__2!(PG_head as i32, const_folio_flags(folio, 0u32)) != 0
}

fn folio_test_large(folio: *const folio) -> bool {
    folio_test_head(folio)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct poll_table_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_info_struct {}

fn memalloc_nofs_save() -> u32 {
    memalloc_flags_save(PF_MEMALLOC_NOFS as u32)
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

fn memalloc_nofs_restore(flags: u32) {
    memalloc_flags_restore(flags);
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
struct posix_acl {}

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
struct key_tag {
    rcu: callback_head,
    usage: refcount_struct,
    removed: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_cmd {}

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
struct kernfs_root {}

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

fn hrtimer_get_expires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer).node.expires }
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
}

fn hrtimer_get_softexpires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer)._softexpires }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sock {}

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
    __slate_bits_0: __slate_bits::__SlateBits284U0,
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
struct wake_irq {}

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
struct dev_pm_qos {}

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
struct fwnode_handle {}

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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
struct module_param_attrs {}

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

fn wait_on_bit_io(word: *mut u64, bit: i32, mode: u32) -> i32 {
    might_sleep!();
    if test_bit_acquire__2!(bit, word) == 0 {
        return 0;
    }
    unsafe {
        out_of_line_wait_on_bit(
            word,
            bit,
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut wait_bit_key, i32) -> i32>>(
                bit_wait_io as *const (),
            ),
            mode,
        )
    }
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
struct path {
    mnt: *mut vfsmount,
    dentry: *mut dentry,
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
struct __SlateRecord_mnt_idmapping_h_15 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct disk_stats {}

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
    __slate_bits_0: __slate_bits::__SlateBits558U0,
    rcu: callback_head,
    r#ref: *mut percpu_ref,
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
union __SlateRecord_buffer_head_h_62 {
    b_page: *mut page,
    b_folio: *mut folio,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct percpu_ref {
    percpu_count_ptr: u64,
    data: *mut percpu_ref_data,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache_args {
    align: u32,
    useroffset: u32,
    usersize: u32,
    freeptr_offset: u32,
    use_freeptr_offset: bool,
    ctor: Option<unsafe extern "C" fn(*mut ())>,
    sheaf_capacity: u32,
}

fn __kmem_cache_create(
    name: *const u8,
    size: u32,
    align: u32,
    flags: u32,
    ctor: Option<unsafe extern "C" fn(*mut ())>,
) -> *mut kmem_cache {
    let mut kmem_args: kmem_cache_args = {
        let mut __t0: kmem_cache_args = unsafe { core::mem::zeroed() };
        __t0.align = align;
        __t0.ctor = ctor;
        __t0
    };
    unsafe {
        __kmem_cache_create_args(name, size, core::ptr::addr_of_mut!(kmem_args), flags)
    }
}

fn __kmem_cache_default_args(
    name: *const u8,
    size: u32,
    args: &kmem_cache_args,
    flags: u32,
) -> *mut kmem_cache {
    let mut kmem_default_args: kmem_cache_args = {
        let mut __t0: kmem_cache_args = unsafe { core::mem::zeroed() };
        __t0
    };
    // Make sure we don't get passed garbage.
    let mut __v0: i64;
    let __ret_warn_on: i32 = true as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "388: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 388b - ., 3; .popsection\n# {0}",
                const 388i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___kmem_cache_default_args_1,
                sym __slate_asm_string___kmem_cache_default_args_2,
                const 448i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "389: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 389b - ., 4; .popsection\n# {0}",
                const 389i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return ERR_PTR(EINVAL.wrapping_neg() as i64) as *mut kmem_cache;
    }
    unsafe {
        __kmem_cache_create_args(
            name,
            size,
            core::ptr::addr_of_mut!(kmem_default_args),
            flags,
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct request {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct bio_alloc_cache {}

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

// Shortcuts
#[repr(C)]
#[derive(Clone, Copy)]
struct timer_rand_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_device_info {}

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
struct blk_mq_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_ctx {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_hw_ctx {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_tags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_tag_set {}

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
struct mapping_metadata_bhs {
    mapping: *mut address_space,
    lock: spinlock,
    list: list_head,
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
struct jbd2_revoke_table_s {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_jbd2_h_499 {
    h_transaction: *mut transaction_s,
    h_journal: *mut journal_s,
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
struct proc_dir_entry {}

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

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOFAIL_BIT: u32 = 15;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const PG_locked: u32 = 0;

const PG_head: u32 = 6;

const HRTIMER_MODE_ABS: u32 = 0;

const _SLAB_HWCACHE_ALIGN: u32 = 4;

const _SLAB_RECLAIM_ACCOUNT: u32 = 14;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const BH_Uptodate: u32 = 0;

const BH_Dirty: u32 = 1;

const BH_Lock: u32 = 2;

const BH_Req: u32 = 3;

const BH_Mapped: u32 = 4;

const BH_New: u32 = 5;

const BH_Delay: u32 = 8;

const BH_Unwritten: u32 = 11;

const BH_JBD: u32 = 17;

const BH_Freed: u32 = 19;

const BH_JBDDirty: u32 = 22;

const BH_Shadow: u32 = 24;

const T_RUNNING: u32 = 0;

const T_SWITCH: u32 = 2;

const T_FLUSH: u32 = 3;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits524U0 {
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
    pub struct __SlateBits558U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits281U0 {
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
    pub struct __SlateBits284U0 {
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
    pub struct __SlateBits68U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits117U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits125U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits410U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits635U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits573U0 {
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
    pub struct __SlateBits124U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits218U0 {
        #[bits(1)]
        pub faultable: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits744U0 {
        #[bits(1)]
        pub t_synchronous_commit: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits781U0 {
        #[bits(1)]
        pub h_sync: u8,
        #[bits(1)]
        pub h_reserved: u8,
        #[bits(1)]
        pub h_aborted: u8,
        #[bits(1)]
        pub h_invalid: u8,
        #[bits(4, access = na)]
        pub __slate_pad_4: u8,
    }
}

impl __slate_bits::__SlateBits117U0 {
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

impl __slate_bits::__SlateBits124U0 {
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

fn compound_order(page: *const page) -> u32 {
    let folio: *const folio = (page as *mut folio) as *const folio;
    if (unsafe {
        test_bit__3!(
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
    __slate_bits_0: __slate_bits::__SlateBits635U0,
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

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_jbd2__journal_start: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_jbd2_journal_start: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_jbd2_journal_free_reserved: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_jbd2_journal_start_reserved: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_jbd2__journal_restart: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_jbd2_journal_restart: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous",
    sym jbd2__journal_start,
    sym jbd2_journal_start,
    sym jbd2_journal_free_reserved,
    sym jbd2_journal_start_reserved,
    sym jbd2__journal_restart,
    sym jbd2_journal_restart,
    options(att_syntax),
);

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
    __slate_bits_0: __slate_bits::__SlateBits573U0,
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

fn page_size(page: *const page) -> u64 {
    PAGE_SIZE!() << compound_order(page)
}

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
struct buffer_head {
    b_state: u64,
    b_this_page: *mut buffer_head,
    __slate_anon_2: __SlateRecord_buffer_head_h_62,
    b_blocknr: u64,
    b_size: u64,
    b_data: *mut u8,
    b_bdev: *mut block_device,
    b_private: *mut (),
    b_assoc_buffers: list_head,
    b_mmb: *mut mapping_metadata_bhs,
    b_count: __SlateRecord_types_h_188,
    b_uptodate_lock: spinlock,
}

// macro tricks to expand the set_buffer_foo(), clear_buffer_foo()
// and buffer_foo() functions.
// To avoid reset buffer flags that are already set, because that causes
// a costly cache line transition, check the flag first.
// test_set_buffer_foo() and test_clear_buffer_foo()
#[inline(always)]
fn clear_buffer_dirty(bh: *mut buffer_head) {
    clear_bit(BH_Dirty as i64, unsafe { core::ptr::addr_of_mut!((*bh).b_state) });
}

#[inline(always)]
fn buffer_dirty(bh: *const buffer_head) -> i32 {
    unsafe { test_bit__3!(BH_Dirty as i32, core::ptr::addr_of!((*bh).b_state)) }
}

#[inline(always)]
fn test_clear_buffer_dirty(bh: *mut buffer_head) -> i32 {
    test_and_clear_bit(
        BH_Dirty as i64,
        unsafe { core::ptr::addr_of_mut!((*bh).b_state) },
    ) as i32
}

#[inline(always)]
fn buffer_locked(bh: *const buffer_head) -> i32 {
    unsafe { test_bit__3!(BH_Lock as i32, core::ptr::addr_of!((*bh).b_state)) }
}

#[inline(always)]
fn clear_buffer_req(bh: *mut buffer_head) {
    clear_bit(BH_Req as i64, unsafe { core::ptr::addr_of_mut!((*bh).b_state) });
}

#[inline(always)]
fn clear_buffer_mapped(bh: *mut buffer_head) {
    clear_bit(BH_Mapped as i64, unsafe { core::ptr::addr_of_mut!((*bh).b_state) });
}

#[inline(always)]
fn clear_buffer_new(bh: *mut buffer_head) {
    clear_bit(BH_New as i64, unsafe { core::ptr::addr_of_mut!((*bh).b_state) });
}

#[inline(always)]
fn clear_buffer_delay(bh: *mut buffer_head) {
    clear_bit(BH_Delay as i64, unsafe { core::ptr::addr_of_mut!((*bh).b_state) });
}

#[inline(always)]
fn clear_buffer_unwritten(bh: *mut buffer_head) {
    clear_bit(BH_Unwritten as i64, unsafe { core::ptr::addr_of_mut!((*bh).b_state) });
}

#[inline(always)]
fn buffer_uptodate(bh: *const buffer_head) -> i32 {
    // make it consistent with folio_test_uptodate
    // pairs with smp_mb__before_atomic in set_buffer_uptodate
    unsafe { test_bit_acquire!(BH_Uptodate as i32, core::ptr::addr_of!((*bh).b_state)) }
}

fn bh_offset(bh: *const buffer_head) -> u64 {
    (unsafe { (*bh).b_data as u64 })
        & page_size(unsafe { (*bh).__slate_anon_2.b_page as *const page })
            .wrapping_sub(1)
}

fn wait_on_buffer(bh: *mut buffer_head) {
    might_sleep!();
    if buffer_locked(bh as *const buffer_head) != 0 {
        unsafe { __wait_on_buffer(bh) };
    }
}

fn trylock_buffer(bh: *mut buffer_head) -> i32 {
    likely!(
        !test_and_set_bit_lock(
            BH_Lock as i64,
            unsafe { core::ptr::addr_of_mut!((*bh).b_state) },
        )
    ) as i32
}

fn lock_buffer(bh: *mut buffer_head) {
    might_sleep!();
    if trylock_buffer(bh) == 0 {
        unsafe { __lock_buffer(bh) };
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct journal_head {
    b_bh: *mut buffer_head,
    b_state_lock: spinlock,
    b_jcount: i32,
    b_jlist: u32,
    b_modified: u32,
    b_frozen_data: *mut u8,
    b_committed_data: *mut u8,
    b_transaction: *mut transaction_s,
    b_next_transaction: *mut transaction_s,
    b_tnext: *mut journal_head,
    b_tprev: *mut journal_head,
    b_cp_transaction: *mut transaction_s,
    b_cpnext: *mut journal_head,
    b_cpprev: *mut journal_head,
    b_triggers: *mut jbd2_buffer_trigger_type,
    b_frozen_triggers: *mut jbd2_buffer_trigger_type,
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

// Largest string for a blockdev identifier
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
struct journal_header_s {
    h_magic: u32,
    h_blocktype: u32,
    h_sequence: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct journal_superblock_s {
    s_header: journal_header_s,
    s_blocksize: u32,
    s_maxlen: u32,
    s_first: u32,
    s_sequence: u32,
    s_start: u32,
    s_errno: u32,
    s_feature_compat: u32,
    s_feature_incompat: u32,
    s_feature_ro_compat: u32,
    s_uuid: [u8; 16],
    s_nr_users: u32,
    s_dynsuper: u32,
    s_max_transaction: u32,
    s_max_trans_data: u32,
    s_checksum_type: u8,
    s_padding2: [u8; 3],
    s_num_fc_blks: u32,
    s_head: u32,
    s_padding: [u32; 40],
    s_checksum: u32,
    s_users: [u8; 768],
}

#[inline(always)]
fn buffer_jbd(bh: *const buffer_head) -> i32 {
    unsafe { test_bit__3!(BH_JBD as i32, core::ptr::addr_of!((*bh).b_state)) }
}

#[inline(always)]
fn set_buffer_jbddirty(bh: *mut buffer_head) {
    if (unsafe { test_bit!(BH_JBDDirty as i32, core::ptr::addr_of_mut!((*bh).b_state)) })
        == 0 {
        set_bit(BH_JBDDirty as i64, unsafe { core::ptr::addr_of_mut!((*bh).b_state) });
    }
}

#[inline(always)]
fn clear_buffer_jbddirty(bh: *mut buffer_head) {
    clear_bit(BH_JBDDirty as i64, unsafe { core::ptr::addr_of_mut!((*bh).b_state) });
}

#[inline(always)]
fn buffer_jbddirty(bh: *const buffer_head) -> i32 {
    unsafe { test_bit__3!(BH_JBDDirty as i32, core::ptr::addr_of!((*bh).b_state)) }
}

#[inline(always)]
fn test_clear_buffer_jbddirty(bh: *mut buffer_head) -> i32 {
    test_and_clear_bit(
        BH_JBDDirty as i64,
        unsafe { core::ptr::addr_of_mut!((*bh).b_state) },
    ) as i32
}

#[inline(always)]
fn set_buffer_freed(bh: *mut buffer_head) {
    if (unsafe { test_bit!(BH_Freed as i32, core::ptr::addr_of_mut!((*bh).b_state)) })
        == 0 {
        set_bit(BH_Freed as i64, unsafe { core::ptr::addr_of_mut!((*bh).b_state) });
    }
}

#[inline(always)]
fn buffer_freed(bh: *const buffer_head) -> i32 {
    unsafe { test_bit__3!(BH_Freed as i32, core::ptr::addr_of!((*bh).b_state)) }
}

#[inline(always)]
fn buffer_shadow(bh: *const buffer_head) -> i32 {
    unsafe { test_bit__3!(BH_Shadow as i32, core::ptr::addr_of!((*bh).b_state)) }
}

fn jh2bh(jh: *mut journal_head) -> *mut buffer_head {
    unsafe { (*jh).b_bh }
}

fn bh2jh(bh: *mut buffer_head) -> *mut journal_head {
    unsafe { (*bh).b_private as *mut journal_head }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct jbd2_inode {
    i_transaction: *mut transaction_s,
    i_next_transaction: *mut transaction_s,
    i_list: list_head,
    i_vfs_inode: *mut inode,
    i_flags: u64,
    i_dirty_start_page: u64,
    i_dirty_end_page: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct jbd2_journal_handle {
    __slate_anon_0: __SlateRecord_jbd2_h_499,
    h_rsv_handle: *mut jbd2_journal_handle,
    h_total_credits: i32,
    h_revoke_credits: i32,
    h_revoke_credits_requested: i32,
    h_ref: i32,
    h_err: i32,
    __slate_bits_0: __slate_bits::__SlateBits781U0,
    h_type: u8,
    h_line_no: u16,
    h_start_jiffies: u64,
    h_requested_credits: u32,
    saved_alloc_context: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct transaction_chp_stats_s {
    cs_chp_time: u64,
    cs_forced_to_close: u32,
    cs_written: u32,
    cs_dropped: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct transaction_s {
    t_journal: *mut journal_s,
    t_tid: u32,
    t_state: u32,
    t_log_start: u64,
    t_nr_buffers: i32,
    t_reserved_list: *mut journal_head,
    t_buffers: *mut journal_head,
    t_forget: *mut journal_head,
    t_checkpoint_list: *mut journal_head,
    t_shadow_list: *mut journal_head,
    t_inode_list: list_head,
    t_max_wait: u64,
    t_start: u64,
    t_requested: u64,
    t_chp_stats: transaction_chp_stats_s,
    t_updates: __SlateRecord_types_h_188,
    t_outstanding_credits: __SlateRecord_types_h_188,
    t_outstanding_revokes: __SlateRecord_types_h_188,
    t_handle_count: __SlateRecord_types_h_188,
    t_cpnext: *mut transaction_s,
    t_cpprev: *mut transaction_s,
    t_expires: u64,
    t_start_time: i64,
    __slate_bits_0: __slate_bits::__SlateBits744U0,
    t_need_data_flush: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct transaction_run_stats_s {
    rs_wait: u64,
    rs_request_delay: u64,
    rs_running: u64,
    rs_locked: u64,
    rs_flushing: u64,
    rs_logging: u64,
    rs_handle_count: u32,
    rs_blocks: u32,
    rs_blocks_logged: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct transaction_stats_s {
    ts_tid: u64,
    ts_requested: u64,
    run: transaction_run_stats_s,
}

fn jbd2_time_diff(start: u64, end: u64) -> u64 {
    if end >= start {
        return end.wrapping_sub(start);
    }
    end.wrapping_add((MAX_JIFFY_OFFSET!() as u64).wrapping_sub(start))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct journal_s {
    j_flags: u64,
    j_errno: i32,
    j_abort_mutex: mutex,
    j_sb_buffer: *mut buffer_head,
    j_superblock: *mut journal_superblock_s,
    j_state_lock: rwlock,
    j_barrier_count: i32,
    j_barrier: mutex,
    j_running_transaction: *mut transaction_s,
    j_committing_transaction: *mut transaction_s,
    j_checkpoint_transactions: *mut transaction_s,
    j_wait_transaction_locked: wait_queue_head,
    j_wait_done_commit: wait_queue_head,
    j_wait_commit: wait_queue_head,
    j_wait_updates: wait_queue_head,
    j_wait_reserved: wait_queue_head,
    j_fc_wait: wait_queue_head,
    j_checkpoint_mutex: mutex,
    j_chkpt_bhs: [*mut buffer_head; 64],
    j_shrinker: *mut shrinker,
    j_checkpoint_jh_count: percpu_counter,
    j_shrink_transaction: *mut transaction_s,
    j_head: u64,
    j_tail: u64,
    j_free: u64,
    j_first: u64,
    j_last: u64,
    j_fc_first: u64,
    j_fc_off: u64,
    j_fc_last: u64,
    j_dev: *mut block_device,
    j_blocksize: i32,
    j_blk_offset: u64,
    j_devname: [u8; 56],
    j_fs_dev: *mut block_device,
    j_fs_dev_wb_err: u32,
    j_total_len: u32,
    j_reserved_credits: __SlateRecord_types_h_188,
    j_list_lock: spinlock,
    j_inode: *mut inode,
    j_tail_sequence: u32,
    j_transaction_sequence: u32,
    j_commit_sequence: u32,
    j_commit_request: u32,
    j_uuid: [u8; 16],
    j_task: *mut task_struct,
    j_max_transaction_buffers: i32,
    j_revoke_records_per_block: i32,
    j_transaction_overhead_buffers: i32,
    j_commit_interval: u64,
    j_commit_timer: timer_list,
    j_revoke_lock: spinlock,
    j_revoke: *mut jbd2_revoke_table_s,
    j_revoke_table: [*mut jbd2_revoke_table_s; 2],
    j_wbuf: *mut *mut buffer_head,
    j_fc_wbuf: *mut *mut buffer_head,
    j_wbufsize: i32,
    j_fc_wbufsize: i32,
    j_last_sync_writer: i32,
    j_average_commit_time: u64,
    j_min_batch_time: u32,
    j_max_batch_time: u32,
    j_commit_callback: Option<unsafe extern "C" fn(*mut journal_s, *mut transaction_s)>,
    j_submit_inode_data_buffers: Option<unsafe extern "C" fn(*mut jbd2_inode) -> i32>,
    j_finish_inode_data_buffers: Option<unsafe extern "C" fn(*mut jbd2_inode) -> i32>,
    j_history_lock: spinlock,
    j_proc_entry: *mut proc_dir_entry,
    j_stats: transaction_stats_s,
    j_failed_commit: u32,
    j_private: *mut (),
    j_csum_seed: u32,
    jbd2_trans_commit_key: lock_class_key,
    j_fc_cleanup_callback: Option<unsafe extern "C" fn(*mut journal_s, i32, u32)>,
    j_fc_replay_callback: Option<unsafe extern "C" fn(*mut journal_s, *mut buffer_head, u32, i32, u32) -> i32>,
    j_bmap: Option<unsafe extern "C" fn(*mut journal_s, *mut u64) -> i32>,
}

// journal feature predicate functions
#[unsafe(no_mangle)]
extern "C" fn __jbd2_journal_refile_buffer(jh: *mut journal_head) -> bool {
    let mut was_dirty: i32 = 0;
    let mut jlist: i32 = 0;
    let bh: *mut buffer_head = jh2bh(jh);
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*jh).b_state_lock));
    }
    if !::slate_support::opaque_is_null(unsafe { (*jh).b_transaction }) {
        if unlikely!(
            !((unsafe {
                raw_spin_is_locked!(
                    core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*(*(*jh).b_transaction).t_journal).j_list_lock)).__slate_anon_0.rlock)
                )
            }) != 0)
        ) != 0 {
            unsafe {
                core::arch::asm!(
                    "835: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 835b - ., 3; .popsection\n# {0}",
                    const 835i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                    sym __slate_asm_string___jbd2_journal_refile_buffer_0,
                    sym __slate_asm_string___jbd2_journal_refile_buffer_1,
                    const 2632i32,
                    const 0i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            unsafe { core::hint::unreachable_unchecked() };
        }
    }
    // If the buffer is now unused, just drop it.
    if ::slate_support::opaque_is_null(unsafe { (*jh).b_next_transaction }) {
        __jbd2_journal_unfile_buffer(jh);
        return true;
    }
    // It has been modified by a later transaction: add it to the new
    // transaction's metadata list.
    was_dirty = test_clear_buffer_jbddirty(bh);
    __jbd2_journal_temp_unlink_buffer(jh);
    // b_transaction must be set, otherwise the new b_transaction won't
    // be holding jh reference
    if (unsafe { unlikely!((*jh).b_transaction.is_null()) }) != 0 {
        unsafe {
            core::arch::asm!(
                "836: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 836b - ., 3; .popsection\n# {0}",
                const 836i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string___jbd2_journal_refile_buffer_2,
                sym __slate_asm_string___jbd2_journal_refile_buffer_3,
                const 2652i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    // We set b_transaction here because b_next_transaction will inherit
    // our jh reference and thus __jbd2_journal_file_buffer() must not
    // take a new one.
    if !(__native_word__21!()
        || ((const { core::mem::size_of::<*mut transaction_s>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_837() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__24!((*jh).b_transaction, (*jh).b_next_transaction);
    }
    if !(__native_word__21!()
        || ((const { core::mem::size_of::<*mut transaction_s>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_838() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__25!((*jh).b_next_transaction);
    }
    if buffer_freed(bh as *const buffer_head) != 0 {
        jlist = BJ_Forget;
    } else {
        if (unsafe { (*jh).b_modified }) != 0 {
            jlist = BJ_Metadata;
        } else {
            jlist = BJ_Reserved;
        }
    }
    __jbd2_journal_file_buffer(jh, unsafe { (*jh).b_transaction }, jlist);
    if unlikely!(!((unsafe { (*(*jh).b_transaction).t_state }) == T_RUNNING)) != 0 {
        unsafe {
            core::arch::asm!(
                "839: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 839b - ., 3; .popsection\n# {0}",
                const 839i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string___jbd2_journal_refile_buffer_4,
                sym __slate_asm_string___jbd2_journal_refile_buffer_5,
                const 2668i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    if was_dirty != 0 {
        set_buffer_jbddirty(bh);
    }
    false
}

#[repr(C)]
#[derive(Clone, Copy)]
struct jbd2_buffer_trigger_type {
    t_frozen: Option<unsafe extern "C" fn(*mut jbd2_buffer_trigger_type, *mut buffer_head, *mut (), u64)>,
    t_abort: Option<unsafe extern "C" fn(*mut jbd2_buffer_trigger_type, *mut buffer_head)>,
}

fn journal_current_handle() -> *mut jbd2_journal_handle {
    unsafe { (*get_current()).journal_info as *mut jbd2_journal_handle }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_begin_ordered_truncate")]
extern "C" fn jbd2_journal_begin_ordered_truncate(
    journal: *mut journal_s,
    jinode: *mut jbd2_inode,
    new_size: i64,
) -> i32 {
    let mut inode_trans: *mut transaction_s = core::ptr::null_mut();
    let mut commit_trans: *mut transaction_s = core::ptr::null_mut();
    let mut ret: i32 = 0;
    // This is a quick check to avoid locking if not necessary
    let mut __v0: *mut transaction_s;
    if !(__native_word__21!()
        || ((const { core::mem::size_of::<*mut transaction_s>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_855() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*jinode).i_transaction) as *const *mut transaction_s,
        )
    };
    if !::slate_support::opaque_is_null(__v0) {
        // Locks are here just to force reading of recent values, it is
        // enough that the transaction was not committing before we started
        // a transaction adding the inode to orphan list
        unsafe {
            read_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
        commit_trans = unsafe { (*journal).j_committing_transaction };
        unsafe {
            read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
        spin_lock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
        inode_trans = unsafe { (*jinode).i_transaction };
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
        if inode_trans == commit_trans {
            ret = unsafe {
                filemap_fdatawrite_range(
                    (*(*jinode).i_vfs_inode).i_mapping,
                    new_size,
                    LLONG_MAX,
                )
            };
            if ret != 0 {
                unsafe { jbd2_journal_abort(journal, ret) };
            }
        }
    }
    ret
}

// This specialized allocator has to be a macro for its allocations to be
// accounted separately (to have a separate alloc_tag). The typecast is
// intentional to enforce typesafety.
fn jbd2_free_handle(handle: *mut jbd2_journal_handle) {
    unsafe { kmem_cache_free(jbd2_handle_cache, handle as *mut ()) };
}

fn is_journal_aborted(journal: *mut journal_s) -> i32 {
    ((unsafe { (*journal).j_flags }) & (JBD2_ABORT as u64)) as i32
}

fn is_handle_aborted(handle: *mut jbd2_journal_handle) -> i32 {
    if (unsafe { (*handle).__slate_bits_0.__get_h_aborted() as i32 }) != 0
        || ::slate_support::opaque_is_null(
            unsafe { (*handle).__slate_anon_0.h_transaction },
        ) {
        return 1;
    }
    is_journal_aborted(unsafe { (*(*handle).__slate_anon_0.h_transaction).t_journal })
}

fn jbd2_check_fs_dev_write_error(journal: *mut journal_s) -> i32 {
    let mapping: *mut address_space = unsafe { (*(*journal).j_fs_dev).bd_mapping };
    let mut __v0: u32;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_597() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*journal).j_fs_dev_wb_err) as *const u32,
        )
    };
    unsafe { errseq_check(core::ptr::addr_of_mut!((*mapping).wb_err), __v0) }
}

fn tid_geq(x: u32, y: u32) -> i32 {
    let difference: i32 = x.wrapping_sub(y) as i32;
    (difference >= 0) as i32
}

fn jbd2_log_space_left(journal: *mut journal_s) -> u64 {
    // Allow for rounding errors
    let mut free: i64 = unsafe { (*journal).j_free.wrapping_sub(32) as i64 };
    if !::slate_support::opaque_is_null(unsafe { (*journal).j_committing_transaction }) {
        free = free
            .wrapping_sub(
                atomic_read(
                    unsafe {
                        core::ptr::addr_of_mut!((*(*journal).j_committing_transaction).t_outstanding_credits)
                            as *const __SlateRecord_types_h_188
                    },
                ) as i64,
            );
    }
    max_t!(i64, free, 0i32) as u64
}

fn jbd2_handle_buffer_credits(handle: *mut jbd2_journal_handle) -> i32 {
    let journal: *mut journal_s = if (unsafe {
        (*handle).__slate_bits_0.__get_h_reserved() as i32
    }) == 0 {
        unsafe { (*(*handle).__slate_anon_0.h_transaction).t_journal }
    } else {
        unsafe { (*handle).__slate_anon_0.h_journal }
    };
    unsafe {
        (*handle).h_total_credits
            .wrapping_sub(
                (*handle).h_revoke_credits_requested
                    .wrapping_add((*journal).j_revoke_records_per_block)
                    .wrapping_sub(1) / (*journal).j_revoke_records_per_block,
            )
    }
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
    __slate_bits_0: __slate_bits::__SlateBits524U0,
    fbatch: folio_batch,
    index: u64,
    saved_err: i32,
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
fn __do_trace_jbd2_handle_start(
    dev: u32,
    tid: u32,
    r#type: u32,
    line_no: u32,
    requested_blocks: i32,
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
        let mut __UNIQUE_ID_guard_664: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_664)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_665: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_665)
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
        if !(__native_word!()
            || ((const { core::mem::size_of::<*mut tracepoint_func>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_667() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_jbd2_handle_start)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_666: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_666;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), u32, u32, u32, u32, i32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), u32, u32, u32, u32, i32) -> i32>>(
                    __SCT__tp_func_jbd2_handle_start as *const (),
                )
            };
            unsafe {
                __v10.unwrap()(__data, dev, tid, r#type, line_no, requested_blocks)
            };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_jbd2_handle_start: __SlateAlign16<[u8; 18]> = __SlateAlign16(
    *b"jbd2_handle_start\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_jbd2_handle_start_668: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_jbd2_handle_start)
    as *mut ();

fn trace_jbd2_handle_start(
    dev: u32,
    tid: u32,
    r#type: u32,
    line_no: u32,
    requested_blocks: i32,
) {
    if (unsafe {
        static_branch_unlikely__2!(
            core::ptr::addr_of_mut!(__tracepoint_jbd2_handle_start.key)
        )
    }) != 0 {
        __do_trace_jbd2_handle_start(dev, tid, r#type, line_no, requested_blocks);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_669: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_jbd2_handle_restart(
    dev: u32,
    tid: u32,
    r#type: u32,
    line_no: u32,
    requested_blocks: i32,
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
        let mut __UNIQUE_ID_guard_671: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_671)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_672: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_672)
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
        if !(__native_word!()
            || ((const { core::mem::size_of::<*mut tracepoint_func>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_674() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_jbd2_handle_restart)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_673: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_673;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), u32, u32, u32, u32, i32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), u32, u32, u32, u32, i32) -> i32>>(
                    __SCT__tp_func_jbd2_handle_restart as *const (),
                )
            };
            unsafe {
                __v10.unwrap()(__data, dev, tid, r#type, line_no, requested_blocks)
            };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_jbd2_handle_restart: __SlateAlign16<[u8; 20]> = __SlateAlign16(
    *b"jbd2_handle_restart\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_jbd2_handle_restart_675: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_jbd2_handle_restart)
    as *mut ();

fn trace_jbd2_handle_restart(
    dev: u32,
    tid: u32,
    r#type: u32,
    line_no: u32,
    requested_blocks: i32,
) {
    if (unsafe {
        static_branch_unlikely__3!(
            core::ptr::addr_of_mut!(__tracepoint_jbd2_handle_restart.key)
        )
    }) != 0 {
        __do_trace_jbd2_handle_restart(dev, tid, r#type, line_no, requested_blocks);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_676: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_jbd2_handle_extend(
    dev: u32,
    tid: u32,
    r#type: u32,
    line_no: u32,
    buffer_credits: i32,
    requested_blocks: i32,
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
        let mut __UNIQUE_ID_guard_678: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_678)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_679: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_679)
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
        if !(__native_word!()
            || ((const { core::mem::size_of::<*mut tracepoint_func>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_681() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_jbd2_handle_extend)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_680: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_680;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), u32, u32, u32, u32, i32, i32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), u32, u32, u32, u32, i32, i32) -> i32>>(
                    __SCT__tp_func_jbd2_handle_extend as *const (),
                )
            };
            unsafe {
                __v10
                    .unwrap()(
                    __data,
                    dev,
                    tid,
                    r#type,
                    line_no,
                    buffer_credits,
                    requested_blocks,
                )
            };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_jbd2_handle_extend: __SlateAlign16<[u8; 19]> = __SlateAlign16(
    *b"jbd2_handle_extend\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_jbd2_handle_extend_682: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_jbd2_handle_extend)
    as *mut ();

fn trace_jbd2_handle_extend(
    dev: u32,
    tid: u32,
    r#type: u32,
    line_no: u32,
    buffer_credits: i32,
    requested_blocks: i32,
) {
    if (unsafe {
        static_branch_unlikely__4!(
            core::ptr::addr_of_mut!(__tracepoint_jbd2_handle_extend.key)
        )
    }) != 0 {
        __do_trace_jbd2_handle_extend(
            dev,
            tid,
            r#type,
            line_no,
            buffer_credits,
            requested_blocks,
        );
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_683: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_jbd2_handle_stats(
    dev: u32,
    tid: u32,
    r#type: u32,
    line_no: u32,
    interval: i32,
    sync: i32,
    requested_blocks: i32,
    dirtied_blocks: i32,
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
        let mut __UNIQUE_ID_guard_685: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_685)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_686: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_686)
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
        if !(__native_word!()
            || ((const { core::mem::size_of::<*mut tracepoint_func>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_688() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_jbd2_handle_stats)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_687: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_687;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), u32, u32, u32, u32, i32, i32, i32, i32) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), u32, u32, u32, u32, i32, i32, i32, i32) -> i32>>(
                    __SCT__tp_func_jbd2_handle_stats as *const (),
                )
            };
            unsafe {
                __v10
                    .unwrap()(
                    __data,
                    dev,
                    tid,
                    r#type,
                    line_no,
                    interval,
                    sync,
                    requested_blocks,
                    dirtied_blocks,
                )
            };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_jbd2_handle_stats: __SlateAlign16<[u8; 18]> = __SlateAlign16(
    *b"jbd2_handle_stats\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_jbd2_handle_stats_689: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_jbd2_handle_stats)
    as *mut ();

fn trace_jbd2_handle_stats(
    dev: u32,
    tid: u32,
    r#type: u32,
    line_no: u32,
    interval: i32,
    sync: i32,
    requested_blocks: i32,
    dirtied_blocks: i32,
) {
    if (unsafe {
        static_branch_unlikely__5!(
            core::ptr::addr_of_mut!(__tracepoint_jbd2_handle_stats.key)
        )
    }) != 0 {
        __do_trace_jbd2_handle_stats(
            dev,
            tid,
            r#type,
            line_no,
            interval,
            sync,
            requested_blocks,
            dirtied_blocks,
        );
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_690: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn __do_trace_jbd2_lock_buffer_stall(dev: u32, stall_ms: u64) {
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
        let mut __UNIQUE_ID_guard_720: __SlateRecord_srcu_h_645 = class_srcu_fast_notrace_constructor(
            core::ptr::addr_of_mut!(tracepoint_srcu),
        );
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_720)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || class_srcu_fast_notrace_destructor(__slate_cleanup_ptr_6 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_721: *mut __SlateRecord_srcu_h_645 = ((core::ptr::addr_of_mut!(tracepoint_srcu)
            as u64) as *mut ()) as *mut __SlateRecord_srcu_h_645;
        let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_721)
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
        if !(__native_word!()
            || ((const { core::mem::size_of::<*mut tracepoint_func>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_723() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v9 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(__tracepoint_jbd2_lock_buffer_stall)).funcs)
                    as *const *mut tracepoint_func,
            )
        };
        let __UNIQUE_ID_rcu_722: *mut tracepoint_func = __v9;
        __v8 = __UNIQUE_ID_rcu_722;
        it_func_ptr = __v8;
        if !::slate_support::opaque_is_null(it_func_ptr) {
            __data = unsafe { (*it_func_ptr).data };
            let mut __v10: Option<unsafe extern "C" fn(*mut (), u32, u64) -> i32>;
            __v10 = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut (), u32, u64) -> i32>>(
                    __SCT__tp_func_jbd2_lock_buffer_stall as *const (),
                )
            };
            unsafe { __v10.unwrap()(__data, dev, stall_ms) };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = "__tracepoint_check")]
static __trace_check_jbd2_lock_buffer_stall: __SlateAlign16<[u8; 23]> = __SlateAlign16(
    *b"jbd2_lock_buffer_stall\0",
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__tp_func_jbd2_lock_buffer_stall_724: *mut () = core::ptr::addr_of_mut!(__SCK__tp_func_jbd2_lock_buffer_stall)
    as *mut ();

fn trace_jbd2_lock_buffer_stall(dev: u32, stall_ms: u64) {
    if (unsafe {
        static_branch_unlikely__6!(
            core::ptr::addr_of_mut!(__tracepoint_jbd2_lock_buffer_stall.key)
        )
    }) != 0 {
        __do_trace_jbd2_lock_buffer_stall(dev, stall_ms);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_725: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

static mut transaction_cache: *mut kmem_cache = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
#[unsafe(link_section = ".init.text")]
extern "C" fn jbd2_journal_init_transaction_cache() -> i32 {
    if unlikely!(!unsafe { transaction_cache.is_null() }) != 0 {
        unsafe {
            core::arch::asm!(
                "754: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 754b - ., 3; .popsection\n# {0}",
                const 754i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_jbd2_journal_init_transaction_cache_0,
                sym __slate_asm_string_jbd2_journal_init_transaction_cache_1,
                const 39i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        transaction_cache = kmem_cache_create__2!(
            c"jbd2_transaction_s".as_ptr() as *mut u8,
            core::mem::size_of::<transaction_s>() as u64,
            0i32,
            SLAB_HWCACHE_ALIGN!() | SLAB_TEMPORARY!()
        );
    }
    if ::slate_support::opaque_is_null(unsafe { transaction_cache }) {
        printk!(c"\x010JBD2: failed to create transaction cache\n".as_ptr() as *mut u8);
        return ENOMEM.wrapping_neg();
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn jbd2_journal_destroy_transaction_cache() {
    unsafe { kmem_cache_destroy(transaction_cache) };
    unsafe {
        transaction_cache = core::ptr::null_mut::<kmem_cache>();
    }
}

#[unsafe(no_mangle)]
extern "C" fn jbd2_journal_free_transaction(transaction: *mut transaction_s) {
    if unlikely!(ZERO_OR_NULL_PTR!(transaction)) != 0 {
        return;
    }
    unsafe { kmem_cache_free(transaction_cache, transaction as *mut ()) };
}

// jbd2_get_transaction: obtain a new transaction_t object.
//
// Simply initialise a new transaction. Initialize it in
// RUNNING state and add it to the current journal (which should not
// have an existing running transaction: we only make a new transaction
// once we have started to commit the old one).
//
// Preconditions:
// 	The journal MUST be locked.  We don't perform atomic mallocs on the
// 	new transaction	and we can't block without protecting against other
// 	processes trying to touch the journal while it is in transition.
fn jbd2_get_transaction(journal: *mut journal_s, transaction: *mut transaction_s) {
    unsafe {
        (*transaction).t_journal = journal;
        (*transaction).t_state = T_RUNNING;
        (*transaction).t_start_time = ktime_get();
    }
    let __v0: u32 = unsafe { (*journal).j_transaction_sequence };
    unsafe {
        (*journal).j_transaction_sequence = __v0.wrapping_add(1);
        (*transaction).t_tid = __v0;
        (*transaction).t_expires = core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
            .wrapping_add((*journal).j_commit_interval);
    }
    atomic_set(unsafe { core::ptr::addr_of_mut!((*transaction).t_updates) }, 0i32);
    unsafe {
        atomic_set(
            core::ptr::addr_of_mut!((*transaction).t_outstanding_credits),
            (*journal).j_transaction_overhead_buffers
                .wrapping_add(
                    atomic_read(
                        core::ptr::addr_of_mut!((*journal).j_reserved_credits)
                            as *const __SlateRecord_types_h_188,
                    ),
                ),
        )
    };
    atomic_set(
        unsafe { core::ptr::addr_of_mut!((*transaction).t_outstanding_revokes) },
        0i32,
    );
    atomic_set(unsafe { core::ptr::addr_of_mut!((*transaction).t_handle_count) }, 0i32);
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*transaction).t_inode_list) });
    // Set up the commit timer for the new transaction.
    unsafe {
        (*journal).j_commit_timer.expires = round_jiffies_up((*transaction).t_expires);
    }
    unsafe { add_timer(core::ptr::addr_of_mut!((*journal).j_commit_timer)) };
    if unlikely!(!unsafe { (*journal).j_running_transaction.is_null() }) != 0 {
        unsafe {
            core::arch::asm!(
                "755: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 755b - ., 3; .popsection\n# {0}",
                const 755i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_jbd2_get_transaction_1,
                sym __slate_asm_string_jbd2_get_transaction_2,
                const 100i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        (*journal).j_running_transaction = transaction;
        (*transaction).t_max_wait = 0;
        (*transaction).t_start = core::ptr::read_volatile(core::ptr::addr_of!(jiffies));
        (*transaction).t_requested = 0;
    }
}

// Handle management.
//
// A handle_t is an object which represents a single atomic update to a
// filesystem, and which tracks all of the modifications which form part
// of that one update.
// t_max_wait is carefully updated here with use of atomic compare exchange.
// Note that there could be multiplre threads trying to do this simultaneously
// hence using cmpxchg to avoid any use of locks in this case.
fn update_t_max_wait(transaction: *mut transaction_s, ts: u64) {
    let mut oldts: u64 = 0;
    let mut newts: u64 = 0;
    if unsafe { time_after!((*transaction).t_start, ts) } {
        newts = jbd2_time_diff(ts, unsafe { (*transaction).t_start });
        let mut __v3: u64;
        if !(__native_word__3!()
            || ((const { core::mem::size_of::<u64>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_756() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*transaction).t_max_wait) as *const u64,
            )
        };
        oldts = __v3;
        while oldts < newts {
            let mut __v4: u64;
            let __ai_ptr: *mut u64 = unsafe {
                core::ptr::addr_of_mut!((*transaction).t_max_wait)
            };
            kcsan_mb!();
            instrument_atomic_read_write(
                __ai_ptr as *const (),
                core::mem::size_of::<u64>() as u64,
            );
            let mut __v5: u64;
            let mut __ret: u64 = 0;
            let __old: u64 = oldts;
            let __new: u64 = newts;
            match (const { core::mem::size_of::<u64>() }) as u64 {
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
            __v5 = __ret;
            __v4 = __v5;
            oldts = __v4;
        }
    }
}

/// Wait until running transaction passes to T_FLUSH state and new transaction
/// can thus be started. Also starts the commit if needed. The function expects
/// running transaction to exist and releases j_state_lock.
fn wait_transaction_locked(journal: *mut journal_s) {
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
    let mut need_to_start: bool = false;
    let tid: u32 = unsafe { (*(*journal).j_running_transaction).t_tid };
    unsafe {
        prepare_to_wait_exclusive(
            core::ptr::addr_of_mut!((*journal).j_wait_transaction_locked),
            core::ptr::addr_of_mut!(wait),
            TASK_UNINTERRUPTIBLE,
        )
    };
    need_to_start = tid_geq(unsafe { (*journal).j_commit_request }, tid) == 0;
    unsafe {
        read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
    }
    if need_to_start {
        unsafe { jbd2_log_start_commit(journal, tid) };
    }
    jbd2_might_wait_for_commit!();
    unsafe { schedule() };
    unsafe {
        finish_wait(
            core::ptr::addr_of_mut!((*journal).j_wait_transaction_locked),
            core::ptr::addr_of_mut!(wait),
        )
    };
}

/// Wait until running transaction transitions from T_SWITCH to T_FLUSH
/// state and new transaction can thus be started. The function releases
/// j_state_lock.
fn wait_transaction_switching(journal: *mut journal_s) {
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
    let mut __v0: i64;
    let __ret_warn_on: i32 = (::slate_support::opaque_is_null(
        unsafe { (*journal).j_running_transaction },
    ) || (unsafe { (*(*journal).j_running_transaction).t_state }) != T_SWITCH) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "757: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 757b - ., 3; .popsection\n# {0}",
                const 757i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_wait_transaction_switching_1,
                sym __slate_asm_string_wait_transaction_switching_2,
                const 167i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "758: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 758b - ., 4; .popsection\n# {0}",
                const 758i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        unsafe {
            read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
        return;
    }
    unsafe {
        prepare_to_wait_exclusive(
            core::ptr::addr_of_mut!((*journal).j_wait_transaction_locked),
            core::ptr::addr_of_mut!(wait),
            TASK_UNINTERRUPTIBLE,
        )
    };
    unsafe {
        read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
    }
    // We don't call jbd2_might_wait_for_commit() here as there's no
    // waiting for outstanding handles happening anymore in T_SWITCH state
    // and handling of reserved handles actually relies on that for
    // correctness.
    unsafe { schedule() };
    unsafe {
        finish_wait(
            core::ptr::addr_of_mut!((*journal).j_wait_transaction_locked),
            core::ptr::addr_of_mut!(wait),
        )
    };
}

fn sub_reserved_credits(journal: *mut journal_s, blocks: i32) {
    atomic_sub(
        blocks,
        unsafe { core::ptr::addr_of_mut!((*journal).j_reserved_credits) },
    );
    unsafe {
        wake_up!(core::ptr::addr_of_mut!((*journal).j_wait_reserved));
    }
}

/// Maximum number of blocks for user transaction payload
fn jbd2_max_user_trans_buffers(journal: *mut journal_s) -> i32 {
    unsafe {
        (*journal).j_max_transaction_buffers
            .wrapping_sub((*journal).j_transaction_overhead_buffers)
    }
}

/// Wait until we can add credits for handle to the running transaction.  Called
/// with j_state_lock held for reading. Returns 0 if handle joined the running
/// transaction. Returns 1 if we had to wait, j_state_lock is dropped, and
/// caller must retry.
///
/// Note: because j_state_lock may be dropped depending on the return
/// value, we need to fake out sparse so ti doesn't complain about a
/// locking imbalance.  Callers of add_transaction_credits will need to
/// make a similar accomodation.
fn add_transaction_credits(
    journal: *mut journal_s,
    blocks: i32,
    rsv_blocks: i32,
) -> i32 {
    let t: *mut transaction_s = unsafe { (*journal).j_running_transaction };
    let mut needed: i32 = 0;
    let total: i32 = blocks.wrapping_add(rsv_blocks);
    // If the current transaction is locked down for commit, wait
    // for the lock to be released.
    if (unsafe { (*t).t_state }) != T_RUNNING {
        let __ret_warn_on: i32 = ((unsafe { (*t).t_state }) >= T_FLUSH) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "759: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 759b - ., 3; .popsection\n# {0}",
                    const 759i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_add_transaction_credits_0,
                    sym __slate_asm_string_add_transaction_credits_1,
                    const 221i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "760: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 760b - ., 4; .popsection\n# {0}",
                    const 760i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
        wait_transaction_locked(journal);
        __acquire!(); // fake out sparse
        return 1;
    }
    // If there is not enough space left in the log to write all
    // potential buffers requested by this operation, we need to
    // stall pending a log checkpoint to free some more log space.
    needed = atomic_add_return(
        total,
        unsafe { core::ptr::addr_of_mut!((*t).t_outstanding_credits) },
    );
    if needed > unsafe { (*journal).j_max_transaction_buffers } {
        // If the current transaction is already too large,
        // then start to commit it: we can then go back and
        // attach this handle to a new transaction.
        atomic_sub(
            total,
            unsafe { core::ptr::addr_of_mut!((*t).t_outstanding_credits) },
        );
        // Is the number of reserved credits in the current transaction too
        // big to fit this handle? Wait until reserved credits are freed.
        if atomic_read(
                unsafe {
                    core::ptr::addr_of_mut!((*journal).j_reserved_credits)
                        as *const __SlateRecord_types_h_188
                },
            )
            .wrapping_add(total) > jbd2_max_user_trans_buffers(journal) {
            unsafe {
                read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
            }
            jbd2_might_wait_for_commit!();
            might_sleep!();
            if atomic_read(
                    unsafe {
                        core::ptr::addr_of_mut!((*journal).j_reserved_credits)
                            as *const __SlateRecord_types_h_188
                    },
                )
                .wrapping_add(total) > jbd2_max_user_trans_buffers(journal) {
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
                let mut __ret: i64 = 0;
                unsafe {
                    init_wait_entry(core::ptr::addr_of_mut!(__wq_entry), false as i32)
                };
                '__slate_break_2: {
                    loop {
                        let __int: i64 = unsafe {
                            prepare_to_wait_event(
                                core::ptr::addr_of_mut!((*journal).j_wait_reserved),
                                core::ptr::addr_of_mut!(__wq_entry),
                                0x00000002i32,
                            )
                        };
                        if atomic_read(
                                unsafe {
                                    core::ptr::addr_of_mut!((*journal).j_reserved_credits)
                                        as *const __SlateRecord_types_h_188
                                },
                            )
                            .wrapping_add(total)
                            <= jbd2_max_user_trans_buffers(journal) {
                            break;
                        }
                        if ___wait_is_interruptible!(0x00000002i32) && __int != 0 {
                            __ret = __int;
                            break '__slate_break_2;
                        }
                        unsafe { schedule() };
                        if atomic_read(
                                unsafe {
                                    core::ptr::addr_of_mut!((*journal).j_reserved_credits)
                                        as *const __SlateRecord_types_h_188
                                },
                            )
                            .wrapping_add(total)
                            <= jbd2_max_user_trans_buffers(journal) {
                            break;
                        }
                    }
                    unsafe {
                        finish_wait(
                            core::ptr::addr_of_mut!((*journal).j_wait_reserved),
                            core::ptr::addr_of_mut!(__wq_entry),
                        )
                    };
                }
                __ret;
            }
            __acquire!(); // fake out sparse
            return 1;
        }
        wait_transaction_locked(journal);
        __acquire!(); // fake out sparse
        return 1;
    }
    // The commit code assumes that it can get enough log space
    // without forcing a checkpoint.  This is *critical* for
    // correctness: a checkpoint of a buffer which is also
    // associated with a committing transaction creates a deadlock,
    // so commit simply cannot force through checkpoints.
    //
    // We must therefore ensure the necessary space in the journal
    // *before* starting to dirty potentially checkpointed buffers
    // in the new transaction.
    if jbd2_log_space_left(journal)
        < unsafe { (*journal).j_max_transaction_buffers as u64 } {
        atomic_sub(
            total,
            unsafe { core::ptr::addr_of_mut!((*t).t_outstanding_credits) },
        );
        unsafe {
            read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
        jbd2_might_wait_for_commit!();
        unsafe {
            write_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
        if jbd2_log_space_left(journal)
            < unsafe { (*journal).j_max_transaction_buffers as u64 } {
            unsafe { __jbd2_log_wait_for_space(journal) };
        }
        unsafe {
            write_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
        __acquire!(); // fake out sparse
        return 1;
    }
    // No reservation? We are done...
    if rsv_blocks == 0 {
        return 0;
    }
    needed = atomic_add_return(
        rsv_blocks,
        unsafe { core::ptr::addr_of_mut!((*journal).j_reserved_credits) },
    );
    // We allow at most half of a transaction to be reserved
    if needed > jbd2_max_user_trans_buffers(journal) / 2 {
        sub_reserved_credits(journal, rsv_blocks);
        atomic_sub(
            total,
            unsafe { core::ptr::addr_of_mut!((*t).t_outstanding_credits) },
        );
        unsafe {
            read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
        jbd2_might_wait_for_commit!();
        might_sleep!();
        if atomic_read(
                unsafe {
                    core::ptr::addr_of_mut!((*journal).j_reserved_credits)
                        as *const __SlateRecord_types_h_188
                },
            )
            .wrapping_add(rsv_blocks) > jbd2_max_user_trans_buffers(journal) / 2 {
            let mut __wq_entry: wait_queue_entry = wait_queue_entry::ZERO;
            {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(__wq_entry) as *mut _)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize)
                };
            }
            let mut __ret: i64 = 0;
            unsafe {
                init_wait_entry(core::ptr::addr_of_mut!(__wq_entry), false as i32)
            };
            '__slate_break_4: {
                loop {
                    let __int: i64 = unsafe {
                        prepare_to_wait_event(
                            core::ptr::addr_of_mut!((*journal).j_wait_reserved),
                            core::ptr::addr_of_mut!(__wq_entry),
                            0x00000002i32,
                        )
                    };
                    if atomic_read(
                            unsafe {
                                core::ptr::addr_of_mut!((*journal).j_reserved_credits)
                                    as *const __SlateRecord_types_h_188
                            },
                        )
                        .wrapping_add(rsv_blocks)
                        <= jbd2_max_user_trans_buffers(journal) / 2 {
                        break;
                    }
                    if ___wait_is_interruptible!(0x00000002i32) && __int != 0 {
                        __ret = __int;
                        break '__slate_break_4;
                    }
                    unsafe { schedule() };
                    if atomic_read(
                            unsafe {
                                core::ptr::addr_of_mut!((*journal).j_reserved_credits)
                                    as *const __SlateRecord_types_h_188
                            },
                        )
                        .wrapping_add(rsv_blocks)
                        <= jbd2_max_user_trans_buffers(journal) / 2 {
                        break;
                    }
                }
                unsafe {
                    finish_wait(
                        core::ptr::addr_of_mut!((*journal).j_wait_reserved),
                        core::ptr::addr_of_mut!(__wq_entry),
                    )
                };
            }
            __ret;
        }
        __acquire!(); // fake out sparse
        return 1;
    }
    0
}

// start_this_handle: Given a handle, deal with any locking or stalling
// needed to make sure that there is enough journal space for the handle
// to begin.  Attach the handle to a transaction and set up the
// transaction's buffer credits.
fn start_this_handle(
    journal: *mut journal_s,
    handle: *mut jbd2_journal_handle,
    mut gfp_mask: u32,
) -> i32 {
    let mut transaction: *mut transaction_s = core::ptr::null_mut();
    let mut new_transaction: *mut transaction_s = core::ptr::null_mut::<transaction_s>();
    let blocks: i32 = unsafe { (*handle).h_total_credits };
    let mut rsv_blocks: i32 = 0;
    let ts: u64 = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(jiffies)) };
    if !::slate_support::opaque_is_null(unsafe { (*handle).h_rsv_handle }) {
        rsv_blocks = unsafe { (*(*handle).h_rsv_handle).h_total_credits };
    }
    // Limit the number of reserved credits to 1/2 of maximum transaction
    // size and limit the number of total credits to not exceed maximum
    // transaction size per operation.
    if rsv_blocks > jbd2_max_user_trans_buffers(journal) / 2
        || rsv_blocks.wrapping_add(blocks) > jbd2_max_user_trans_buffers(journal) {
        unsafe {
            printk__5!(
                c"\x013JBD2: %s wants too many credits credits:%d rsv_credits:%d max:%d\n"
                    .as_ptr() as *mut u8,
                (*get_current()).comm.as_mut_ptr(),
                blocks,
                rsv_blocks,
                jbd2_max_user_trans_buffers(journal)
            );
        }
        let __ret_warn_on: i32 = true as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
            unsafe {
                core::arch::asm!(
                    "761: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 761b - ., 3; .popsection\n# {0}",
                    const 761i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_start_this_handle_1,
                    sym __slate_asm_string_start_this_handle_2,
                    const 334i32,
                    const 2305i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "762: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 762b - ., 4; .popsection\n# {0}",
                    const 762i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
        return ENOSPC.wrapping_neg();
    }
    let mut __wq_entry: core::mem::MaybeUninit<wait_queue_entry> = core::mem::MaybeUninit::uninit();
    let __slate_slot_3: *mut wait_queue_entry = core::ptr::addr_of_mut!(__wq_entry)
        as *mut wait_queue_entry;
    let mut _old: *mut alloc_tag = core::ptr::null_mut();
    let mut _res: *mut () = core::ptr::null_mut();
    '__join_0: {
        '__loop_30: loop {
            if ::slate_support::opaque_is_null(
                unsafe { data_race__3!((*journal).j_running_transaction) },
            ) {
                // If __GFP_FS is not present, then we may be being called from
                // inside the fs writeback layer, so we MUST NOT fail.
                if gfp_mask & __GFP_FS!() == 0 {
                    gfp_mask |= __GFP_NOFAIL!();
                }
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(_res) as *mut *mut ())
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize)
                };
                if mem_alloc_profiling_enabled() {
                    let __slate_auto_bytes = (core::ptr::addr_of_mut!(_old)
                        as *mut *mut alloc_tag) as *mut u8;
                    unsafe {
                        core::ptr::write_bytes(
                            __slate_auto_bytes.add(0usize),
                            0u8,
                            8usize,
                        )
                    };
                    _old = core::ptr::null_mut::<alloc_tag>();
                    _res = unsafe {
                        kmem_cache_alloc_noprof(
                            transaction_cache,
                            gfp_mask | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
                        )
                    };
                    alloc_tag_restore!();
                } else {
                    _res = unsafe {
                        kmem_cache_alloc_noprof(
                            transaction_cache,
                            gfp_mask | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
                        )
                    };
                }
                let __v4: *mut () = _res;
                let __v5: *mut () = __v4;
                new_transaction = __v5 as *mut transaction_s;
                if ::slate_support::opaque_is_null(new_transaction) {
                    return ENOMEM.wrapping_neg();
                }
            }
            // This check is racy but it is just an optimization of allocating new
            // transaction early if there are high chances we'll need it. If we
            // guess wrong, we'll retry or free unused transaction.
            jbd2_debug__2!(c"New handle %p going live.\n".as_ptr() as *mut u8, handle);
            // We need to hold j_state_lock until t_updates has been incremented,
            // for proper journal barrier handling
            loop {
                unsafe {
                    read_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
                }
                if unlikely__2!((unsafe { (*journal).j_flags }) & (JBD2_UNMOUNT as u64))
                    != 0 {
                    unsafe {
                        core::arch::asm!(
                            "763: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 763b - ., 3; .popsection\n# {0}",
                            const 763i32,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                            sym __slate_asm_string_start_this_handle_6,
                            sym __slate_asm_string_start_this_handle_7,
                            const 365i32,
                            const 0i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                    }
                    unsafe { core::hint::unreachable_unchecked() };
                }
                if is_journal_aborted(journal) != 0
                    || (unsafe { (*journal).j_errno }) != 0
                        && (unsafe { (*journal).j_flags }) & (JBD2_ACK_ERR as u64) == 0 {
                    unsafe {
                        read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
                    }
                    jbd2_journal_free_transaction(new_transaction);
                    return EROFS.wrapping_neg();
                } else {
                    // Wait on the journal's transaction barrier if necessary. Specifically
                    // we allow reserved handles to proceed because otherwise commit could
                    // deadlock on page writeback not being able to complete.
                    if (unsafe { (*handle).__slate_bits_0.__get_h_reserved() as i32 })
                        == 0 && (unsafe { (*journal).j_barrier_count }) != 0 {
                        unsafe {
                            read_unlock!(
                                core::ptr::addr_of_mut!((*journal).j_state_lock)
                            );
                        }
                        might_sleep!();
                        if (unsafe { (*journal).j_barrier_count }) != 0 {
                            let __slate_auto_bytes = __slate_slot_3 as *mut u8;
                            unsafe {
                                core::ptr::write_bytes(
                                    __slate_auto_bytes.add(0usize),
                                    0u8,
                                    40usize,
                                )
                            };
                            let mut __ret: i64 = 0;
                            unsafe {
                                init_wait_entry(
                                    core::ptr::addr_of_mut!(*__slate_slot_3),
                                    false as i32,
                                )
                            };
                            loop {
                                let __int: i64 = unsafe {
                                    prepare_to_wait_event(
                                        core::ptr::addr_of_mut!((*journal).j_wait_transaction_locked),
                                        core::ptr::addr_of_mut!(*__slate_slot_3),
                                        0x00000002i32,
                                    )
                                };
                                if (unsafe { (*journal).j_barrier_count }) == 0 {
                                    break;
                                } else {
                                    unsafe { schedule() };
                                    if (unsafe { (*journal).j_barrier_count }) == 0 {
                                        break;
                                    }
                                }
                            }
                            unsafe {
                                finish_wait(
                                    core::ptr::addr_of_mut!((*journal).j_wait_transaction_locked),
                                    core::ptr::addr_of_mut!(*__slate_slot_3),
                                )
                            };
                            __ret;
                        }
                    } else {
                        if ::slate_support::opaque_is_null(
                            unsafe { (*journal).j_running_transaction },
                        ) {
                            unsafe {
                                read_unlock!(
                                    core::ptr::addr_of_mut!((*journal).j_state_lock)
                                );
                            }
                            if ::slate_support::opaque_is_null(new_transaction) {
                                continue '__loop_30;
                            } else {
                                unsafe {
                                    write_lock!(
                                        core::ptr::addr_of_mut!((*journal).j_state_lock)
                                    );
                                }
                                if ::slate_support::opaque_is_null(
                                    unsafe { (*journal).j_running_transaction },
                                )
                                    && ((unsafe {
                                        (*handle).__slate_bits_0.__get_h_reserved() as i32
                                    }) != 0 || (unsafe { (*journal).j_barrier_count }) == 0) {
                                    jbd2_get_transaction(journal, new_transaction);
                                    new_transaction = core::ptr::null_mut::<transaction_s>();
                                }
                                unsafe {
                                    write_unlock!(
                                        core::ptr::addr_of_mut!((*journal).j_state_lock)
                                    );
                                }
                            }
                        } else {
                            transaction = unsafe { (*journal).j_running_transaction };
                            if (unsafe {
                                (*handle).__slate_bits_0.__get_h_reserved() as i32
                            }) == 0 {
                                // We may have dropped j_state_lock - restart in that case
                                if add_transaction_credits(journal, blocks, rsv_blocks)
                                    != 0 {
                                    // add_transaction_credits releases
                                    // j_state_lock on a non-zero return
                                    __release!();
                                } else {
                                    break '__join_0;
                                }
                            } else {
                                // We have handle reserved so we are allowed to join T_LOCKED
                                // transaction and we don't have to check for transaction size
                                // and journal space. But we still have to wait while running
                                // transaction is being switched to a committing one as it
                                // won't wait for any handles anymore.
                                if (unsafe { (*transaction).t_state }) == T_SWITCH {
                                    wait_transaction_switching(journal);
                                } else {
                                    break '__loop_30;
                                }
                            }
                        }
                    }
                }
            }
        }
        sub_reserved_credits(journal, blocks);
        unsafe { (*handle).__slate_bits_0.__set_h_reserved(0u8) };
    }
    // OK, account for the buffers that this operation expects to
    // use and add the handle to the running transaction.
    update_t_max_wait(transaction, ts);
    unsafe {
        (*handle).__slate_anon_0.h_transaction = transaction;
        (*handle).h_requested_credits = blocks as u32;
        (*handle).h_revoke_credits_requested = (*handle).h_revoke_credits;
        (*handle).h_start_jiffies = core::ptr::read_volatile(
            core::ptr::addr_of!(jiffies),
        );
    }
    atomic_inc(unsafe { core::ptr::addr_of_mut!((*transaction).t_updates) });
    atomic_inc(unsafe { core::ptr::addr_of_mut!((*transaction).t_handle_count) });
    jbd2_debug__7!(
        c"Handle %p given %d credits (total %d, free %lu)\n".as_ptr() as *mut u8,
        handle,
        blocks,
        atomic_read(
            unsafe {
                core::ptr::addr_of_mut!((*transaction).t_outstanding_credits)
                    as *const __SlateRecord_types_h_188
            },
        ),
        jbd2_log_space_left(journal)
    );
    unsafe {
        read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        (*get_current()).journal_info = handle as *mut ();
    }
    rwsem_acquire_read!();
    jbd2_journal_free_transaction(new_transaction);
    // Ensure that no allocations done while the transaction is open are
    // going to recurse back to the fs layer.
    unsafe {
        (*handle).saved_alloc_context = memalloc_nofs_save();
    }
    0
}

/// Allocate a new handle.  This should probably be in a slab...
fn new_handle(nblocks: i32) -> *mut jbd2_journal_handle {
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = unsafe {
            kmem_cache_alloc_noprof(
                jbd2_handle_cache,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
            )
        };
        alloc_tag_restore!();
    } else {
        _res = unsafe {
            kmem_cache_alloc_noprof(
                jbd2_handle_cache,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
            )
        };
    }
    __v1 = _res;
    __v0 = __v1;
    let handle: *mut jbd2_journal_handle = __v0 as *mut jbd2_journal_handle;
    if ::slate_support::opaque_is_null(handle) {
        return core::ptr::null_mut::<jbd2_journal_handle>();
    }
    unsafe {
        (*handle).h_total_credits = nblocks;
        (*handle).h_ref = 1;
    }
    handle
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2__journal_start")]
extern "C" fn jbd2__journal_start(
    journal: *mut journal_s,
    mut nblocks: i32,
    rsv_blocks: i32,
    revoke_records: i32,
    gfp_mask: u32,
    r#type: u32,
    line_no: u32,
) -> *mut jbd2_journal_handle {
    let mut handle: *mut jbd2_journal_handle = journal_current_handle();
    let mut err: i32 = 0;
    if ::slate_support::opaque_is_null(journal) {
        return ERR_PTR(EROFS.wrapping_neg() as i64) as *mut jbd2_journal_handle;
    }
    if !::slate_support::opaque_is_null(handle) {
        let mut __v0: i64;
        let __ret_warn_on: i32 = ((unsafe {
            (*(*handle).__slate_anon_0.h_transaction).t_journal
        }) != journal) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "764: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 764b - ., 3; .popsection\n# {0}",
                    const 764i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_jbd2__journal_start_1,
                    sym __slate_asm_string_jbd2__journal_start_2,
                    const 477i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "765: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 765b - ., 4; .popsection\n# {0}",
                    const 765i32,
                    options(nostack, att_syntax),
                );
            }
        }
        __v0 = (__ret_warn_on != 0) as i64;
        if __v0 != 0 {
            return ERR_PTR(EINVAL.wrapping_neg() as i64) as *mut jbd2_journal_handle;
        }
        unsafe {
            (*handle).h_ref = (*handle).h_ref.wrapping_add(1);
        }
        return handle;
    }
    nblocks = nblocks
        .wrapping_add(
            revoke_records
                .wrapping_add(unsafe { (*journal).j_revoke_records_per_block })
                .wrapping_sub(1) / unsafe { (*journal).j_revoke_records_per_block },
        );
    handle = new_handle(nblocks);
    if ::slate_support::opaque_is_null(handle) {
        return ERR_PTR(ENOMEM.wrapping_neg() as i64) as *mut jbd2_journal_handle;
    }
    if rsv_blocks != 0 {
        let mut rsv_handle: *mut jbd2_journal_handle = core::ptr::null_mut();
        rsv_handle = new_handle(rsv_blocks);
        if ::slate_support::opaque_is_null(rsv_handle) {
            jbd2_free_handle(handle);
            return ERR_PTR(ENOMEM.wrapping_neg() as i64) as *mut jbd2_journal_handle;
        }
        unsafe { (*rsv_handle).__slate_bits_0.__set_h_reserved(1u8) };
        unsafe {
            (*rsv_handle).__slate_anon_0.h_journal = journal;
            (*handle).h_rsv_handle = rsv_handle;
        }
    }
    unsafe {
        (*handle).h_revoke_credits = revoke_records;
    }
    err = start_this_handle(journal, handle, gfp_mask);
    if err < 0 {
        if !::slate_support::opaque_is_null(unsafe { (*handle).h_rsv_handle }) {
            jbd2_free_handle(unsafe { (*handle).h_rsv_handle });
        }
        jbd2_free_handle(handle);
        return ERR_PTR(err as i64) as *mut jbd2_journal_handle;
    }
    unsafe {
        (*handle).h_type = r#type as u8;
        (*handle).h_line_no = line_no as u16;
    }
    unsafe {
        trace_jbd2_handle_start(
            (*(*journal).j_fs_dev).bd_dev,
            (*(*handle).__slate_anon_0.h_transaction).t_tid,
            r#type,
            line_no,
            nblocks,
        )
    };
    handle
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_jbd2__journal_start_766: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut journal_s, i32, i32, i32, u32, u32, u32) -> *mut jbd2_journal_handle>, *mut ()>(
        Some(jbd2__journal_start),
    )
};

/// jbd2_journal_start() - Obtain a new handle.
/// @journal: Journal to start transaction on.
/// @nblocks: number of block buffer we might modify
///
/// We make sure that the transaction can guarantee at least nblocks of
/// modified buffers in the log.  We block until the log can guarantee
/// that much space. Additionally, if rsv_blocks > 0, we also create another
/// handle with rsv_blocks reserved blocks in the journal. This handle is
/// stored in h_rsv_handle. It is not attached to any particular transaction
/// and thus doesn't block transaction commit. If the caller uses this reserved
/// handle, it has to set h_rsv_handle to NULL as otherwise jbd2_journal_stop()
/// on the parent handle will dispose the reserved one. Reserved handle has to
/// be converted to a normal handle using jbd2_journal_start_reserved() before
/// it can be used.
///
/// Return a pointer to a newly allocated handle, or an ERR_PTR() value
/// on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_start")]
extern "C" fn jbd2_journal_start(
    journal: *mut journal_s,
    nblocks: i32,
) -> *mut jbd2_journal_handle {
    jbd2__journal_start(journal, nblocks, 0i32, 0i32, GFP_NOFS!(), 0u32, 0u32)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_jbd2_journal_start_767: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut journal_s, i32) -> *mut jbd2_journal_handle>, *mut ()>(
        Some(jbd2_journal_start),
    )
};

fn __jbd2_journal_unreserve_handle(
    handle: *mut jbd2_journal_handle,
    t: *mut transaction_s,
) {
    let journal: *mut journal_s = unsafe { (*handle).__slate_anon_0.h_journal };
    let __ret_warn_on: i32 = ((unsafe {
        (*handle).__slate_bits_0.__get_h_reserved() as i32
    }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "768: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 768b - ., 3; .popsection\n# {0}",
                const 768i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___jbd2_journal_unreserve_handle_0,
                sym __slate_asm_string___jbd2_journal_unreserve_handle_1,
                const 549i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "769: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 769b - ., 4; .popsection\n# {0}",
                const 769i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    sub_reserved_credits(journal, unsafe { (*handle).h_total_credits });
    if !::slate_support::opaque_is_null(t) {
        unsafe {
            atomic_sub(
                (*handle).h_total_credits,
                core::ptr::addr_of_mut!((*t).t_outstanding_credits),
            )
        };
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_free_reserved")]
extern "C" fn jbd2_journal_free_reserved(handle: *mut jbd2_journal_handle) {
    let journal: *mut journal_s = unsafe { (*handle).__slate_anon_0.h_journal };
    // Get j_state_lock to pin running transaction if it exists
    unsafe {
        read_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
    }
    __jbd2_journal_unreserve_handle(handle, unsafe { (*journal).j_running_transaction });
    unsafe {
        read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
    }
    jbd2_free_handle(handle);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_jbd2_journal_free_reserved_770: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut jbd2_journal_handle)>, *mut ()>(
        Some(jbd2_journal_free_reserved),
    )
};

/// jbd2_journal_start_reserved() - start reserved handle
/// @handle: handle to start
/// @type: for handle statistics
/// @line_no: for handle statistics
///
/// Start handle that has been previously reserved with jbd2_journal_reserve().
/// This attaches @handle to the running transaction (or creates one if there's
/// not transaction running). Unlike jbd2_journal_start() this function cannot
/// block on journal commit, checkpointing, or similar stuff. It can block on
/// memory allocation or frozen journal though.
///
/// Return 0 on success, non-zero on error - handle is freed in that case.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_start_reserved")]
extern "C" fn jbd2_journal_start_reserved(
    handle: *mut jbd2_journal_handle,
    r#type: u32,
    line_no: u32,
) -> i32 {
    let journal: *mut journal_s = unsafe { (*handle).__slate_anon_0.h_journal };
    let mut ret: i32 = EIO.wrapping_neg();
    let mut __v0: i64;
    let __ret_warn_on: i32 = ((unsafe {
        (*handle).__slate_bits_0.__get_h_reserved() as i32
    }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "771: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 771b - ., 3; .popsection\n# {0}",
                const 771i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_jbd2_journal_start_reserved_1,
                sym __slate_asm_string_jbd2_journal_start_reserved_2,
                const 587i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "772: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 772b - ., 4; .popsection\n# {0}",
                const 772i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        // Someone passed in normal handle? Just stop it.
        jbd2_journal_stop(handle);
        return ret;
    }
    // Usefulness of mixing of reserved and unreserved handles is
    // questionable. So far nobody seems to need it so just error out.
    let mut __v3: i64;
    let __ret_warn_on: i32 = !::slate_support::opaque_is_null(
        unsafe { (*get_current()).journal_info },
    ) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "773: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 773b - ., 3; .popsection\n# {0}",
                const 773i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_jbd2_journal_start_reserved_4,
                sym __slate_asm_string_jbd2_journal_start_reserved_5,
                const 596i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "774: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 774b - ., 4; .popsection\n# {0}",
                const 774i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v3 = (__ret_warn_on != 0) as i64;
    if __v3 != 0 {
        jbd2_journal_free_reserved(handle);
        return ret;
    }
    unsafe {
        (*handle).__slate_anon_0.h_journal = core::ptr::null_mut::<journal_s>();
    }
    // GFP_NOFS is here because callers are likely from writeback or
    // similarly constrained call sites
    ret = start_this_handle(journal, handle, GFP_NOFS!());
    if ret < 0 {
        unsafe {
            (*handle).__slate_anon_0.h_journal = journal;
        }
        jbd2_journal_free_reserved(handle);
        return ret;
    }
    unsafe {
        (*handle).h_type = r#type as u8;
        (*handle).h_line_no = line_no as u16;
    }
    unsafe {
        trace_jbd2_handle_start(
            (*(*journal).j_fs_dev).bd_dev,
            (*(*handle).__slate_anon_0.h_transaction).t_tid,
            r#type,
            line_no,
            (*handle).h_total_credits,
        )
    };
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_jbd2_journal_start_reserved_775: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut jbd2_journal_handle, u32, u32) -> i32>, *mut ()>(
        Some(jbd2_journal_start_reserved),
    )
};

/// jbd2_journal_extend() - extend buffer credits.
/// @handle:  handle to 'extend'
/// @nblocks: nr blocks to try to extend by.
/// @revoke_records: number of revoke records to try to extend by.
///
/// Some transactions, such as large extends and truncates, can be done
/// atomically all at once or in several stages.  The operation requests
/// a credit for a number of buffer modifications in advance, but can
/// extend its credit if it needs more.
///
/// jbd2_journal_extend tries to give the running handle more buffer credits.
/// It does not guarantee that allocation - this is a best-effort only.
/// The calling process MUST be able to deal cleanly with a failure to
/// extend here.
///
/// Return 0 on success, non-zero on failure.
///
/// return code < 0 implies an error
/// return code > 0 implies normal transaction-full status.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_extend")]
extern "C" fn jbd2_journal_extend(
    handle: *mut jbd2_journal_handle,
    mut nblocks: i32,
    revoke_records: i32,
) -> i32 {
    let transaction: *mut transaction_s = unsafe {
        (*handle).__slate_anon_0.h_transaction
    };
    let mut journal: *mut journal_s = core::ptr::null_mut();
    let mut result: i32 = 0;
    let mut wanted: i32 = 0;
    if is_handle_aborted(handle) != 0 {
        return EROFS.wrapping_neg();
    }
    journal = unsafe { (*transaction).t_journal };
    result = 1;
    unsafe {
        read_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
    }
    // Don't extend a locked-down transaction!
    if (unsafe { (*transaction).t_state }) != T_RUNNING {
        jbd2_debug!();
    } else {
        nblocks = nblocks
            .wrapping_add(
                unsafe {
                    ((*handle).h_revoke_credits_requested
                            .wrapping_add(revoke_records)
                            .wrapping_add((*journal).j_revoke_records_per_block)
                            .wrapping_sub(1) / (*journal).j_revoke_records_per_block)
                        .wrapping_sub(
                            (*handle).h_revoke_credits_requested
                                .wrapping_add((*journal).j_revoke_records_per_block)
                                .wrapping_sub(1) / (*journal).j_revoke_records_per_block,
                        )
                },
            );
        wanted = atomic_add_return(
            nblocks,
            unsafe { core::ptr::addr_of_mut!((*transaction).t_outstanding_credits) },
        );
        if wanted > unsafe { (*journal).j_max_transaction_buffers } {
            jbd2_debug!();
            atomic_sub(
                nblocks,
                unsafe { core::ptr::addr_of_mut!((*transaction).t_outstanding_credits) },
            );
        } else {
            unsafe {
                trace_jbd2_handle_extend(
                    (*(*journal).j_fs_dev).bd_dev,
                    (*transaction).t_tid,
                    (*handle).h_type as u32,
                    (*handle).h_line_no as u32,
                    (*handle).h_total_credits,
                    nblocks,
                )
            };
            unsafe {
                (*handle).h_total_credits = (*handle).h_total_credits
                    .wrapping_add(nblocks);
                (*handle).h_requested_credits = (*handle).h_requested_credits
                    .wrapping_add(nblocks as u32);
                (*handle).h_revoke_credits = (*handle).h_revoke_credits
                    .wrapping_add(revoke_records);
                (*handle).h_revoke_credits_requested = (*handle).h_revoke_credits_requested
                    .wrapping_add(revoke_records);
            }
            result = 0;
            jbd2_debug!();
        }
    }
    unsafe {
        read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
    }
    result
}

fn stop_this_handle(handle: *mut jbd2_journal_handle) {
    let transaction: *mut transaction_s = unsafe {
        (*handle).__slate_anon_0.h_transaction
    };
    let journal: *mut journal_s = unsafe { (*transaction).t_journal };
    let mut revokes: i32 = 0;
    if unlikely!(!(journal_current_handle() == handle)) != 0 {
        unsafe {
            core::arch::asm!(
                "776: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 776b - ., 3; .popsection\n# {0}",
                const 776i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_stop_this_handle_0,
                sym __slate_asm_string_stop_this_handle_1,
                const 704i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    if unlikely!(
        !(atomic_read(
            unsafe {
                core::ptr::addr_of_mut!((*transaction).t_updates)
                    as *const __SlateRecord_types_h_188
            },
        ) > 0)
    ) != 0 {
        unsafe {
            core::arch::asm!(
                "777: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 777b - ., 3; .popsection\n# {0}",
                const 777i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_stop_this_handle_2,
                sym __slate_asm_string_stop_this_handle_3,
                const 705i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        (*get_current()).journal_info = core::ptr::null_mut::<()>();
    }
    // Subtract necessary revoke descriptor blocks from handle credits. We
    // take care to account only for revoke descriptor blocks the
    // transaction will really need as large sequences of transactions with
    // small numbers of revokes are relatively common.
    revokes = unsafe {
        (*handle).h_revoke_credits_requested.wrapping_sub((*handle).h_revoke_credits)
    };
    if revokes != 0 {
        let mut t_revokes: i32 = 0;
        let mut revoke_descriptors: i32 = 0;
        let rr_per_blk: i32 = unsafe { (*journal).j_revoke_records_per_block };
        let __ret_warn_on: i32 = (revokes.wrapping_add(rr_per_blk).wrapping_sub(1)
            / rr_per_blk > unsafe { (*handle).h_total_credits }) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "778: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 778b - ., 3; .popsection\n# {0}",
                    const 778i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_stop_this_handle_4,
                    sym __slate_asm_string_stop_this_handle_5,
                    const 719i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "779: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 779b - ., 4; .popsection\n# {0}",
                    const 779i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
        t_revokes = atomic_add_return(
            revokes,
            unsafe { core::ptr::addr_of_mut!((*transaction).t_outstanding_revokes) },
        );
        revoke_descriptors = (t_revokes.wrapping_add(rr_per_blk).wrapping_sub(1)
                / rr_per_blk)
            .wrapping_sub(
                t_revokes.wrapping_sub(revokes).wrapping_add(rr_per_blk).wrapping_sub(1)
                    / rr_per_blk,
            );
        unsafe {
            (*handle).h_total_credits = (*handle).h_total_credits
                .wrapping_sub(revoke_descriptors);
        }
    }
    unsafe {
        atomic_sub(
            (*handle).h_total_credits,
            core::ptr::addr_of_mut!((*transaction).t_outstanding_credits),
        )
    };
    if !::slate_support::opaque_is_null(unsafe { (*handle).h_rsv_handle }) {
        __jbd2_journal_unreserve_handle(unsafe { (*handle).h_rsv_handle }, transaction);
    }
    if atomic_dec_and_test(
        unsafe { core::ptr::addr_of_mut!((*transaction).t_updates) },
    ) {
        unsafe {
            wake_up!(core::ptr::addr_of_mut!((*journal).j_wait_updates));
        }
    }
    rwsem_release!();
    // Scope of the GFP_NOFS context is over here and so we can restore the
    // original alloc context.
    memalloc_nofs_restore(unsafe { (*handle).saved_alloc_context });
}

/// jbd2__journal_restart() - restart a handle .
/// @handle:  handle to restart
/// @nblocks: nr credits requested
/// @revoke_records: number of revoke record credits requested
/// @gfp_mask: memory allocation flags (for start_this_handle)
///
/// Restart a handle for a multi-transaction filesystem
/// operation.
///
/// If the jbd2_journal_extend() call above fails to grant new buffer credits
/// to a running handle, a call to jbd2_journal_restart will commit the
/// handle's transaction so far and reattach the handle to a new
/// transaction capable of guaranteeing the requested number of
/// credits. We preserve reserved handle if there's any attached to the
/// passed in handle.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2__journal_restart")]
extern "C" fn jbd2__journal_restart(
    handle: *mut jbd2_journal_handle,
    nblocks: i32,
    revoke_records: i32,
    gfp_mask: u32,
) -> i32 {
    let transaction: *mut transaction_s = unsafe {
        (*handle).__slate_anon_0.h_transaction
    };
    let mut journal: *mut journal_s = core::ptr::null_mut();
    let mut tid: u32 = 0;
    let mut need_to_start: bool = false;
    let mut ret: i32 = 0;
    // If we've had an abort of any type, don't even think about
    // actually doing the restart!
    if is_handle_aborted(handle) != 0 {
        return 0;
    }
    journal = unsafe { (*transaction).t_journal };
    tid = unsafe { (*transaction).t_tid };
    // First unlink the handle from its current transaction, and start the
    // commit on that.
    jbd2_debug!();
    stop_this_handle(handle);
    unsafe {
        (*handle).__slate_anon_0.h_transaction = core::ptr::null_mut::<transaction_s>();
    }
    // TODO: If we use READ_ONCE / WRITE_ONCE for j_commit_request we can
    // get rid of pointless j_state_lock traffic like this.
    unsafe {
        read_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
    }
    need_to_start = tid_geq(unsafe { (*journal).j_commit_request }, tid) == 0;
    unsafe {
        read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
    }
    if need_to_start {
        unsafe { jbd2_log_start_commit(journal, tid) };
    }
    unsafe {
        (*handle).h_total_credits = nblocks
            .wrapping_add(
                revoke_records
                    .wrapping_add((*journal).j_revoke_records_per_block)
                    .wrapping_sub(1) / (*journal).j_revoke_records_per_block,
            );
        (*handle).h_revoke_credits = revoke_records;
    }
    ret = start_this_handle(journal, handle, gfp_mask);
    unsafe {
        trace_jbd2_handle_restart(
            (*(*journal).j_fs_dev).bd_dev,
            if ret != 0 {
                0u32
            } else {
                (*(*handle).__slate_anon_0.h_transaction).t_tid
            },
            (*handle).h_type as u32,
            (*handle).h_line_no as u32,
            (*handle).h_total_credits,
        )
    };
    ret
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_jbd2__journal_restart_780: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut jbd2_journal_handle, i32, i32, u32) -> i32>, *mut ()>(
        Some(jbd2__journal_restart),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_restart")]
extern "C" fn jbd2_journal_restart(
    handle: *mut jbd2_journal_handle,
    nblocks: i32,
) -> i32 {
    jbd2__journal_restart(handle, nblocks, 0i32, GFP_NOFS!())
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_jbd2_journal_restart_781: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut jbd2_journal_handle, i32) -> i32>, *mut ()>(
        Some(jbd2_journal_restart),
    )
};

/// Waits for any outstanding t_updates to finish.
/// This is called with write j_state_lock held.
#[unsafe(no_mangle)]
extern "C" fn jbd2_journal_wait_updates(journal: *mut journal_s) {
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
        // Note that the running transaction can get freed under us if
        // this transaction is getting committed in
        // jbd2_journal_commit_transaction() ->
        // jbd2_journal_free_transaction(). This can only happen when we
        // release j_state_lock -> schedule() -> acquire j_state_lock.
        // Hence we should everytime retrieve new j_running_transaction
        // value (after j_state_lock release acquire cycle), else it may
        // lead to use-after-free of old freed transaction.
        let transaction: *mut transaction_s = unsafe {
            (*journal).j_running_transaction
        };
        if ::slate_support::opaque_is_null(transaction) {
            break;
        }
        unsafe {
            prepare_to_wait(
                core::ptr::addr_of_mut!((*journal).j_wait_updates),
                core::ptr::addr_of_mut!(wait),
                TASK_UNINTERRUPTIBLE,
            )
        };
        if atomic_read(
            unsafe {
                core::ptr::addr_of_mut!((*transaction).t_updates)
                    as *const __SlateRecord_types_h_188
            },
        ) == 0 {
            unsafe {
                finish_wait(
                    core::ptr::addr_of_mut!((*journal).j_wait_updates),
                    core::ptr::addr_of_mut!(wait),
                )
            };
            break;
        }
        unsafe {
            write_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
        unsafe { schedule() };
        unsafe {
            finish_wait(
                core::ptr::addr_of_mut!((*journal).j_wait_updates),
                core::ptr::addr_of_mut!(wait),
            )
        };
        unsafe {
            write_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
    }
}

/// jbd2_journal_lock_updates () - establish a transaction barrier.
/// @journal:  Journal to establish a barrier on.
///
/// This locks out any further updates from being started, and blocks
/// until all existing updates have completed, returning only once the
/// journal is in a quiescent state with no updates running.
///
/// The journal lock should not be held on entry.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_lock_updates")]
extern "C" fn jbd2_journal_lock_updates(journal: *mut journal_s) {
    jbd2_might_wait_for_commit!();
    unsafe {
        write_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        (*journal).j_barrier_count = (*journal).j_barrier_count.wrapping_add(1);
    }
    // Wait until there are no reserved handles
    if atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*journal).j_reserved_credits)
                as *const __SlateRecord_types_h_188
        },
    ) != 0 {
        unsafe {
            write_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
        might_sleep!();
        if atomic_read(
            unsafe {
                core::ptr::addr_of_mut!((*journal).j_reserved_credits)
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
            unsafe {
                init_wait_entry(core::ptr::addr_of_mut!(__wq_entry), false as i32)
            };
            '__slate_break_0: {
                loop {
                    let __int: i64 = unsafe {
                        prepare_to_wait_event(
                            core::ptr::addr_of_mut!((*journal).j_wait_reserved),
                            core::ptr::addr_of_mut!(__wq_entry),
                            0x00000002i32,
                        )
                    };
                    if atomic_read(
                        unsafe {
                            core::ptr::addr_of_mut!((*journal).j_reserved_credits)
                                as *const __SlateRecord_types_h_188
                        },
                    ) == 0 {
                        break;
                    }
                    if ___wait_is_interruptible!(0x00000002i32) && __int != 0 {
                        __ret = __int;
                        break '__slate_break_0;
                    }
                    unsafe { schedule() };
                    if atomic_read(
                        unsafe {
                            core::ptr::addr_of_mut!((*journal).j_reserved_credits)
                                as *const __SlateRecord_types_h_188
                        },
                    ) == 0 {
                        break;
                    }
                }
                unsafe {
                    finish_wait(
                        core::ptr::addr_of_mut!((*journal).j_wait_reserved),
                        core::ptr::addr_of_mut!(__wq_entry),
                    )
                };
            }
            __ret;
        }
        unsafe {
            write_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
    }
    // Wait until there are no running t_updates
    jbd2_journal_wait_updates(journal);
    unsafe {
        write_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
    }
    // We have now established a barrier against other normal updates, but
    // we also need to barrier against other jbd2_journal_lock_updates() calls
    // to make sure that we serialise special journal-locked operations
    // too.
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*journal).j_barrier)) };
}

/// jbd2_journal_unlock_updates () - release barrier
/// @journal:  Journal to release the barrier on.
///
/// Release a transaction barrier obtained with jbd2_journal_lock_updates().
///
/// Should be called without the journal lock held.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_unlock_updates")]
extern "C" fn jbd2_journal_unlock_updates(journal: *mut journal_s) {
    if unlikely!(!((unsafe { (*journal).j_barrier_count }) != 0)) != 0 {
        unsafe {
            core::arch::asm!(
                "782: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 782b - ., 3; .popsection\n# {0}",
                const 782i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_jbd2_journal_unlock_updates_0,
                sym __slate_asm_string_jbd2_journal_unlock_updates_1,
                const 899i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*journal).j_barrier)) };
    unsafe {
        write_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        (*journal).j_barrier_count = (*journal).j_barrier_count.wrapping_sub(1);
        write_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        wake_up_all!(core::ptr::addr_of_mut!((*journal).j_wait_transaction_locked));
    }
}

fn warn_dirty_buffer(bh: *mut buffer_head) {
    unsafe {
        printk__3!(
            c"\x014JBD2: Spotted dirty metadata buffer (dev = %pg, blocknr = %llu). There's a risk of filesystem corruption in case of system crash.\n"
                .as_ptr() as *mut u8,
            (*bh).b_bdev,
            (*bh).b_blocknr as u64
        );
    }
}

// Call t_frozen trigger and copy buffer data into jh->b_frozen_data.
fn jbd2_freeze_jh_data(jh: *mut journal_head) {
    let mut source: *mut u8 = core::ptr::null_mut();
    let bh: *mut buffer_head = jh2bh(jh);
    let val: i32 = buffer_uptodate(bh as *const buffer_head);
    if val == 0 {
        printk__3!(
            c"\x013JBD2 unexpected failure: %s: %s;\n".as_ptr() as *mut u8,
            c"jbd2_freeze_jh_data".as_ptr() as *mut u8,
            c"buffer_uptodate(bh)".as_ptr() as *mut u8
        );
        printk!(c"\x013Possible IO failure.\n\n".as_ptr() as *mut u8);
    }
    val;
    source = kmap_local_folio(
        unsafe { (*bh).__slate_anon_2.b_folio as *const folio },
        bh_offset(bh as *const buffer_head),
    ) as *mut u8;
    // Fire data frozen trigger just before we copy the data
    jbd2_buffer_frozen_trigger(jh, source as *mut (), unsafe { (*jh).b_triggers });
    unsafe { memcpy((*jh).b_frozen_data as *mut (), source as *const (), (*bh).b_size) };
    __kunmap_local(source as *const ());
    // Now that the frozen data is saved off, we need to store any matching
    // triggers.
    unsafe {
        (*jh).b_frozen_triggers = (*jh).b_triggers;
    }
}

/// If the buffer is already part of the current transaction, then there
/// is nothing we need to do.  If it is already part of a prior
/// transaction which we are still committing to disk, then we need to
/// make sure that we do not overwrite the old copy: we do copy-out to
/// preserve the copy going to disk.  We also account the buffer against
/// the handle's metadata buffer credits (unless the buffer is already
/// part of the transaction, that is).
fn do_get_write_access(
    handle: *mut jbd2_journal_handle,
    jh: *mut journal_head,
    force_copy: i32,
) -> i32 {
    let mut __slate_compound_16: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_17: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut bh: *mut buffer_head = core::ptr::null_mut();
    let transaction: *mut transaction_s = unsafe {
        (*handle).__slate_anon_0.h_transaction
    };
    let mut journal: *mut journal_s = core::ptr::null_mut();
    let mut error: i32 = 0;
    let mut frozen_buffer: *mut u8 = core::ptr::null_mut::<u8>();
    let mut start_lock: u64 = 0;
    let mut time_lock: u64 = 0;
    journal = unsafe { (*transaction).t_journal };
    jbd2_debug!();
    JBUFFER_TRACE!();
    '__slate_break_1: {
        '__slate_break_2: {
            loop {
                bh = jh2bh(jh);
                // @@@ Need to check for errors here at some point.
                start_lock = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                };
                lock_buffer(bh);
                spin_lock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                // If it takes too long to lock the buffer, trace it
                time_lock = jbd2_time_diff(
                    start_lock,
                    unsafe { core::ptr::read_volatile(core::ptr::addr_of!(jiffies)) },
                );
                if time_lock > ((HZ / 10) as u64) {
                    trace_jbd2_lock_buffer_stall(
                        unsafe { (*(*bh).b_bdev).bd_dev },
                        jiffies_to_msecs(time_lock) as u64,
                    );
                }
                // We now hold the buffer lock so it is safe to query the buffer
                // state.  Is the buffer dirty?
                //
                // If so, there are two possibilities.  The buffer may be
                // non-journaled, and undergoing a quite legitimate writeback.
                // Otherwise, it is journaled, and we don't expect dirty buffers
                // in that state (the buffers should be marked JBD_Dirty
                // instead.)  So either the IO is being done under our own
                // control and this is a bug, or it's a third party IO such as
                // dump(8) (which may leave the buffer scheduled for read ---
                // ie. locked but not dirty) or tune2fs (which may actually have
                // the buffer dirtied, ugh.)
                if buffer_dirty(bh as *const buffer_head) != 0
                    && !::slate_support::opaque_is_null(unsafe { (*jh).b_transaction }) {
                    warn_dirty_buffer(bh);
                    // We need to clean the dirty flag and we must do it under the
                    // buffer lock to be sure we don't race with running write-out.
                    JBUFFER_TRACE!();
                    clear_buffer_dirty(bh);
                    // The buffer is going to be added to BJ_Reserved list now and
                    // nothing guarantees jbd2_journal_dirty_metadata() will be
                    // ever called for it. So we need to set jbddirty bit here to
                    // make sure the buffer is dirtied and written out when the
                    // journaling machinery is done with it.
                    set_buffer_jbddirty(bh);
                }
                error = EROFS.wrapping_neg();
                if is_handle_aborted(handle) != 0 {
                    spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                    unsafe { unlock_buffer(bh) };
                    break '__slate_break_1;
                }
                error = 0;
                // The buffer is already part of this transaction if b_transaction or
                // b_next_transaction points to it
                if (unsafe { (*jh).b_transaction }) == transaction
                    || (unsafe { (*jh).b_next_transaction }) == transaction {
                    unsafe { unlock_buffer(bh) };
                    break '__slate_break_2;
                }
                // this is the first time this transaction is touching this buffer,
                // reset the modified flag
                unsafe {
                    (*jh).b_modified = 0;
                }
                // If the buffer is not journaled right now, we need to make sure it
                // doesn't get written to disk before the caller actually commits the
                // new data
                if ::slate_support::opaque_is_null(unsafe { (*jh).b_transaction }) {
                    JBUFFER_TRACE!();
                    let mut __v3: i64;
                    let __ret_warn_on: i32 = !::slate_support::opaque_is_null(
                        unsafe { (*jh).b_next_transaction },
                    ) as i32;
                    if unlikely__2!(__ret_warn_on) != 0 {
                        let __flags: i32 = 1i32 << 0i32
                            | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                        unsafe {
                            core::arch::asm!(
                                "784: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 784b - ., 3; .popsection\n# {0}",
                                const 784i32,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                sym __slate_asm_string_do_get_write_access_4,
                                sym __slate_asm_string_do_get_write_access_5,
                                const 1040i32,
                                const 2307i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "785: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 785b - ., 4; .popsection\n# {0}",
                                const 785i32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                    __v3 = (__ret_warn_on != 0) as i64;
                    if __v3 != 0 {
                        spin_unlock(
                            unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) },
                        );
                        unsafe { unlock_buffer(bh) };
                        error = EINVAL.wrapping_neg();
                        unsafe { jbd2_journal_abort(journal, error) };
                        break '__slate_break_1;
                    }
                    JBUFFER_TRACE!();
                    // Make sure all stores to jh (b_modified, b_frozen_data) are
                    // visible before attaching it to the running transaction.
                    // Paired with barrier in jbd2_write_access_granted()
                    kcsan_wmb!();
                    unsafe {
                        core::arch::asm!("", options(nostack, att_syntax));
                    }
                    spin_lock(
                        unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                    );
                    if test_clear_buffer_dirty(bh) != 0 {
                        // Execute buffer dirty clearing and jh->b_transaction
                        // assignment under journal->j_list_lock locked to
                        // prevent bh being removed from checkpoint list if
                        // the buffer is in an intermediate state (not dirty
                        // and jh->b_transaction is NULL).
                        JBUFFER_TRACE!();
                        set_buffer_jbddirty(bh);
                    }
                    __jbd2_journal_file_buffer(jh, transaction, BJ_Reserved);
                    spin_unlock(
                        unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                    );
                    unsafe { unlock_buffer(bh) };
                    break '__slate_break_2;
                }
                unsafe { unlock_buffer(bh) };
                // If there is already a copy-out version of this buffer, then we don't
                // need to make another one
                if !::slate_support::opaque_is_null(unsafe { (*jh).b_frozen_data }) {
                    JBUFFER_TRACE!();
                    let mut __v6: i64;
                    let __ret_warn_on: i32 = !::slate_support::opaque_is_null(
                        unsafe { (*jh).b_next_transaction },
                    ) as i32;
                    if unlikely__2!(__ret_warn_on) != 0 {
                        let __flags: i32 = 1i32 << 0i32
                            | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                        unsafe {
                            core::arch::asm!(
                                "786: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 786b - ., 3; .popsection\n# {0}",
                                const 786i32,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                sym __slate_asm_string_do_get_write_access_7,
                                sym __slate_asm_string_do_get_write_access_8,
                                const 1079i32,
                                const 2307i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "787: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 787b - ., 4; .popsection\n# {0}",
                                const 787i32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                    __v6 = (__ret_warn_on != 0) as i64;
                    if __v6 != 0 {
                        spin_unlock(
                            unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) },
                        );
                        error = EINVAL.wrapping_neg();
                        unsafe { jbd2_journal_abort(journal, error) };
                        break '__slate_break_1;
                    }
                } else {
                    JBUFFER_TRACE!();
                    let mut __v9: i64;
                    let __ret_warn_on: i32 = (!::slate_support::opaque_is_null(
                        unsafe { (*jh).b_next_transaction },
                    )
                        || unsafe {
                            (*jh).b_transaction != (*journal).j_committing_transaction
                        }) as i32;
                    if unlikely__2!(__ret_warn_on) != 0 {
                        let __flags: i32 = 1i32 << 0i32
                            | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                        unsafe {
                            core::arch::asm!(
                                "788: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 788b - ., 3; .popsection\n# {0}",
                                const 788i32,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                sym __slate_asm_string_do_get_write_access_10,
                                sym __slate_asm_string_do_get_write_access_11,
                                const 1091i32,
                                const 2307i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "789: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 789b - ., 4; .popsection\n# {0}",
                                const 789i32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                    __v9 = (__ret_warn_on != 0) as i64;
                    if __v9 != 0 {
                        unsafe {
                            printk__5!(
                                c"\x013JBD2: %s: assertion failure: b_next_transaction=%p b_transaction=%p j_committing_transaction=%p\n"
                                    .as_ptr() as *mut u8,
                                (*journal).j_devname.as_mut_ptr(),
                                (*jh).b_next_transaction,
                                (*jh).b_transaction,
                                (*journal).j_committing_transaction
                            );
                        }
                        spin_unlock(
                            unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) },
                        );
                        error = EINVAL.wrapping_neg();
                        unsafe { jbd2_journal_abort(journal, error) };
                        break '__slate_break_1;
                    }
                    // There is one case we have to be very careful about.  If the
                    // committing transaction is currently writing this buffer out to disk
                    // and has NOT made a copy-out, then we cannot modify the buffer
                    // contents at all right now.  The essence of copy-out is that it is
                    // the extra copy, not the primary copy, which gets journaled.  If the
                    // primary copy is already going to disk then we cannot do copy-out
                    // here.
                    if buffer_shadow(bh as *const buffer_head) != 0 {
                        JBUFFER_TRACE!();
                        spin_unlock(
                            unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) },
                        );
                        wait_on_bit_io(
                            unsafe { core::ptr::addr_of_mut!((*bh).b_state) },
                            BH_Shadow as i32,
                            TASK_UNINTERRUPTIBLE as u32,
                        );
                        continue;
                    }
                    // Only do the copy if the currently-owning transaction still needs it.
                    // If buffer isn't on BJ_Metadata list, the committing transaction is
                    // past that stage (here we use the fact that BH_Shadow is set under
                    // bh_state lock together with refiling to BJ_Shadow list and at this
                    // point we know the buffer doesn't have BH_Shadow set).
                    //
                    // Subtle point, though: if this is a get_undo_access, then we will be
                    // relying on the frozen_data to contain the new value of the
                    // committed_data record after the transaction, so we HAVE to force the
                    // frozen_data copy in that case.
                    if (unsafe { (*jh).b_jlist }) == (BJ_Metadata as u32)
                        || force_copy != 0 {
                        JBUFFER_TRACE!();
                        if ::slate_support::opaque_is_null(frozen_buffer) {
                            JBUFFER_TRACE!();
                            spin_unlock(
                                unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) },
                            );
                            let mut __v14: *mut ();
                            let mut __v15: *mut ();
                            let mut _res: *mut () = core::ptr::null_mut();
                            if mem_alloc_profiling_enabled() {
                                let mut _old: *mut alloc_tag = core::ptr::null_mut();
                                _old = core::ptr::null_mut::<alloc_tag>();
                                _res = unsafe {
                                    _kmalloc_noprof(
                                        (*jh2bh(jh)).b_size,
                                        ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                                            | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                                            | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                                            | ((1u64 << (___GFP_NOFAIL_BIT as i32)) as u32),
                                        *{
                                            __slate_compound_16 = __SlateRecord_slab_h_532 {};
                                            core::ptr::addr_of_mut!(__slate_compound_16)
                                        },
                                    )
                                };
                                alloc_tag_restore!();
                            } else {
                                _res = unsafe {
                                    _kmalloc_noprof(
                                        (*jh2bh(jh)).b_size,
                                        ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                                            | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                                            | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                                            | ((1u64 << (___GFP_NOFAIL_BIT as i32)) as u32),
                                        *{
                                            __slate_compound_17 = __SlateRecord_slab_h_532 {};
                                            core::ptr::addr_of_mut!(__slate_compound_17)
                                        },
                                    )
                                };
                            }
                            __v15 = _res;
                            __v14 = __v15;
                            frozen_buffer = __v14 as *mut u8;
                            continue;
                        }
                        unsafe {
                            (*jh).b_frozen_data = frozen_buffer;
                        }
                        frozen_buffer = core::ptr::null_mut::<u8>();
                        jbd2_freeze_jh_data(jh);
                    }
                }
                break;
            }
            kcsan_wmb!();
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            }
            // Make sure all stores to jh (b_modified, b_frozen_data) are visible
            // before attaching it to the running transaction. Paired with barrier
            // in jbd2_write_access_granted()
            unsafe {
                (*jh).b_next_transaction = transaction;
            }
        }
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
        // If we are about to journal a buffer, then any revoke pending on it is
        // no longer valid
        unsafe { jbd2_journal_cancel_revoke(handle, jh) };
    }
    if unlikely__3!(frozen_buffer) != 0 {
        unsafe { kfree(frozen_buffer as *const ()) };
    } // It's usually NULL
    JBUFFER_TRACE!();
    error
}

// Fast check whether buffer is already attached to the required transaction
fn jbd2_write_access_granted(
    handle: *mut jbd2_journal_handle,
    bh: *mut buffer_head,
    undo: bool,
) -> bool {
    let mut jh: *mut journal_head = core::ptr::null_mut();
    let mut ret: bool = false;
    // Dirty buffers require special handling...
    if buffer_dirty(bh as *const buffer_head) != 0 {
        return false;
    }
    // RCU protects us from dereferencing freed pages. So the checks we do
    // are guaranteed not to oops. However the jh slab object can get freed
    // & reallocated while we work with it. So we have to be careful. When
    // we see jh attached to the running transaction, we know it must stay
    // so until the transaction is committed. Thus jh won't be freed and
    // will be attached to the same bh while we run.  However it can
    // happen jh gets freed, reallocated, and attached to the transaction
    // just after we get pointer to it from bh. So we have to be careful
    // and recheck jh still belongs to our bh before we return success.
    rcu_read_lock();
    if buffer_jbd(bh as *const buffer_head) != 0 {
        // This should be bh2jh() but that doesn't work with inline functions
        let mut __v0: *mut ();
        if !(__native_word__6!()
            || ((const { core::mem::size_of::<*mut ()>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_790() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*bh).b_private) as *const *mut (),
            )
        };
        jh = __v0 as *mut journal_head;
        if !::slate_support::opaque_is_null(jh) {
            // For undo access buffer must have data copied
            if !(undo
                && ::slate_support::opaque_is_null(unsafe { (*jh).b_committed_data })) {
                let mut __v1: *mut transaction_s;
                if !(__native_word__21!()
                    || ((const { core::mem::size_of::<*mut transaction_s>() }) as u64)
                        == ((const { core::mem::size_of::<i64>() }) as u64)) {
                    unsafe { __compiletime_assert_791() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v1 = unsafe {
                    core::ptr::read_volatile(
                        core::ptr::addr_of_mut!((*jh).b_transaction)
                            as *const *mut transaction_s,
                    )
                };
                let __v2: bool = if __v1
                    != unsafe { (*handle).__slate_anon_0.h_transaction } {
                    let mut __v3: *mut transaction_s;
                    if !(__native_word__21!()
                        || ((const { core::mem::size_of::<*mut transaction_s>() })
                            as u64)
                            == ((const { core::mem::size_of::<i64>() }) as u64)) {
                        unsafe { __compiletime_assert_792() };
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                    __v3 = unsafe {
                        core::ptr::read_volatile(
                            core::ptr::addr_of_mut!((*jh).b_next_transaction)
                                as *const *mut transaction_s,
                        )
                    };
                    __v3 != unsafe { (*handle).__slate_anon_0.h_transaction }
                } else {
                    false
                };
                if !__v2 {
                    // There are two reasons for the barrier here:
                    // 1) Make sure to fetch b_bh after we did previous checks so that we
                    // detect when jh went through free, realloc, attach to transaction
                    // while we were checking. Paired with implicit barrier in that path.
                    // 2) So that access to bh done after jbd2_write_access_granted()
                    // doesn't get reordered and see inconsistent state of concurrent
                    // do_get_write_access().
                    kcsan_mb!();
                    unsafe {
                        core::arch::asm!(
                            "lock addl $0,-4(%rsp)",
                            options(nostack, att_syntax),
                        );
                    }
                    if unlikely!((unsafe { (*jh).b_bh }) != bh) == 0 {
                        ret = true;
                    }
                }
            }
        }
    }
    rcu_read_unlock();
    ret
}

// jbd2_journal_get_write_access() - notify intent to modify a buffer
// 				     for metadata (not data) update.
// @handle: transaction to add buffer modifications to
// @bh:     bh to be used for metadata writes
//
// Returns: error code or 0 on success.
//
// In full data journalling mode the buffer may be of type BJ_AsyncData,
// because we're ``write()ing`` a buffer which is also part of a shared mapping.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_get_write_access")]
extern "C" fn jbd2_journal_get_write_access(
    handle: *mut jbd2_journal_handle,
    bh: *mut buffer_head,
) -> i32 {
    let mut jh: *mut journal_head = core::ptr::null_mut();
    let mut journal: *mut journal_s = core::ptr::null_mut();
    let mut rc: i32 = 0;
    if is_handle_aborted(handle) != 0 {
        return EROFS.wrapping_neg();
    }
    journal = unsafe { (*(*handle).__slate_anon_0.h_transaction).t_journal };
    rc = jbd2_check_fs_dev_write_error(journal);
    if rc != 0 {
        // If the fs dev has writeback errors, it may have failed
        // to async write out metadata buffers in the background.
        // In this case, we could read old data from disk and write
        // it out again, which may lead to on-disk filesystem
        // inconsistency. Aborting journal can avoid it happen.
        unsafe { jbd2_journal_abort(journal, rc) };
        return EIO.wrapping_neg();
    }
    if jbd2_write_access_granted(handle, bh, false) {
        return 0;
    }
    jh = unsafe { jbd2_journal_add_journal_head(bh) };
    // We do not want to get caught playing with fields which the
    // log thread also manipulates.  Make sure that the buffer
    // completes any outstanding IO before proceeding.
    rc = do_get_write_access(handle, jh, 0i32);
    unsafe { jbd2_journal_put_journal_head(jh) };
    rc
}

// When the user wants to journal a newly created buffer_head
// (ie. getblk() returned a new buffer and we are going to populate it
// manually rather than reading off disk), then we need to keep the
// buffer_head locked until it has been completely filled with new
// data.  In this case, we should be able to make the assertion that
// the bh is not already part of an existing transaction.
//
// The buffer should already be locked by the caller by this point.
// There is no lock ranking violation: it was a newly created,
// unlocked buffer beforehand.
/// jbd2_journal_get_create_access () - notify intent to use newly created bh
/// @handle: transaction to new buffer to
/// @bh: new buffer.
///
/// Call this if you create a new bh.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_get_create_access")]
extern "C" fn jbd2_journal_get_create_access(
    handle: *mut jbd2_journal_handle,
    bh: *mut buffer_head,
) -> i32 {
    let transaction: *mut transaction_s = unsafe {
        (*handle).__slate_anon_0.h_transaction
    };
    let mut journal: *mut journal_s = core::ptr::null_mut();
    let jh: *mut journal_head = unsafe { jbd2_journal_add_journal_head(bh) };
    let mut err: i32 = 0;
    jbd2_debug__2!(c"journal_head %p\n".as_ptr() as *mut u8, jh);
    err = EROFS.wrapping_neg();
    if is_handle_aborted(handle) == 0 {
        journal = unsafe { (*transaction).t_journal };
        err = 0;
        JBUFFER_TRACE!();
        // The buffer may already belong to this transaction due to pre-zeroing
        // in the filesystem's new_block code.  It may also be on the previous,
        // committing transaction's lists, but it HAS to be in Forget state in
        // that case: the transaction must have deleted the buffer for it to be
        // reused here.
        // In the case of file system data inconsistency, for example, if the
        // block bitmap of a referenced block is not set, it can lead to the
        // situation where a block being committed is allocated and used again.
        // As a result, the following condition will not be satisfied, so here
        // we directly trigger a JBD abort instead of immediately invoking
        // bugon.
        spin_lock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
        if !((unsafe { (*jh).b_transaction }) == transaction
            || ::slate_support::opaque_is_null(unsafe { (*jh).b_transaction })
            || (unsafe { (*jh).b_transaction == (*journal).j_committing_transaction })
                && (unsafe { (*jh).b_jlist }) == (BJ_Forget as u32))
            || !::slate_support::opaque_is_null(unsafe { (*jh).b_next_transaction }) {
            err = EROFS.wrapping_neg();
            spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
            unsafe { jbd2_journal_abort(journal, err) };
        } else {
            let mut __v1: i64;
            let __ret_warn_on: i32 = (buffer_locked(jh2bh(jh) as *const buffer_head)
                == 0) as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                unsafe {
                    core::arch::asm!(
                        "793: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 793b - ., 3; .popsection\n# {0}",
                        const 793i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_jbd2_journal_get_create_access_2,
                        sym __slate_asm_string_jbd2_journal_get_create_access_3,
                        const 1326i32,
                        const 2307i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "794: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 794b - ., 4; .popsection\n# {0}",
                        const 794i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            __v1 = (__ret_warn_on != 0) as i64;
            if __v1 != 0 {
                err = EINVAL.wrapping_neg();
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                unsafe { jbd2_journal_abort(journal, err) };
            } else {
                if ::slate_support::opaque_is_null(unsafe { (*jh).b_transaction }) {
                    // Previous jbd2_journal_forget() could have left the buffer
                    // with jbddirty bit set because it was being committed. When
                    // the commit finished, we've filed the buffer for
                    // checkpointing and marked it dirty. Now we are reallocating
                    // the buffer so the transaction freeing it must have
                    // committed and so it's safe to clear the dirty bit.
                    clear_buffer_dirty(jh2bh(jh));
                    // first access by this transaction
                    unsafe {
                        (*jh).b_modified = 0;
                    }
                    JBUFFER_TRACE!();
                    spin_lock(
                        unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                    );
                    __jbd2_journal_file_buffer(jh, transaction, BJ_Reserved);
                    spin_unlock(
                        unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                    );
                } else {
                    if unsafe {
                        (*jh).b_transaction == (*journal).j_committing_transaction
                    } {
                        // first access by this transaction
                        unsafe {
                            (*jh).b_modified = 0;
                        }
                        JBUFFER_TRACE!();
                        spin_lock(
                            unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                        );
                        unsafe {
                            (*jh).b_next_transaction = transaction;
                        }
                        spin_unlock(
                            unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                        );
                    }
                }
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                // akpm: I added this.  ext3_alloc_branch can pick up new indirect
                // blocks which contain freed but then revoked metadata.  We need
                // to cancel the revoke in case we end up freeing it yet again
                // and the reallocating as data - this would cause a second revoke,
                // which hits an assertion error.
                JBUFFER_TRACE!();
                unsafe { jbd2_journal_cancel_revoke(handle, jh) };
            }
        }
    }
    unsafe { jbd2_journal_put_journal_head(jh) };
    err
}

/// jbd2_journal_get_undo_access() -  Notify intent to modify metadata with
///     non-rewindable consequences
/// @handle: transaction
/// @bh: buffer to undo
///
/// Sometimes there is a need to distinguish between metadata which has
/// been committed to disk and that which has not.  The ext3fs code uses
/// this for freeing and allocating space, we have to make sure that we
/// do not reuse freed space until the deallocation has been committed,
/// since if we overwrote that space we would make the delete
/// un-rewindable in case of a crash.
///
/// To deal with that, jbd2_journal_get_undo_access requests write access to a
/// buffer for parts of non-rewindable operations such as delete
/// operations on the bitmaps.  The journaling code must keep a copy of
/// the buffer's contents prior to the undo_access call until such time
/// as we know that the buffer has definitely been committed to disk.
///
/// We never need to know which transaction the committed data is part
/// of, buffers touched here are guaranteed to be dirtied later and so
/// will be committed to a new transaction in due course, at which point
/// we can discard the old committed data pointer.
///
/// Returns error number or 0 on success.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_get_undo_access")]
extern "C" fn jbd2_journal_get_undo_access(
    handle: *mut jbd2_journal_handle,
    bh: *mut buffer_head,
) -> i32 {
    let mut __slate_compound_2: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut err: i32 = 0;
    let mut jh: *mut journal_head = core::ptr::null_mut();
    let mut committed_data: *mut u8 = core::ptr::null_mut::<u8>();
    if is_handle_aborted(handle) != 0 {
        return EROFS.wrapping_neg();
    }
    if jbd2_write_access_granted(handle, bh, true) {
        return 0;
    }
    jh = unsafe { jbd2_journal_add_journal_head(bh) };
    JBUFFER_TRACE!();
    // Do this first --- it can drop the journal lock, so we want to
    // make sure that obtaining the committed_data is done
    // atomically wrt. completion of any outstanding commits.
    err = do_get_write_access(handle, jh, 1i32);
    if err == 0 {
        loop {
            if ::slate_support::opaque_is_null(unsafe { (*jh).b_committed_data }) {
                let mut __v0: *mut ();
                let mut __v1: *mut ();
                let mut _res: *mut () = core::ptr::null_mut();
                if mem_alloc_profiling_enabled() {
                    let mut _old: *mut alloc_tag = core::ptr::null_mut();
                    _old = core::ptr::null_mut::<alloc_tag>();
                    _res = unsafe {
                        _kmalloc_noprof(
                            (*jh2bh(jh)).b_size,
                            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                                | ((1u64 << (___GFP_NOFAIL_BIT as i32)) as u32),
                            *{
                                __slate_compound_2 = __SlateRecord_slab_h_532 {};
                                core::ptr::addr_of_mut!(__slate_compound_2)
                            },
                        )
                    };
                    alloc_tag_restore!();
                } else {
                    _res = unsafe {
                        _kmalloc_noprof(
                            (*jh2bh(jh)).b_size,
                            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                                | ((1u64 << (___GFP_NOFAIL_BIT as i32)) as u32),
                            *{
                                __slate_compound_3 = __SlateRecord_slab_h_532 {};
                                core::ptr::addr_of_mut!(__slate_compound_3)
                            },
                        )
                    };
                }
                __v1 = _res;
                __v0 = __v1;
                committed_data = __v0 as *mut u8;
            }
            spin_lock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
            if ::slate_support::opaque_is_null(unsafe { (*jh).b_committed_data }) {
                // Copy out the current buffer contents into the
                // preserved, committed copy.
                JBUFFER_TRACE!();
                if ::slate_support::opaque_is_null(committed_data) {
                    spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                    continue;
                }
                unsafe {
                    (*jh).b_committed_data = committed_data;
                }
                committed_data = core::ptr::null_mut::<u8>();
                unsafe {
                    memcpy(
                        (*jh).b_committed_data as *mut (),
                        (*bh).b_data as *const (),
                        (*bh).b_size,
                    )
                };
            }
            break;
        }
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
    }
    unsafe { jbd2_journal_put_journal_head(jh) };
    if unlikely__3!(committed_data) != 0 {
        unsafe { kfree(committed_data as *const ()) };
    }
    err
}

/// jbd2_journal_set_triggers() - Add triggers for commit writeout
/// @bh: buffer to trigger on
/// @type: struct jbd2_buffer_trigger_type containing the trigger(s).
///
/// Set any triggers on this journal_head.  This is always safe, because
/// triggers for a committing buffer will be saved off, and triggers for
/// a running transaction will match the buffer in that transaction.
///
/// Call with NULL to clear the triggers.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_set_triggers")]
extern "C" fn jbd2_journal_set_triggers(
    bh: *mut buffer_head,
    r#type: *mut jbd2_buffer_trigger_type,
) {
    let jh: *mut journal_head = unsafe { jbd2_journal_grab_journal_head(bh) };
    let mut __v0: i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(jh) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "795: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 795b - ., 3; .popsection\n# {0}",
                const 795i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_jbd2_journal_set_triggers_1,
                sym __slate_asm_string_jbd2_journal_set_triggers_2,
                const 1468i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "796: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 796b - ., 4; .popsection\n# {0}",
                const 796i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return;
    }
    unsafe {
        (*jh).b_triggers = r#type;
    }
    unsafe { jbd2_journal_put_journal_head(jh) };
}

#[unsafe(no_mangle)]
extern "C" fn jbd2_buffer_frozen_trigger(
    jh: *mut journal_head,
    mapped_data: *mut (),
    triggers: *mut jbd2_buffer_trigger_type,
) {
    let bh: *mut buffer_head = jh2bh(jh);
    if ::slate_support::opaque_is_null(triggers)
        || (unsafe { (*triggers).t_frozen }) == None {
        return;
    }
    unsafe { (*triggers).t_frozen.unwrap()(triggers, bh, mapped_data, (*bh).b_size) };
}

#[unsafe(no_mangle)]
extern "C" fn jbd2_buffer_abort_trigger(
    jh: *mut journal_head,
    triggers: *mut jbd2_buffer_trigger_type,
) {
    if ::slate_support::opaque_is_null(triggers)
        || (unsafe { (*triggers).t_abort }) == None {
        return;
    }
    unsafe { (*triggers).t_abort.unwrap()(triggers, jh2bh(jh)) };
}

/// jbd2_journal_dirty_metadata() -  mark a buffer as containing dirty metadata
/// @handle: transaction to add buffer to.
/// @bh: buffer to mark
///
/// mark dirty metadata which needs to be journaled as part of the current
/// transaction.
///
/// The buffer must have previously had jbd2_journal_get_write_access()
/// called so that it has a valid journal_head attached to the buffer
/// head.
///
/// The buffer is placed on the transaction's metadata list and is marked
/// as belonging to the transaction.
///
/// Returns error number or 0 on success.
///
/// Special care needs to be taken if the buffer already belongs to the
/// current committing transaction (in which case we should have frozen
/// data present for that commit).  In that case, we don't relink the
/// buffer: that only gets done when the old transaction finally
/// completes its commit.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_dirty_metadata")]
extern "C" fn jbd2_journal_dirty_metadata(
    handle: *mut jbd2_journal_handle,
    bh: *mut buffer_head,
) -> i32 {
    let mut transaction: *mut transaction_s = core::ptr::null_mut();
    let mut journal: *mut journal_s = core::ptr::null_mut();
    let mut jh: *mut journal_head = core::ptr::null_mut();
    let mut ret: i32 = 0;
    if is_handle_aborted(handle) != 0 {
        return EROFS.wrapping_neg();
    }
    if buffer_jbd(bh as *const buffer_head) == 0 {
        return EUCLEAN.wrapping_neg();
    }
    transaction = unsafe { (*handle).__slate_anon_0.h_transaction };
    journal = unsafe { (*transaction).t_journal };
    // We don't grab jh reference here since the buffer must be part
    // of the running transaction.
    jh = bh2jh(bh);
    jbd2_debug__2!(c"journal_head %p\n".as_ptr() as *mut u8, jh);
    JBUFFER_TRACE!();
    // This and the following assertions are unreliable since we may see jh
    // in inconsistent state unless we grab bh_state lock. But this is
    // crucial to catch bugs so let's do a reliable check until the
    // lockless handling is fully proven.
    '__slate_break_1: {
        '__slate_break_2: {
            if data_race!(
                (unsafe { (*jh).b_transaction }) != transaction
                    && (unsafe { (*jh).b_next_transaction }) != transaction
            ) != 0 {
                spin_lock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                let mut __v4: i64;
                let __ret_warn_on: i32 = ((unsafe { (*jh).b_transaction }) != transaction
                    && (unsafe { (*jh).b_next_transaction }) != transaction) as i32;
                if unlikely__2!(__ret_warn_on) != 0 {
                    let __flags: i32 = 1i32 << 0i32
                        | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                    unsafe {
                        core::arch::asm!(
                            "797: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 797b - ., 3; .popsection\n# {0}",
                            const 797i32,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                            sym __slate_asm_string_jbd2_journal_dirty_metadata_5,
                            sym __slate_asm_string_jbd2_journal_dirty_metadata_6,
                            const 1550i32,
                            const 2307i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "798: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 798b - ., 4; .popsection\n# {0}",
                            const 798i32,
                            options(nostack, att_syntax),
                        );
                    }
                }
                __v4 = (__ret_warn_on != 0) as i64;
                if __v4 != 0 {
                    unsafe {
                        printk__5!(
                            c"\x013JBD2: %s: assertion failure: b_transaction=%p transaction=%p b_next_transaction=%p\n"
                                .as_ptr() as *mut u8,
                            (*journal).j_devname.as_mut_ptr(),
                            (*jh).b_transaction,
                            transaction,
                            (*jh).b_next_transaction
                        );
                    }
                    ret = EINVAL.wrapping_neg();
                    break '__slate_break_2;
                }
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
            }
            if data_race!((unsafe { (*jh).b_modified }) == 1) != 0 {
                // If it's in our transaction it must be in BJ_Metadata list.
                if data_race!(
                    (unsafe { (*jh).b_transaction }) == transaction
                        && (unsafe { (*jh).b_jlist }) != (BJ_Metadata as u32)
                ) != 0 {
                    spin_lock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                    let mut __v10: i64;
                    let __ret_warn_on: i32 = ((unsafe { (*jh).b_transaction })
                        == transaction
                        && (unsafe { (*jh).b_jlist }) != (BJ_Metadata as u32)) as i32;
                    if unlikely__2!(__ret_warn_on) != 0 {
                        let __flags: i32 = 1i32 << 0i32
                            | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                        unsafe {
                            core::arch::asm!(
                                "799: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 799b - ., 3; .popsection\n# {0}",
                                const 799i32,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                sym __slate_asm_string_jbd2_journal_dirty_metadata_11,
                                sym __slate_asm_string_jbd2_journal_dirty_metadata_12,
                                const 1565i32,
                                const 2307i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "800: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 800b - ., 4; .popsection\n# {0}",
                                const 800i32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                    __v10 = (__ret_warn_on != 0) as i64;
                    if __v10 != 0 {
                        unsafe {
                            printk__5!(
                                c"\x013JBD2: assertion failure: h_type=%u h_line_no=%u block_no=%llu jlist=%u\n"
                                    .as_ptr() as *mut u8,
                                (*handle).h_type as i32,
                                (*handle).h_line_no as i32,
                                (*bh).b_blocknr as u64,
                                (*jh).b_jlist
                            );
                        }
                        ret = EINVAL.wrapping_neg();
                        break '__slate_break_2;
                    }
                    spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                }
                break '__slate_break_1;
            }
            spin_lock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
            if is_handle_aborted(handle) != 0 {
                // Check journal aborting with @jh->b_state_lock locked,
                // since 'jh->b_transaction' could be replaced with
                // 'jh->b_next_transaction' during old transaction
                // committing if journal aborted, which may fail
                // assertion on 'jh->b_frozen_data == NULL'.
                ret = EROFS.wrapping_neg();
            } else {
                if (unsafe { (*jh).b_modified }) == 0 {
                    // This buffer's got modified and becoming part
                    // of the transaction. This needs to be done
                    // once a transaction -bzzz
                    let mut __v14: i64;
                    let __ret_warn_on: i32 = (jbd2_handle_buffer_credits(handle) <= 0)
                        as i32;
                    if unlikely__2!(__ret_warn_on) != 0 {
                        let __flags: i32 = 1i32 << 0i32
                            | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                        unsafe {
                            core::arch::asm!(
                                "801: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 801b - ., 3; .popsection\n# {0}",
                                const 801i32,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                sym __slate_asm_string_jbd2_journal_dirty_metadata_15,
                                sym __slate_asm_string_jbd2_journal_dirty_metadata_16,
                                const 1598i32,
                                const 2307i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "802: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 802b - ., 4; .popsection\n# {0}",
                                const 802i32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                    __v14 = (__ret_warn_on != 0) as i64;
                    if __v14 != 0 {
                        ret = ENOSPC.wrapping_neg();
                        break '__slate_break_2;
                    }
                    unsafe {
                        (*jh).b_modified = 1;
                        (*handle).h_total_credits = (*handle).h_total_credits
                            .wrapping_sub(1);
                    }
                }
                // fastpath, to avoid expensive locking.  If this buffer is already
                // on the running transaction's metadata list there is nothing to do.
                // Nobody can take it off again because there is a handle open.
                // I _think_ we're OK here with SMP barriers - a mistaken decision will
                // result in this test being false, so we go in and take the locks.
                if (unsafe { (*jh).b_transaction }) == transaction
                    && (unsafe { (*jh).b_jlist }) == (BJ_Metadata as u32) {
                    JBUFFER_TRACE!();
                    if (unsafe {
                        unlikely!(
                            (*jh).b_transaction != (*journal).j_running_transaction
                        )
                    }) != 0 {
                        unsafe {
                            printk__8!(
                                c"\x013JBD2: %s: jh->b_transaction (%llu, %p, %u) != journal->j_running_transaction (%p, %u)\n"
                                    .as_ptr() as *mut u8,
                                (*journal).j_devname.as_mut_ptr(),
                                (*bh).b_blocknr as u64,
                                (*jh).b_transaction,
                                if !::slate_support::opaque_is_null((*jh).b_transaction) {
                                    (*(*jh).b_transaction).t_tid
                                } else {
                                    0u32
                                },
                                (*journal).j_running_transaction,
                                if !::slate_support::opaque_is_null(
                                    (*journal).j_running_transaction,
                                ) {
                                    (*(*journal).j_running_transaction).t_tid
                                } else {
                                    0u32
                                }
                            );
                        }
                        ret = EINVAL.wrapping_neg();
                    }
                } else {
                    set_buffer_jbddirty(bh);
                    // Metadata already on the current transaction list doesn't
                    // need to be filed.  Metadata on another transaction's list must
                    // be committing, and will be refiled once the commit completes:
                    // leave it alone for now.
                    if (unsafe { (*jh).b_transaction }) != transaction {
                        JBUFFER_TRACE!();
                        if unlikely!(
                            (unsafe {
                                (*jh).b_transaction != (*journal).j_committing_transaction
                            }) || (unsafe { (*jh).b_next_transaction }) != transaction
                        ) != 0 {
                            unsafe {
                                printk__10!(
                                    c"\x013jbd2_journal_dirty_metadata: %s: bad jh for block %llu: transaction (%p, %u), jh->b_transaction (%p, %u), jh->b_next_transaction (%p, %u), jlist %u\n"
                                        .as_ptr() as *mut u8,
                                    (*journal).j_devname.as_mut_ptr(),
                                    (*bh).b_blocknr as u64,
                                    transaction,
                                    (*transaction).t_tid,
                                    (*jh).b_transaction,
                                    if !::slate_support::opaque_is_null((*jh).b_transaction) {
                                        (*(*jh).b_transaction).t_tid
                                    } else {
                                        0u32
                                    },
                                    (*jh).b_next_transaction,
                                    if !::slate_support::opaque_is_null(
                                        (*jh).b_next_transaction,
                                    ) {
                                        (*(*jh).b_next_transaction).t_tid
                                    } else {
                                        0u32
                                    },
                                    (*jh).b_jlist
                                );
                            }
                            let __ret_warn_on: i32 = true as i32;
                            if unlikely__2!(__ret_warn_on) != 0 {
                                let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                                unsafe {
                                    core::arch::asm!(
                                        "803: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 803b - ., 3; .popsection\n# {0}",
                                        const 803i32,
                                        options(nostack, att_syntax),
                                    );
                                    core::arch::asm!(
                                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                        sym __slate_asm_string_jbd2_journal_dirty_metadata_19,
                                        sym __slate_asm_string_jbd2_journal_dirty_metadata_20,
                                        const 1660i32,
                                        const 2305i32,
                                        const 16u64,
                                        options(nostack, att_syntax),
                                    );
                                    core::arch::asm!(
                                        "804: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 804b - ., 4; .popsection\n# {0}",
                                        const 804i32,
                                        options(nostack, att_syntax),
                                    );
                                }
                            }
                            (__ret_warn_on != 0) as i64;
                            ret = EINVAL.wrapping_neg();
                        }
                        // And this case is illegal: we can't reuse another
                        // transaction's data buffer, ever.
                    } else {
                        // That test should have eliminated the following case:
                        let mut __v21: i64;
                        let __ret_warn_on: i32 = !::slate_support::opaque_is_null(
                            unsafe { (*jh).b_frozen_data },
                        ) as i32;
                        if unlikely__2!(__ret_warn_on) != 0 {
                            let __flags: i32 = 1i32 << 0i32
                                | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                            unsafe {
                                core::arch::asm!(
                                    "805: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 805b - ., 3; .popsection\n# {0}",
                                    const 805i32,
                                    options(nostack, att_syntax),
                                );
                                core::arch::asm!(
                                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                    sym __slate_asm_string_jbd2_journal_dirty_metadata_22,
                                    sym __slate_asm_string_jbd2_journal_dirty_metadata_23,
                                    const 1669i32,
                                    const 2307i32,
                                    const 16u64,
                                    options(nostack, att_syntax),
                                );
                                core::arch::asm!(
                                    "806: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 806b - ., 4; .popsection\n# {0}",
                                    const 806i32,
                                    options(nostack, att_syntax),
                                );
                            }
                        }
                        __v21 = (__ret_warn_on != 0) as i64;
                        if __v21 != 0 {
                            ret = EINVAL.wrapping_neg();
                        } else {
                            JBUFFER_TRACE!();
                            spin_lock(
                                unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                            );
                            __jbd2_journal_file_buffer(jh, transaction, BJ_Metadata);
                            spin_unlock(
                                unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                            );
                        }
                    }
                }
            }
        }
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
    }
    JBUFFER_TRACE!();
    ret
}

/// jbd2_journal_forget() - bforget() for potentially-journaled buffers.
/// @handle: transaction handle
/// @bh:     bh to 'forget'
///
/// We can only do the bforget if there are no commits pending against the
/// buffer.  If the buffer is dirty in the current running transaction we
/// can safely unlink it.
///
/// bh may not be a journalled buffer at all - it may be a non-JBD
/// buffer which came off the hashtable.  Check for this.
///
/// Decrements bh->b_count by one.
///
/// Allow this call even if the handle has aborted --- it may be part of
/// the caller's cleanup after an abort.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_forget")]
extern "C" fn jbd2_journal_forget(
    handle: *mut jbd2_journal_handle,
    bh: *mut buffer_head,
) -> i32 {
    let transaction: *mut transaction_s = unsafe {
        (*handle).__slate_anon_0.h_transaction
    };
    let mut journal: *mut journal_s = core::ptr::null_mut();
    let mut jh: *mut journal_head = core::ptr::null_mut();
    let mut drop_reserve: bool = false;
    let mut err: i32 = 0;
    let mut was_modified: i32 = 0;
    let mut wait_for_writeback: bool = false;
    let mut abort_journal: bool = false;
    if is_handle_aborted(handle) != 0 {
        return EROFS.wrapping_neg();
    }
    journal = unsafe { (*transaction).t_journal };
    BUFFER_TRACE!();
    jh = unsafe { jbd2_journal_grab_journal_head(bh) };
    if ::slate_support::opaque_is_null(jh) {
        unsafe { __bforget(bh) };
        return 0;
    }
    spin_lock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
    // Critical error: attempting to delete a bitmap buffer, maybe?
    // Don't do any jbd operations, and return an error.
    let mut __v0: i32;
    let val: i32 = ::slate_support::opaque_is_null(unsafe { (*jh).b_committed_data })
        as i32;
    if val == 0 {
        printk__3!(
            c"\x013JBD2 unexpected failure: %s: %s;\n".as_ptr() as *mut u8,
            c"jbd2_journal_forget".as_ptr() as *mut u8,
            c"!jh->b_committed_data".as_ptr() as *mut u8
        );
        printk!(c"\x013inconsistent data on disk\n".as_ptr() as *mut u8);
    }
    __v0 = val;
    if __v0 == 0 {
        err = EIO.wrapping_neg();
    } else {
        // keep track of whether or not this transaction modified us
        was_modified = unsafe { (*jh).b_modified as i32 };
        // The buffer's going from the transaction, we must drop
        // all references -bzzz
        unsafe {
            (*jh).b_modified = 0;
        }
        if (unsafe { (*jh).b_transaction }) == transaction {
            let mut __v3: i64;
            let __ret_warn_on: i32 = !::slate_support::opaque_is_null(
                unsafe { (*jh).b_frozen_data },
            ) as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                unsafe {
                    core::arch::asm!(
                        "807: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 807b - ., 3; .popsection\n# {0}",
                        const 807i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_jbd2_journal_forget_4,
                        sym __slate_asm_string_jbd2_journal_forget_5,
                        const 1745i32,
                        const 2307i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "808: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 808b - ., 4; .popsection\n# {0}",
                        const 808i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            __v3 = (__ret_warn_on != 0) as i64;
            if __v3 != 0 {
                err = EINVAL.wrapping_neg();
                abort_journal = true;
            } else {
                // If we are forgetting a buffer which is already part
                // of this transaction, then we can just drop it from
                // the transaction immediately.
                clear_buffer_dirty(bh);
                clear_buffer_jbddirty(bh);
                JBUFFER_TRACE!();
                // we only want to drop a reference if this transaction
                // modified the buffer
                if was_modified != 0 {
                    drop_reserve = true;
                }
                // We are no longer going to journal this buffer.
                // However, the commit of this transaction is still
                // important to the buffer: the delete that we are now
                // processing might obsolete an old log entry, so by
                // committing, we can satisfy the buffer's checkpoint.
                //
                // So, if we have a checkpoint on the buffer, we should
                // now refile the buffer on our BJ_Forget list so that
                // we know to remove the checkpoint after we commit.
                spin_lock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
                if !::slate_support::opaque_is_null(unsafe { (*jh).b_cp_transaction }) {
                    __jbd2_journal_temp_unlink_buffer(jh);
                    __jbd2_journal_file_buffer(jh, transaction, BJ_Forget);
                } else {
                    __jbd2_journal_unfile_buffer(jh);
                    unsafe { jbd2_journal_put_journal_head(jh) };
                }
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
            }
        } else {
            if !::slate_support::opaque_is_null(unsafe { (*jh).b_transaction }) {
                let mut __v6: i64;
                let __ret_warn_on: i32 = unsafe {
                    ((*jh).b_transaction != (*journal).j_committing_transaction) as i32
                };
                if unlikely__2!(__ret_warn_on) != 0 {
                    let __flags: i32 = 1i32 << 0i32
                        | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                    unsafe {
                        core::arch::asm!(
                            "809: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 809b - ., 3; .popsection\n# {0}",
                            const 809i32,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                            sym __slate_asm_string_jbd2_journal_forget_7,
                            sym __slate_asm_string_jbd2_journal_forget_8,
                            const 1788i32,
                            const 2307i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "810: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 810b - ., 4; .popsection\n# {0}",
                            const 810i32,
                            options(nostack, att_syntax),
                        );
                    }
                }
                __v6 = (__ret_warn_on != 0) as i64;
                if __v6 != 0 {
                    err = EINVAL.wrapping_neg();
                    abort_journal = true;
                } else {
                    // However, if the buffer is still owned by a prior
                    // (committing) transaction, we can't drop it yet...
                    JBUFFER_TRACE!();
                    // ... but we CAN drop it from the new transaction through
                    // marking the buffer as freed and set j_next_transaction to
                    // the new transaction, so that not only the commit code
                    // knows it should clear dirty bits when it is done with the
                    // buffer, but also the buffer can be checkpointed only
                    // after the new transaction commits.
                    set_buffer_freed(bh);
                    if ::slate_support::opaque_is_null(
                        unsafe { (*jh).b_next_transaction },
                    ) {
                        spin_lock(
                            unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                        );
                        unsafe {
                            (*jh).b_next_transaction = transaction;
                        }
                        spin_unlock(
                            unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                        );
                    } else {
                        let mut __v9: i64;
                        let __ret_warn_on: i32 = ((unsafe { (*jh).b_next_transaction })
                            != transaction) as i32;
                        if unlikely__2!(__ret_warn_on) != 0 {
                            let __flags: i32 = 1i32 << 0i32
                                | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                            unsafe {
                                core::arch::asm!(
                                    "811: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 811b - ., 3; .popsection\n# {0}",
                                    const 811i32,
                                    options(nostack, att_syntax),
                                );
                                core::arch::asm!(
                                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                    sym __slate_asm_string_jbd2_journal_forget_10,
                                    sym __slate_asm_string_jbd2_journal_forget_11,
                                    const 1810i32,
                                    const 2307i32,
                                    const 16u64,
                                    options(nostack, att_syntax),
                                );
                                core::arch::asm!(
                                    "812: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 812b - ., 4; .popsection\n# {0}",
                                    const 812i32,
                                    options(nostack, att_syntax),
                                );
                            }
                        }
                        __v9 = (__ret_warn_on != 0) as i64;
                        if __v9 != 0 {
                            err = EINVAL.wrapping_neg();
                            abort_journal = true;
                        } else {
                            // only drop a reference if this transaction modified
                            // the buffer
                            if was_modified != 0 {
                                drop_reserve = true;
                            }
                        }
                    }
                }
            } else {
                // Finally, if the buffer is not belongs to any
                // transaction, we can just drop it now if it has no
                // checkpoint.
                spin_lock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
                if ::slate_support::opaque_is_null(unsafe { (*jh).b_cp_transaction }) {
                    JBUFFER_TRACE!();
                    spin_unlock(
                        unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                    );
                } else {
                    // Otherwise, if the buffer has been written to disk,
                    // it is safe to remove the checkpoint and drop it.
                    if (unsafe { jbd2_journal_try_remove_checkpoint(jh) }) >= 0 {
                        spin_unlock(
                            unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                        );
                    } else {
                        // The buffer has not yet been written to disk. We should
                        // either clear the buffer or ensure that the ongoing I/O
                        // is completed, and attach this buffer to current
                        // transaction so that the buffer can be checkpointed only
                        // after the current transaction commits.
                        clear_buffer_dirty(bh);
                        wait_for_writeback = true;
                        __jbd2_journal_file_buffer(jh, transaction, BJ_Forget);
                        spin_unlock(
                            unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                        );
                    }
                }
            }
        }
    }
    unsafe { __brelse(bh) };
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
    if abort_journal {
        unsafe { jbd2_journal_abort(journal, err) };
    }
    if wait_for_writeback {
        wait_on_buffer(bh);
    }
    unsafe { jbd2_journal_put_journal_head(jh) };
    if drop_reserve {
        // no need to reserve log space for this block -bzzz
        unsafe {
            (*handle).h_total_credits = (*handle).h_total_credits.wrapping_add(1);
        }
    }
    err
}

/// jbd2_journal_stop() - complete a transaction
/// @handle: transaction to complete.
///
/// All done for a particular handle.
///
/// There is not much action needed here.  We just return any remaining
/// buffer credits to the transaction and remove the handle.  The only
/// complication is that we need to start a commit operation if the
/// filesystem is marked for synchronous update.
///
/// jbd2_journal_stop itself will not usually return an error, but it may
/// do so in unusual circumstances.  In particular, expect it to
/// return -EIO if a jbd2_journal_abort has been executed since the
/// transaction began.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_stop")]
extern "C" fn jbd2_journal_stop(handle: *mut jbd2_journal_handle) -> i32 {
    let transaction: *mut transaction_s = unsafe {
        (*handle).__slate_anon_0.h_transaction
    };
    let mut journal: *mut journal_s = core::ptr::null_mut();
    let mut err: i32 = 0;
    let mut wait_for_commit: bool = false;
    let mut tid: u32 = 0;
    let mut pid: i32 = 0;
    let __v0: i32 = unsafe { (*handle).h_ref.wrapping_sub(1) };
    unsafe {
        (*handle).h_ref = __v0;
    }
    if __v0 > 0 {
        jbd2_debug!();
        if is_handle_aborted(handle) != 0 {
            return EIO.wrapping_neg();
        }
        return 0;
    }
    if ::slate_support::opaque_is_null(transaction) {
        // Handle is already detached from the transaction so there is
        // nothing to do other than free the handle.
        memalloc_nofs_restore(unsafe { (*handle).saved_alloc_context });
    } else {
        journal = unsafe { (*transaction).t_journal };
        tid = unsafe { (*transaction).t_tid };
        if is_handle_aborted(handle) != 0 {
            err = EIO.wrapping_neg();
        }
        jbd2_debug!();
        unsafe {
            trace_jbd2_handle_stats(
                (*(*journal).j_fs_dev).bd_dev,
                tid,
                (*handle).h_type as u32,
                (*handle).h_line_no as u32,
                core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                    .wrapping_sub((*handle).h_start_jiffies) as i32,
                (*handle).__slate_bits_0.__get_h_sync() as i32,
                (*handle).h_requested_credits as i32,
                (*handle).h_requested_credits
                    .wrapping_sub((*handle).h_total_credits as u32) as i32,
            )
        };
        // Implement synchronous transaction batching.  If the handle
        // was synchronous, don't force a commit immediately.  Let's
        // yield and let another thread piggyback onto this
        // transaction.  Keep doing that while new threads continue to
        // arrive.  It doesn't cost much - we're about to run a commit
        // and sleep on IO anyway.  Speeds up many-threaded, many-dir
        // operations by 30x or more...
        //
        // We try and optimize the sleep time against what the
        // underlying disk can do, instead of having a static sleep
        // time.  This is useful for the case where our storage is so
        // fast that it is more optimal to go ahead and force a flush
        // and wait for the transaction to be committed than it is to
        // wait for an arbitrary amount of time for new writers to
        // join the transaction.  We achieve this by measuring how
        // long it takes to commit a transaction, and compare it with
        // how long this transaction has been running, and if run time
        // < commit time then we sleep for the delta and commit.  This
        // greatly helps super fast disks that would see slowdowns as
        // more threads started doing fsyncs.
        //
        // But don't do this if this process was the most recent one
        // to perform a synchronous write.  We do this to detect the
        // case where a single process is doing a stream of sync
        // writes.  No point in waiting for joiners in that case.
        //
        // Setting max_batch_time to 0 disables this completely.
        pid = unsafe { (*get_current()).pid };
        if (unsafe { (*handle).__slate_bits_0.__get_h_sync() as i32 }) != 0
            && (unsafe { (*journal).j_last_sync_writer }) != pid
            && (unsafe { (*journal).j_max_batch_time }) != 0 {
            let mut commit_time: u64 = 0;
            let mut trans_time: u64 = 0;
            unsafe {
                (*journal).j_last_sync_writer = pid;
                read_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
            }
            commit_time = unsafe { (*journal).j_average_commit_time };
            unsafe {
                read_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
            }
            trans_time = ktime_to_ns(
                unsafe { ktime_sub!(ktime_get(), (*transaction).t_start_time) },
            ) as u64;
            commit_time = max_t!(
                u64,
                commit_time,
                1000u32.wrapping_mul(unsafe { (*journal).j_min_batch_time })
            );
            commit_time = min_t__3!(
                u64,
                commit_time,
                1000u32.wrapping_mul(unsafe { (*journal).j_max_batch_time })
            );
            if trans_time < commit_time {
                let mut expires: i64 = unsafe {
                    ktime_add_ns!(ktime_get(), commit_time) as i64
                };
                debug_normal_state_change!();
                trace_set_current_state!(0x00000002i32);
                kcsan_mb!();
                let __ai_ptr: *mut u32 = unsafe {
                    core::ptr::addr_of_mut!((*get_current()).__state)
                };
                kcsan_mb!();
                instrument_atomic_read_write(
                    __ai_ptr as *const (),
                    core::mem::size_of::<u32>() as u64,
                );
                let mut __v7: u32;
                let mut __ret: u32 = 0x00000002;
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
                __v7 = __ret;
                unsafe {
                    schedule_hrtimeout(
                        core::ptr::addr_of_mut!(expires),
                        HRTIMER_MODE_ABS,
                    )
                };
            }
        }
        if (unsafe { (*handle).__slate_bits_0.__get_h_sync() as i32 }) != 0 {
            unsafe { (*transaction).__slate_bits_0.__set_t_synchronous_commit(1u32) };
        }
        // If the handle is marked SYNC, we need to set another commit
        // going!  We also want to force a commit if the transaction is too
        // old now.
        let __v9: bool = if (unsafe { (*handle).__slate_bits_0.__get_h_sync() as i32 })
            != 0 {
            true
        } else {
            unsafe {
                time_after_eq!(
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies)),
                    (*transaction).t_expires
                )
            }
        };
        if __v9 {
            // Do this even for aborted journals: an abort still
            // completes the commit thread, it just doesn't write
            // anything to disk.
            jbd2_debug!();
            // This is non-blocking
            unsafe { jbd2_log_start_commit(journal, tid) };
            // Special case: JBD2_SYNC synchronous updates require us
            // to wait for the commit to complete.
            if (unsafe { (*handle).__slate_bits_0.__get_h_sync() as i32 }) != 0
                && (unsafe { (*get_current()).flags }) & (PF_MEMALLOC as u32) == 0 {
                wait_for_commit = true;
            }
        }
        // Once stop_this_handle() drops t_updates, the transaction could start
        // committing on us and eventually disappear.  So we must not
        // dereference transaction pointer again after calling
        // stop_this_handle().
        stop_this_handle(handle);
        if wait_for_commit {
            err = unsafe { jbd2_log_wait_commit(journal, tid) };
        }
    }
    if !::slate_support::opaque_is_null(unsafe { (*handle).h_rsv_handle }) {
        jbd2_free_handle(unsafe { (*handle).h_rsv_handle });
    }
    jbd2_free_handle(handle);
    err
}

// List management code snippets: various functions for manipulating the
// transaction buffer lists.
// Append a buffer to a transaction list, given the transaction's list head
// pointer.
//
// j_list_lock is held.
//
// jh->b_state_lock is held.
fn __blist_add_buffer(list: *mut *mut journal_head, jh: *mut journal_head) {
    if ::slate_support::opaque_is_null(unsafe { *list }) {
        unsafe {
            (*jh).b_tprev = jh;
            (*jh).b_tnext = jh;
            *list = jh;
        }
    } else {
        // Insert at the tail of the list to preserve order
        let first: *mut journal_head = unsafe { *list };
        let last: *mut journal_head = unsafe { (*first).b_tprev };
        unsafe {
            (*jh).b_tprev = last;
            (*jh).b_tnext = first;
            (*first).b_tprev = jh;
            (*last).b_tnext = jh;
        }
    }
}

// Remove a buffer from a transaction list, given the transaction's list
// head pointer.
//
// Called with j_list_lock held, and the journal may not be locked.
//
// jh->b_state_lock is held.
fn __blist_del_buffer(list: *mut *mut journal_head, jh: *mut journal_head) {
    if (unsafe { *list }) == jh {
        unsafe {
            *list = (*jh).b_tnext;
        }
        if (unsafe { *list }) == jh {
            unsafe {
                *list = core::ptr::null_mut::<journal_head>();
            }
        }
    }
    unsafe {
        (*(*jh).b_tprev).b_tnext = (*jh).b_tnext;
        (*(*jh).b_tnext).b_tprev = (*jh).b_tprev;
    }
}

/// Remove a buffer from the appropriate transaction list.
///
/// Note that this function can *change* the value of
/// bh->b_transaction->t_buffers, t_forget, t_shadow_list, t_log_list or
/// t_reserved_list.  If the caller is holding onto a copy of one of these
/// pointers, it could go bad.  Generally the caller needs to re-read the
/// pointer from the transaction_t.
///
/// Called under j_list_lock.
fn __jbd2_journal_temp_unlink_buffer(jh: *mut journal_head) {
    let mut list: *mut *mut journal_head = core::ptr::null_mut::<*mut journal_head>();
    let mut transaction: *mut transaction_s = core::ptr::null_mut();
    let bh: *mut buffer_head = jh2bh(jh);
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*jh).b_state_lock));
    }
    transaction = unsafe { (*jh).b_transaction };
    if !::slate_support::opaque_is_null(transaction) {
        if unlikely!(
            !((unsafe {
                raw_spin_is_locked!(
                    core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*(*transaction).t_journal).j_list_lock)).__slate_anon_0.rlock)
                )
            }) != 0)
        ) != 0 {
            unsafe {
                core::arch::asm!(
                    "817: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 817b - ., 3; .popsection\n# {0}",
                    const 817i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                    sym __slate_asm_string___jbd2_journal_temp_unlink_buffer_0,
                    sym __slate_asm_string___jbd2_journal_temp_unlink_buffer_1,
                    const 2098i32,
                    const 0i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            unsafe { core::hint::unreachable_unchecked() };
        }
    }
    if unlikely!(!((unsafe { (*jh).b_jlist }) < (BJ_Types as u32))) != 0 {
        unsafe {
            core::arch::asm!(
                "818: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 818b - ., 3; .popsection\n# {0}",
                const 818i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string___jbd2_journal_temp_unlink_buffer_2,
                sym __slate_asm_string___jbd2_journal_temp_unlink_buffer_3,
                const 2100i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    if (unsafe { (*jh).b_jlist }) != (BJ_None as u32) {
        if unlikely!(transaction.is_null()) != 0 {
            unsafe {
                core::arch::asm!(
                    "819: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 819b - ., 3; .popsection\n# {0}",
                    const 819i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                    sym __slate_asm_string___jbd2_journal_temp_unlink_buffer_4,
                    sym __slate_asm_string___jbd2_journal_temp_unlink_buffer_5,
                    const 2102i32,
                    const 0i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            unsafe { core::hint::unreachable_unchecked() };
        }
    }
    match unsafe { (*jh).b_jlist } {
        0 => {
            return;
        }
        1 => {
            unsafe {
                (*transaction).t_nr_buffers = (*transaction).t_nr_buffers
                    .wrapping_sub(1);
            }
            if unlikely!(!((unsafe { (*transaction).t_nr_buffers }) >= 0)) != 0 {
                unsafe {
                    core::arch::asm!(
                        "820: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 820b - ., 3; .popsection\n# {0}",
                        const 820i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                        sym __slate_asm_string___jbd2_journal_temp_unlink_buffer_6,
                        sym __slate_asm_string___jbd2_journal_temp_unlink_buffer_7,
                        const 2109i32,
                        const 0i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                unsafe { core::hint::unreachable_unchecked() };
            }
            list = unsafe { core::ptr::addr_of_mut!((*transaction).t_buffers) };
        }
        2 => {
            list = unsafe { core::ptr::addr_of_mut!((*transaction).t_forget) };
        }
        3 => {
            list = unsafe { core::ptr::addr_of_mut!((*transaction).t_shadow_list) };
        }
        4 => {
            list = unsafe { core::ptr::addr_of_mut!((*transaction).t_reserved_list) };
        }
        _ => {}
    }
    __blist_del_buffer(list, jh);
    unsafe {
        (*jh).b_jlist = BJ_None as u32;
    }
    if !::slate_support::opaque_is_null(transaction)
        && is_journal_aborted(unsafe { (*transaction).t_journal }) != 0 {
        clear_buffer_jbddirty(bh);
    } else {
        if test_clear_buffer_jbddirty(bh) != 0 {
            unsafe { mark_buffer_dirty(bh) };
        }
    } // Expose it to the VM
}

/// Remove buffer from all transactions. The caller is responsible for dropping
/// the jh reference that belonged to the transaction.
///
/// Called with bh_state lock and j_list_lock
fn __jbd2_journal_unfile_buffer(jh: *mut journal_head) {
    if (unsafe { unlikely!((*jh).b_transaction.is_null()) }) != 0 {
        unsafe {
            core::arch::asm!(
                "821: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 821b - ., 3; .popsection\n# {0}",
                const 821i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string___jbd2_journal_unfile_buffer_0,
                sym __slate_asm_string___jbd2_journal_unfile_buffer_1,
                const 2139i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    if unlikely!(!unsafe { (*jh).b_next_transaction.is_null() }) != 0 {
        unsafe {
            core::arch::asm!(
                "822: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 822b - ., 3; .popsection\n# {0}",
                const 822i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string___jbd2_journal_unfile_buffer_2,
                sym __slate_asm_string___jbd2_journal_unfile_buffer_3,
                const 2140i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    __jbd2_journal_temp_unlink_buffer(jh);
    unsafe {
        (*jh).b_transaction = core::ptr::null_mut::<transaction_s>();
    }
}

/// jbd2_journal_try_to_free_buffers() - try to free page buffers.
/// @journal: journal for operation
/// @folio: Folio to detach data from.
///
/// For all the buffers on this page,
/// if they are fully written out ordered data, move them onto BUF_CLEAN
/// so try_to_free_buffers() can reap them.
///
/// This function returns non-zero if we wish try_to_free_buffers()
/// to be called. We do this if the page is releasable by try_to_free_buffers().
/// We also do it if the page has locked or dirty buffers and the caller wants
/// us to perform sync or async writeout.
///
/// This complicates JBD locking somewhat.  We aren't protected by the
/// BKL here.  We wish to remove the buffer from its committing or
/// running transaction's ->t_datalist via __jbd2_journal_unfile_buffer.
///
/// This may *change* the value of transaction_t->t_datalist, so anyone
/// who looks at t_datalist needs to lock against this function.
///
/// Even worse, someone may be doing a jbd2_journal_dirty_data on this
/// buffer.  So we need to lock against that.  jbd2_journal_dirty_data()
/// will come out of the lock with the buffer dirty, which makes it
/// ineligible for release here.
///
/// Who else is affected by this?  hmm...  Really the only contender
/// is do_get_write_access() - it could be looking at the buffer while
/// journal_try_to_free_buffer() is changing its state.  But that
/// cannot happen because we never reallocate freed data as metadata
/// while the data is part of a transaction.  Yes?
///
/// Return false on failure, true on success
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_try_to_free_buffers")]
extern "C" fn jbd2_journal_try_to_free_buffers(
    journal: *mut journal_s,
    folio: *mut folio,
) -> bool {
    let mut head: *mut buffer_head = core::ptr::null_mut();
    let mut bh: *mut buffer_head = core::ptr::null_mut();
    let mut ret: bool = false;
    let mut __v0: i64;
    let __ret_warn_on: i32 = !folio_test_locked(folio as *const folio) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "823: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 823b - ., 3; .popsection\n# {0}",
                const 823i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_jbd2_journal_try_to_free_buffers_1,
                sym __slate_asm_string_jbd2_journal_try_to_free_buffers_2,
                const 2186i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "824: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 824b - ., 4; .popsection\n# {0}",
                const 824i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return false;
    }
    head = folio_buffers!(folio) as *mut buffer_head;
    bh = head;
    '__slate_break_3: {
        loop {
            let mut jh: *mut journal_head = core::ptr::null_mut();
            // We take our own ref against the journal_head here to avoid
            // having to add tons of locking around each instance of
            // jbd2_journal_put_journal_head().
            jh = unsafe { jbd2_journal_grab_journal_head(bh) };
            if !::slate_support::opaque_is_null(jh) {
                spin_lock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                if ::slate_support::opaque_is_null(unsafe { (*jh).b_transaction })
                    && ::slate_support::opaque_is_null(
                        unsafe { (*jh).b_next_transaction },
                    ) {
                    spin_lock(
                        unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                    );
                    // Remove written-back checkpointed metadata buffer
                    if !::slate_support::opaque_is_null(
                        unsafe { (*jh).b_cp_transaction },
                    ) {
                        unsafe { jbd2_journal_try_remove_checkpoint(jh) };
                    }
                    spin_unlock(
                        unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                    );
                }
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                unsafe { jbd2_journal_put_journal_head(jh) };
                if buffer_jbd(bh as *const buffer_head) != 0 {
                    break '__slate_break_3;
                }
            }
            let __v5: *mut buffer_head = unsafe { (*bh).b_this_page };
            bh = __v5;
            if __v5 == head {
                break;
            }
        }
        ret = unsafe { try_to_free_buffers(folio) };
    }
    ret
}

/// This buffer is no longer needed.  If it is on an older transaction's
/// checkpoint list we need to record it on this transaction's forget list
/// to pin this buffer (and hence its checkpointing transaction) down until
/// this transaction commits.  If the buffer isn't on a checkpoint list, we
/// release it.
/// Returns non-zero if JBD no longer has an interest in the buffer.
///
/// Called under j_list_lock.
///
/// Called under jh->b_state_lock.
fn __dispose_buffer(jh: *mut journal_head, transaction: *mut transaction_s) -> i32 {
    let mut may_free: i32 = 1;
    let bh: *mut buffer_head = jh2bh(jh);
    if !::slate_support::opaque_is_null(unsafe { (*jh).b_cp_transaction }) {
        JBUFFER_TRACE!();
        __jbd2_journal_temp_unlink_buffer(jh);
        // We don't want to write the buffer anymore, clear the
        // bit so that we don't confuse checks in
        // __jbd2_journal_file_buffer
        clear_buffer_dirty(bh);
        __jbd2_journal_file_buffer(jh, transaction, BJ_Forget);
        may_free = 0;
    } else {
        JBUFFER_TRACE!();
        __jbd2_journal_unfile_buffer(jh);
        unsafe { jbd2_journal_put_journal_head(jh) };
    }
    may_free
}

// jbd2_journal_invalidate_folio
//
// This code is tricky.  It has a number of cases to deal with.
//
// There are two invariants which this code relies on:
//
// i_size must be updated on disk before we start calling invalidate_folio
// on the data.
//
//  This is done in ext3 by defining an ext3_setattr method which
//  updates i_size before truncate gets going.  By maintaining this
//  invariant, we can be sure that it is safe to throw away any buffers
//  attached to the current transaction: once the transaction commits,
//  we know that the data will not be needed.
//
//  Note however that we can *not* throw away data belonging to the
//  previous, committing transaction!
//
// Any disk blocks which *are* part of the previous, committing
// transaction (and which therefore cannot be discarded immediately) are
// not going to be reused in the new running transaction
//
//  The bitmap committed_data images guarantee this: any block which is
//  allocated in one transaction and removed in the next will be marked
//  as in-use in the committed_data bitmap, so cannot be reused until
//  the next transaction to delete the block commits.  This means that
//  leaving committing buffers dirty is quite safe: the disk blocks
//  cannot be reallocated to a different file and so buffer aliasing is
//  not possible.
//
//
// The above applies mainly to ordered data mode.  In writeback mode we
// don't make guarantees about the order in which data hits disk --- in
// particular we don't guarantee that new dirty data is flushed before
// transaction commit --- so it is always safe just to discard data
// immediately in that mode.  --sct
/// The journal_unmap_buffer helper function returns zero if the buffer
/// concerned remains pinned as an anonymous buffer belonging to an older
/// transaction.
///
/// We're outside-transaction here.  Either or both of j_running_transaction
/// and j_committing_transaction may be NULL.
fn journal_unmap_buffer(
    journal: *mut journal_s,
    bh: *mut buffer_head,
    partial_page: i32,
) -> i32 {
    let mut transaction: *mut transaction_s = core::ptr::null_mut();
    let mut jh: *mut journal_head = core::ptr::null_mut();
    let mut may_free: i32 = 1;
    BUFFER_TRACE!();
    // It is safe to proceed here without the j_list_lock because the
    // buffers cannot be stolen by try_to_free_buffers as long as we are
    // holding the page lock. --sct
    jh = unsafe { jbd2_journal_grab_journal_head(bh) };
    if !::slate_support::opaque_is_null(jh) {
        // OK, we have data buffer in journaled mode
        unsafe {
            write_lock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
        spin_lock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
        spin_lock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
        // We cannot remove the buffer from checkpoint lists until the
        // transaction adding inode to orphan list (let's call it T)
        // is committed.  Otherwise if the transaction changing the
        // buffer would be cleaned from the journal before T is
        // committed, a crash will cause that the correct contents of
        // the buffer will be lost.  On the other hand we have to
        // clear the buffer dirty bit at latest at the moment when the
        // transaction marking the buffer as freed in the filesystem
        // structures is committed because from that moment on the
        // block can be reallocated and used by a different page.
        // Since the block hasn't been freed yet but the inode has
        // already been added to orphan list, it is safe for us to add
        // the buffer to BJ_Forget list of the newest transaction.
        //
        // Also we have to clear buffer_mapped flag of a truncated buffer
        // because the buffer_head may be attached to the page straddling
        // i_size (can happen only when blocksize < pagesize) and thus the
        // buffer_head can be reused when the file is extended again. So we end
        // up keeping around invalidated buffers attached to transactions'
        // BJ_Forget list just to stop checkpointing code from cleaning up
        // the transaction this buffer was modified in.
        transaction = unsafe { (*jh).b_transaction };
        if ::slate_support::opaque_is_null(transaction) {
            // First case: not on any transaction.  If it
            // has no checkpoint link, then we can zap it:
            // it's a writeback-mode buffer so we don't care
            // if it hits disk safely.
            if ::slate_support::opaque_is_null(unsafe { (*jh).b_cp_transaction }) {
                JBUFFER_TRACE!();
            } else {
                if buffer_dirty(bh as *const buffer_head) == 0 {
                    // bdflush has written it.  We can drop it now
                    unsafe { __jbd2_journal_remove_checkpoint(jh) };
                } else {
                    // OK, it must be in the journal but still not
                    // written fully to disk: it's metadata or
                    // journaled data...
                    if !::slate_support::opaque_is_null(
                        unsafe { (*journal).j_running_transaction },
                    ) {
                        // ... and once the current transaction has
                        // committed, the buffer won't be needed any
                        // longer.
                        JBUFFER_TRACE!();
                        may_free = __dispose_buffer(
                            jh,
                            unsafe { (*journal).j_running_transaction },
                        );
                    } else {
                        // There is no currently-running transaction. So the
                        // orphan record which we wrote for this file must have
                        // passed into commit.  We must attach this buffer to
                        // the committing transaction, if it exists.
                        if !::slate_support::opaque_is_null(
                            unsafe { (*journal).j_committing_transaction },
                        ) {
                            JBUFFER_TRACE!();
                            may_free = __dispose_buffer(
                                jh,
                                unsafe { (*journal).j_committing_transaction },
                            );
                        } else {
                            // The orphan record's transaction has
                            // committed.  We can cleanse this buffer
                            clear_buffer_jbddirty(bh);
                            unsafe { __jbd2_journal_remove_checkpoint(jh) };
                        }
                    }
                }
            }
        } else {
            if transaction == unsafe { (*journal).j_committing_transaction } {
                JBUFFER_TRACE!();
                // The buffer is committing, we simply cannot touch
                // it. If the page is straddling i_size we have to wait
                // for commit and try again.
                if partial_page != 0 {
                    spin_unlock(
                        unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) },
                    );
                    spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                    unsafe {
                        write_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
                    }
                    unsafe { jbd2_journal_put_journal_head(jh) };
                    // Already zapped buffer? Nothing to do...
                    if ::slate_support::opaque_is_null(unsafe { (*bh).b_bdev }) {
                        return 0;
                    }
                    return EBUSY.wrapping_neg();
                }
                // OK, buffer won't be reachable after truncate. We just clear
                // b_modified to not confuse transaction credit accounting, and
                // set j_next_transaction to the running transaction (if there
                // is one) and mark buffer as freed so that commit code knows
                // it should clear dirty bits when it is done with the buffer.
                set_buffer_freed(bh);
                if !::slate_support::opaque_is_null(
                    unsafe { (*journal).j_running_transaction },
                ) && buffer_jbddirty(bh as *const buffer_head) != 0 {
                    unsafe {
                        (*jh).b_next_transaction = (*journal).j_running_transaction;
                    }
                }
                unsafe {
                    (*jh).b_modified = 0;
                }
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
                unsafe {
                    write_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
                }
                unsafe { jbd2_journal_put_journal_head(jh) };
                return 0;
            } else {
                // Good, the buffer belongs to the running transaction.
                // We are writing our own transaction's data, not any
                // previous one's, so it is safe to throw it away
                // (remember that we expect the filesystem to have set
                // i_size already for this truncate so recovery will not
                // expose the disk blocks we are discarding here.)
                if unlikely!(
                    !(transaction == unsafe { (*journal).j_running_transaction })
                ) != 0 {
                    unsafe {
                        core::arch::asm!(
                            "825: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 825b - ., 3; .popsection\n# {0}",
                            const 825i32,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                            sym __slate_asm_string_journal_unmap_buffer_0,
                            sym __slate_asm_string_journal_unmap_buffer_1,
                            const 2439i32,
                            const 0i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                    }
                    unsafe { core::hint::unreachable_unchecked() };
                }
                JBUFFER_TRACE!();
                may_free = __dispose_buffer(jh, transaction);
            }
        }
        unsafe {
            (*jh).b_modified = 0;
        }
        // This is tricky. Although the buffer is truncated, it may be reused
        // if blocksize < pagesize and it is attached to the page straddling
        // EOF. Since the buffer might have been added to BJ_Forget list of the
        // running transaction, journal_get_write_access() won't clear
        // b_modified and credit accounting gets confused. So clear b_modified
        // here.
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
        unsafe {
            write_unlock!(core::ptr::addr_of_mut!((*journal).j_state_lock));
        }
        unsafe { jbd2_journal_put_journal_head(jh) };
    }
    clear_buffer_dirty(bh);
    if unlikely!(!(!(buffer_jbddirty(bh as *const buffer_head) != 0))) != 0 {
        unsafe {
            core::arch::asm!(
                "826: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 826b - ., 3; .popsection\n# {0}",
                const 826i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_journal_unmap_buffer_2,
                sym __slate_asm_string_journal_unmap_buffer_3,
                const 2460i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    clear_buffer_mapped(bh);
    clear_buffer_req(bh);
    clear_buffer_new(bh);
    clear_buffer_delay(bh);
    clear_buffer_unwritten(bh);
    unsafe {
        (*bh).b_bdev = core::ptr::null_mut::<block_device>();
    }
    may_free
}

/// jbd2_journal_invalidate_folio()
/// @journal: journal to use for flush...
/// @folio:    folio to flush
/// @offset:  start of the range to invalidate
/// @length:  length of the range to invalidate
///
/// Reap page buffers containing data after in the specified range in page.
/// Can return -EBUSY if buffers are part of the committing transaction and
/// the page is straddling i_size. Caller then has to wait for current commit
/// and try again.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_invalidate_folio")]
extern "C" fn jbd2_journal_invalidate_folio(
    journal: *mut journal_s,
    folio: *mut folio,
    offset: u64,
    length: u64,
) -> i32 {
    let mut head: *mut buffer_head = core::ptr::null_mut();
    let mut bh: *mut buffer_head = core::ptr::null_mut();
    let mut next: *mut buffer_head = core::ptr::null_mut();
    let stop: u32 = offset.wrapping_add(length) as u32;
    let mut curr_off: u32 = 0;
    let partial_page: i32 = (offset != 0 || length < folio_size(folio as *const folio))
        as i32;
    let mut may_free: i32 = 1;
    let mut ret: i32 = 0;
    if !folio_test_locked(folio as *const folio) {
        unsafe {
            core::arch::asm!(
                "827: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 827b - ., 3; .popsection\n# {0}",
                const 827i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_jbd2_journal_invalidate_folio_0,
                sym __slate_asm_string_jbd2_journal_invalidate_folio_1,
                const 2493i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    head = folio_buffers!(folio) as *mut buffer_head;
    if ::slate_support::opaque_is_null(head) {
        return 0;
    }
    if unlikely!(
        (stop as u64) > folio_size(folio as *const folio) || (stop as u64) < length
    ) != 0 {
        unsafe {
            core::arch::asm!(
                "828: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 828b - ., 3; .popsection\n# {0}",
                const 828i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_jbd2_journal_invalidate_folio_2,
                sym __slate_asm_string_jbd2_journal_invalidate_folio_3,
                const 2498i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    // We will potentially be playing with lists other than just the
    // data lists (especially for journaled data mode), so be
    // cautious in our locking.
    bh = head;
    loop {
        let next_off: u32 = (curr_off as u64).wrapping_add(unsafe { (*bh).b_size })
            as u32;
        next = unsafe { (*bh).b_this_page };
        if next_off > stop {
            return 0;
        }
        if offset <= (curr_off as u64) {
            // This block is wholly outside the truncation point
            lock_buffer(bh);
            ret = journal_unmap_buffer(journal, bh, partial_page);
            unsafe { unlock_buffer(bh) };
            if ret < 0 {
                return ret;
            }
            may_free &= ret;
        }
        curr_off = next_off;
        bh = next;
        if bh == head {
            break;
        }
    }
    if partial_page == 0 {
        if may_free != 0 && unsafe { try_to_free_buffers(folio) } {
            if unlikely!(!folio_buffers!(folio).is_null()) != 0 {
                unsafe {
                    core::arch::asm!(
                        "829: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 829b - ., 3; .popsection\n# {0}",
                        const 829i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                        sym __slate_asm_string_jbd2_journal_invalidate_folio_5,
                        sym __slate_asm_string_jbd2_journal_invalidate_folio_6,
                        const 2528i32,
                        const 0i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                unsafe { core::hint::unreachable_unchecked() };
            }
        }
    }
    0
}

/// File a buffer on the given transaction list.
#[unsafe(no_mangle)]
extern "C" fn __jbd2_journal_file_buffer(
    jh: *mut journal_head,
    transaction: *mut transaction_s,
    jlist: i32,
) {
    let mut list: *mut *mut journal_head = core::ptr::null_mut::<*mut journal_head>();
    let mut was_dirty: bool = false;
    let bh: *mut buffer_head = jh2bh(jh);
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*jh).b_state_lock));
    }
    if unlikely!(
        !((unsafe {
            raw_spin_is_locked!(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*(*transaction).t_journal).j_list_lock)).__slate_anon_0.rlock)
            )
        }) != 0)
    ) != 0 {
        unsafe {
            core::arch::asm!(
                "830: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 830b - ., 3; .popsection\n# {0}",
                const 830i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string___jbd2_journal_file_buffer_0,
                sym __slate_asm_string___jbd2_journal_file_buffer_1,
                const 2544i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    if unlikely!(!((unsafe { (*jh).b_jlist }) < (BJ_Types as u32))) != 0 {
        unsafe {
            core::arch::asm!(
                "831: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 831b - ., 3; .popsection\n# {0}",
                const 831i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string___jbd2_journal_file_buffer_2,
                sym __slate_asm_string___jbd2_journal_file_buffer_3,
                const 2546i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    if unlikely!(
        !((unsafe { (*jh).b_transaction }) == transaction
            || ::slate_support::opaque_is_null(unsafe { (*jh).b_transaction }))
    ) != 0 {
        unsafe {
            core::arch::asm!(
                "832: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 832b - ., 3; .popsection\n# {0}",
                const 832i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string___jbd2_journal_file_buffer_4,
                sym __slate_asm_string___jbd2_journal_file_buffer_5,
                const 2548i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    if !::slate_support::opaque_is_null(unsafe { (*jh).b_transaction })
        && (unsafe { (*jh).b_jlist }) == (jlist as u32) {
        return;
    }
    if jlist == BJ_Metadata || jlist == BJ_Reserved || jlist == BJ_Shadow
        || jlist == BJ_Forget {
        // For metadata buffers, we track dirty bit in buffer_jbddirty
        // instead of buffer_dirty. We should not see a dirty bit set
        // here because we clear it in do_get_write_access but e.g.
        // tune2fs can modify the sb and set the dirty bit at any time
        // so we try to gracefully handle that.
        if buffer_dirty(bh as *const buffer_head) != 0 {
            warn_dirty_buffer(bh);
        }
        if test_clear_buffer_dirty(bh) != 0 || test_clear_buffer_jbddirty(bh) != 0 {
            was_dirty = true;
        }
    }
    if !::slate_support::opaque_is_null(unsafe { (*jh).b_transaction }) {
        __jbd2_journal_temp_unlink_buffer(jh);
    } else {
        unsafe { jbd2_journal_grab_journal_head(bh) };
    }
    unsafe {
        (*jh).b_transaction = transaction;
    }
    match jlist {
        0 => {
            if unlikely!(!unsafe { (*jh).b_committed_data.is_null() }) != 0 {
                unsafe {
                    core::arch::asm!(
                        "833: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 833b - ., 3; .popsection\n# {0}",
                        const 833i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                        sym __slate_asm_string___jbd2_journal_file_buffer_6,
                        sym __slate_asm_string___jbd2_journal_file_buffer_7,
                        const 2577i32,
                        const 0i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                unsafe { core::hint::unreachable_unchecked() };
            }
            if unlikely!(!unsafe { (*jh).b_frozen_data.is_null() }) != 0 {
                unsafe {
                    core::arch::asm!(
                        "834: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 834b - ., 3; .popsection\n# {0}",
                        const 834i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                        sym __slate_asm_string___jbd2_journal_file_buffer_8,
                        sym __slate_asm_string___jbd2_journal_file_buffer_9,
                        const 2578i32,
                        const 0i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                unsafe { core::hint::unreachable_unchecked() };
            }
            return;
        }
        1 => {
            unsafe {
                (*transaction).t_nr_buffers = (*transaction).t_nr_buffers
                    .wrapping_add(1);
            }
            list = unsafe { core::ptr::addr_of_mut!((*transaction).t_buffers) };
        }
        2 => {
            list = unsafe { core::ptr::addr_of_mut!((*transaction).t_forget) };
        }
        3 => {
            list = unsafe { core::ptr::addr_of_mut!((*transaction).t_shadow_list) };
        }
        4 => {
            list = unsafe { core::ptr::addr_of_mut!((*transaction).t_reserved_list) };
        }
        _ => {}
    }
    __blist_add_buffer(list, jh);
    unsafe {
        (*jh).b_jlist = jlist as u32;
    }
    if was_dirty {
        set_buffer_jbddirty(bh);
    }
}

#[unsafe(no_mangle)]
extern "C" fn jbd2_journal_file_buffer(
    jh: *mut journal_head,
    transaction: *mut transaction_s,
    jlist: i32,
) {
    spin_lock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
    spin_lock(
        unsafe { core::ptr::addr_of_mut!((*(*transaction).t_journal).j_list_lock) },
    );
    __jbd2_journal_file_buffer(jh, transaction, jlist);
    spin_unlock(
        unsafe { core::ptr::addr_of_mut!((*(*transaction).t_journal).j_list_lock) },
    );
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
}

// Remove a buffer from its current buffer list in preparation for
// dropping it from its current transaction entirely.  If the buffer has
// already started to be used by a subsequent transaction, refile the
// buffer on that transaction's metadata list.
//
// Called under j_list_lock
// Called under jh->b_state_lock
//
// When this function returns true, there's no next transaction to refile to
// and the caller has to drop jh reference through
// jbd2_journal_put_journal_head().
/// __jbd2_journal_refile_buffer() with necessary locking added. We take our
/// bh reference so that we can safely unlock bh.
///
/// The jh and bh may be freed by this call.
#[unsafe(no_mangle)]
extern "C" fn jbd2_journal_refile_buffer(
    journal: *mut journal_s,
    jh: *mut journal_head,
) {
    let mut drop: bool = false;
    spin_lock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
    spin_lock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
    drop = __jbd2_journal_refile_buffer(jh);
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*jh).b_state_lock) });
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
    if drop {
        unsafe { jbd2_journal_put_journal_head(jh) };
    }
}

// File inode in the inode list of the handle's transaction
fn jbd2_journal_file_inode(
    handle: *mut jbd2_journal_handle,
    jinode: *mut jbd2_inode,
    flags: u64,
    start_byte: i64,
    end_byte: i64,
) -> i32 {
    let transaction: *mut transaction_s = unsafe {
        (*handle).__slate_anon_0.h_transaction
    };
    let mut journal: *mut journal_s = core::ptr::null_mut();
    let mut start_page: u64 = 0;
    let mut end_page: u64 = 0;
    let mut err: i32 = 0;
    let mut abort_transaction: bool = false;
    if is_handle_aborted(handle) != 0 {
        return EROFS.wrapping_neg();
    }
    journal = unsafe { (*transaction).t_journal };
    unsafe {
        jbd2_debug__3!(
            c"Adding inode %llu, tid:%d\n".as_ptr() as *mut u8,
            (*(*jinode).i_vfs_inode).i_ino,
            (*transaction).t_tid
        );
    }
    start_page = (start_byte >> PAGE_SHIFT) as u64;
    end_page = ((end_byte >> PAGE_SHIFT) as u64).wrapping_add(1);
    spin_lock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_840() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__8!((*jinode).i_flags, (*jinode).i_flags | flags);
    }
    if unsafe { (*jinode).i_dirty_start_page != (*jinode).i_dirty_end_page } {
        if !(__native_word__3!()
            || ((const { core::mem::size_of::<u64>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_844() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        let mut __v1: u64;
        let __UNIQUE_ID_x__841: u64 = unsafe { (*jinode).i_dirty_start_page };
        let __UNIQUE_ID_y__842: u64 = start_page;
        if __types_ok!(__UNIQUE_ID_x__841, __UNIQUE_ID_y__842) == 0 {
            unsafe { __compiletime_assert_843() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = if __UNIQUE_ID_x__841 < __UNIQUE_ID_y__842 {
            __UNIQUE_ID_x__841
        } else {
            __UNIQUE_ID_y__842
        };
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!((*jinode).i_dirty_start_page) as *mut u64,
                __v1,
            )
        };
        if !(__native_word__3!()
            || ((const { core::mem::size_of::<u64>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_848() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        let mut __v2: u64;
        let __UNIQUE_ID_x__845: u64 = unsafe { (*jinode).i_dirty_end_page };
        let __UNIQUE_ID_y__846: u64 = end_page;
        if __types_ok!(__UNIQUE_ID_x__845, __UNIQUE_ID_y__846) == 0 {
            unsafe { __compiletime_assert_847() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = if __UNIQUE_ID_x__845 > __UNIQUE_ID_y__846 {
            __UNIQUE_ID_x__845
        } else {
            __UNIQUE_ID_y__846
        };
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!((*jinode).i_dirty_end_page) as *mut u64,
                __v2,
            )
        };
    } else {
        // Publish a new non-empty range by making end visible first.
        if !(__native_word__3!()
            || ((const { core::mem::size_of::<u64>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_849() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__8!((*jinode).i_dirty_end_page, end_page);
        }
        if !(__native_word__3!()
            || ((const { core::mem::size_of::<u64>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_850() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__8!((*jinode).i_dirty_start_page, start_page);
        }
    }
    // Is inode already attached where we need it?
    if !((unsafe { (*jinode).i_transaction }) == transaction
        || (unsafe { (*jinode).i_next_transaction }) == transaction) {
        // We only ever set this variable to 1 so the test is safe. Since
        // t_need_data_flush is likely to be set, we do the test to save some
        // cacheline bouncing
        if (unsafe { (*transaction).t_need_data_flush }) == 0 {
            unsafe {
                (*transaction).t_need_data_flush = 1;
            }
        }
        // On some different transaction's list - should be
        // the committing one
        if !::slate_support::opaque_is_null(unsafe { (*jinode).i_transaction }) {
            let mut __v3: i64;
            let __ret_warn_on: i32 = (!::slate_support::opaque_is_null(
                unsafe { (*jinode).i_next_transaction },
            )
                || unsafe {
                    (*jinode).i_transaction != (*journal).j_committing_transaction
                }) as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                unsafe {
                    core::arch::asm!(
                        "851: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 851b - ., 3; .popsection\n# {0}",
                        const 851i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_jbd2_journal_file_inode_4,
                        sym __slate_asm_string_jbd2_journal_file_inode_5,
                        const 2747i32,
                        const 2307i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "852: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 852b - ., 4; .popsection\n# {0}",
                        const 852i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            __v3 = (__ret_warn_on != 0) as i64;
            if __v3 != 0 {
                unsafe {
                    printk__5!(
                        c"\x013JBD2: %s: assertion failure: i_next_transaction=%p i_transaction=%p j_committing_transaction=%p\n"
                            .as_ptr() as *mut u8,
                        (*journal).j_devname.as_mut_ptr(),
                        (*jinode).i_next_transaction,
                        (*jinode).i_transaction,
                        (*journal).j_committing_transaction
                    );
                }
                err = EINVAL.wrapping_neg();
                abort_transaction = true;
            } else {
                unsafe {
                    (*jinode).i_next_transaction = transaction;
                }
            }
        } else {
            // Not on any transaction list...
            let mut __v7: i64;
            let __ret_warn_on: i32 = !::slate_support::opaque_is_null(
                unsafe { (*jinode).i_next_transaction },
            ) as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                unsafe {
                    core::arch::asm!(
                        "853: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 853b - ., 3; .popsection\n# {0}",
                        const 853i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_jbd2_journal_file_inode_8,
                        sym __slate_asm_string_jbd2_journal_file_inode_9,
                        const 2760i32,
                        const 2307i32,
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
            __v7 = (__ret_warn_on != 0) as i64;
            if __v7 != 0 {
                err = EINVAL.wrapping_neg();
                abort_transaction = true;
            } else {
                unsafe {
                    (*jinode).i_transaction = transaction;
                }
                unsafe {
                    list_add(
                        core::ptr::addr_of_mut!((*jinode).i_list),
                        core::ptr::addr_of_mut!((*transaction).t_inode_list),
                    )
                };
            }
        }
    }
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*journal).j_list_lock) });
    if abort_transaction {
        unsafe { jbd2_journal_abort(journal, err) };
    }
    err
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_inode_ranged_write")]
extern "C" fn jbd2_journal_inode_ranged_write(
    handle: *mut jbd2_journal_handle,
    jinode: *mut jbd2_inode,
    start_byte: i64,
    length: i64,
) -> i32 {
    jbd2_journal_file_inode(
        handle,
        jinode,
        (JI_WRITE_DATA | JI_WAIT_DATA) as u64,
        start_byte,
        start_byte.wrapping_add(length).wrapping_sub(1),
    )
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.transaction.jbd2_journal_inode_ranged_wait")]
extern "C" fn jbd2_journal_inode_ranged_wait(
    handle: *mut jbd2_journal_handle,
    jinode: *mut jbd2_inode,
    start_byte: i64,
    length: i64,
) -> i32 {
    jbd2_journal_file_inode(
        handle,
        jinode,
        JI_WAIT_DATA as u64,
        start_byte,
        start_byte.wrapping_add(length).wrapping_sub(1),
    )
}

// File truncate and transaction commit interact with each other in a
// non-trivial way.  If a transaction writing data block A is
// committing, we cannot discard the data by truncate until we have
// written them.  Otherwise if we crashed after the transaction with
// write has committed but before the transaction with truncate has
// committed, we could see stale data in block A.  This function is a
// helper to solve this problem.  It starts writeout of the truncated
// part in case it is in the committing transaction.
//
// Filesystem code must call this function when inode is journaled in
// ordered mode before truncation happens and after the inode has been
// placed on orphan list with the new inode size. The second condition
// avoids the race that someone writes new data and we start
// committing the transaction after this function has been called but
// before a transaction for truncate is started (and furthermore it
// allows us to optimize the case where the addition to orphan list
// happens in the same transaction as write --- we don't have to write
// any data in such case).
static __slate_asm_string___jbd2_journal_file_buffer_0: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_file_buffer_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_file_buffer_2: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_file_buffer_3: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_file_buffer_4: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_file_buffer_5: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_file_buffer_6: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_file_buffer_7: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_file_buffer_8: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_file_buffer_9: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_refile_buffer_0: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_refile_buffer_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_refile_buffer_2: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_refile_buffer_3: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_refile_buffer_4: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_refile_buffer_5: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_temp_unlink_buffer_0: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_temp_unlink_buffer_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_temp_unlink_buffer_2: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_temp_unlink_buffer_3: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_temp_unlink_buffer_4: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_temp_unlink_buffer_5: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_temp_unlink_buffer_6: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_temp_unlink_buffer_7: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_unfile_buffer_0: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_unfile_buffer_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_unfile_buffer_2: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_unfile_buffer_3: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___jbd2_journal_unreserve_handle_0: [u8; 1] = *b"\0";

static __slate_asm_string___jbd2_journal_unreserve_handle_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string___kmem_cache_default_args_1: [u8; 1] = *b"\0";

static __slate_asm_string___kmem_cache_default_args_2: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_add_transaction_credits_0: [u8; 1] = *b"\0";

static __slate_asm_string_add_transaction_credits_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_do_get_write_access_10: [u8; 1] = *b"\0";

static __slate_asm_string_do_get_write_access_11: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_do_get_write_access_4: [u8; 1] = *b"\0";

static __slate_asm_string_do_get_write_access_5: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_do_get_write_access_7: [u8; 1] = *b"\0";

static __slate_asm_string_do_get_write_access_8: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_jbd2__journal_start_1: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2__journal_start_2: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_get_transaction_1: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_get_transaction_2: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_dirty_metadata_11: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_dirty_metadata_12: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_dirty_metadata_15: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_dirty_metadata_16: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_dirty_metadata_19: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_dirty_metadata_20: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_dirty_metadata_22: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_dirty_metadata_23: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_dirty_metadata_5: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_dirty_metadata_6: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_file_inode_4: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_file_inode_5: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_file_inode_8: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_file_inode_9: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_forget_10: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_forget_11: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_forget_4: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_forget_5: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_forget_7: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_forget_8: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_get_create_access_2: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_get_create_access_3: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_init_transaction_cache_0: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_init_transaction_cache_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_invalidate_folio_0: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_invalidate_folio_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_invalidate_folio_2: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_invalidate_folio_3: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_invalidate_folio_5: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_invalidate_folio_6: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_set_triggers_1: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_set_triggers_2: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_start_reserved_1: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_start_reserved_2: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_start_reserved_4: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_start_reserved_5: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_try_to_free_buffers_1: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_try_to_free_buffers_2: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_jbd2_journal_unlock_updates_0: [u8; 1] = *b"\0";

static __slate_asm_string_jbd2_journal_unlock_updates_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_journal_unmap_buffer_0: [u8; 1] = *b"\0";

static __slate_asm_string_journal_unmap_buffer_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_journal_unmap_buffer_2: [u8; 1] = *b"\0";

static __slate_asm_string_journal_unmap_buffer_3: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_start_this_handle_1: [u8; 1] = *b"\0";

static __slate_asm_string_start_this_handle_2: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_start_this_handle_6: [u8; 1] = *b"\0";

static __slate_asm_string_start_this_handle_7: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_stop_this_handle_0: [u8; 1] = *b"\0";

static __slate_asm_string_stop_this_handle_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_stop_this_handle_2: [u8; 1] = *b"\0";

static __slate_asm_string_stop_this_handle_3: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_stop_this_handle_4: [u8; 1] = *b"\0";

static __slate_asm_string_stop_this_handle_5: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";

static __slate_asm_string_wait_transaction_switching_1: [u8; 1] = *b"\0";

static __slate_asm_string_wait_transaction_switching_2: [u8; 51] = *b"/home/takashi/c-corpus/linux/fs/jbd2/transaction.c\0";
