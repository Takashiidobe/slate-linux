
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
//! SPDX-License-Identifier: GPL-2.0
//!
//! Common Block IO controller cgroup interface
//!
//! Based on ideas and code from CFQ, CFS and BFQ:
//! Copyright (C) 2003 Jens Axboe <axboe@kernel.dk>
//!
//! Copyright (C) 2008 Fabio Checconi <fabio@gandalf.sssup.it>
//! 		      Paolo Valente <paolo.valente@unimore.it>
//!
//! Copyright (C) 2009 Vivek Goyal <vgoyal@redhat.com>
//! 	              Nauman Rafique <nauman@google.com>
//!
//! For policy-specific per-blkcg data:
//! Copyright (C) 2015 Paolo Valente <paolo.valente@unimore.it>
//!                    Arianna Avanzini <avanzini.arianna@gmail.com>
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
//! set if VM shared between processes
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
//! This counts to 15. Any more, it will return 16th argument.
//! # chars in a path name including nul
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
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
//! inhibit tail-call optimization
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! warning conditions
//! Internal kernel timer frequency
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! issue num suppressed message on exit
//! strlen("ratelimit") + 1
//! label
//! Bit size and mask of CPU number stored in the per CPU data (and TSC_AUX)
//! PAGE_SHIFT determines the page size.
//!
//! Note: This definition is required because PAGE_SHIFT is used
//! in several places throughout the codebase.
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
//! Package not installed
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
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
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
//! Used in tsk->__state:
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
//! time_after64 - returns true if the time a is after time b.
//! @a: first comparable as __u64
//! @b: second comparable as __u64
//!
//! This must be used when utilizing jiffies_64 (i.e. return value of
//! get_jiffies_64()).
//!
//! Return: %true is time a is after time b, otherwise %false.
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
//! Gives us 8 prio classes with 13-bits of data for each class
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
//! Generate SD flag indexes
//! 31 pointers + header align the folio_batch structure to a power of two
//! Flags in backing_dev_info::capability
//!
//! BDI_CAP_WRITEBACK:		Supports dirty page writeback, and dirty pages
//! 				should contribute to accounting
//! BDI_CAP_STRICTLIMIT:		Keep number of dirty pages below bdi threshold
//! The microseconds/nanosecond delay multiplicators are used to convert a
//! constant microseconds/nanoseconds value to a value which can be used by the
//! architectures specific implementation to transform it into loops.
//! should be >= TASK_COMM_LEN
//! in linux/sched.h
//! hlist_nulls_first_rcu - returns the first element of the hash list.
//! @head: the head of the list.
//! define the enumeration of all cgroup subsystems
//! To avoid confusing the compiler (and generating warnings) with code
//! that attempts to access what would be a 0-element array (i.e. sized
//! to a potentially empty array when CGROUP_SUBSYS_COUNT == 0), this
//! constant expression can be added.
//! These are specified by iBCS2
//! Epoll event masks
//! See the comment in asm-generic/io.h about ioremap_np().
//! 8237 DMA controllers
//! We are using top down, so it is safe to use 0 here
//! These macros should be used after a dma_map_sg call has been done
//! to get bus addresses of each of the SG entries and their lengths.
//! You should only work with the number of sg entries dma_map_sg
//! returns, or alternatively stop on the first sg_dma_len(sg) which
//! is 0.
//! percpu_counter batch for blkg_[rw]stats, per-cpu drift doesn't matter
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
// DECLARE_FLEX_ARRAY() - Declare a flexible array usable in a union
//
// @TYPE: The type of each flexible array element
// @NAME: The name of the flexible array member
//
// In order to have a flexible array member in a union or alone in a
// struct, it needs to be wrapped in an anonymous struct with at least 1
// named member, but that member can be empty.
// New user namespace
// SCHED_ISO: reserved but not implemented yet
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
// Concatenate two parameters, but allow them to be expanded beforehand.
// objtool annotation to ignore the alternatives and only consider the original
// instruction(s).
// This should be used to refer to an instruction that is considered
// terminating, like a noreturn CALL or UD2 when we know they are not -- eg
// WARN using UD2.
// Annotate a special section entry.  This emables livepatch module generation
// to find and extract individual special section entries as needed.
// reg := -EIO
// reg := -EIO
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
// Not a typewriter
// Text file busy
// Value too large for defined data type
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
// No static inline type checking - see Subtlety (1) above.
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
// N 32-bit words worth of info
// signal notifications exist
// rescheduling necessary
// idle is polling for TIF_NEED_RESCHED
// Run RSEQ fast path
// re-arm the timer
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
// disable sas during sighandling
// If !LOCKDEP, the value is meaningless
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
// time_before64 - returns true if the time a is before time b.
// @a: first comparable as __u64
// @b: second comparable as __u64
//
// This must be used when utilizing jiffies_64 (i.e. return value of
// get_jiffies_64()).
//
// Return: %true is time a is before time b, otherwise %false.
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
// The 10 bits between the priority class and the priority level are used to
// optionally define I/O hints for any combination of I/O priority class and
// level. Depending on the kernel configuration, I/O scheduler being used and
// the target I/O device being used, hints can influence how I/Os are processed
// without affecting the I/O scheduling ordering defined by the I/O priority
// class and level.
// Implementation specific max size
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
// Generate SD flag bits
// The maximum constant udelay/ndelay value picked out of thin air to prevent
// too long constant udelays/ndelays.
// hlist_nulls_next_rcu - returns the element of the list after @node.
// @node: element of the list.
// hlist_nulls_pprev_rcu - returns the dereferenced pprev of @node.
// @node: element of the list.
// 8 bit slave DMA, channels 0..3
// 16 bit master DMA, ch 4(=slave input)..7
// single-channel mask (w)
// mode register (w)
// clear pointer flip-flop (w)
// single-channel mask (w)
// mode register (w)
// clear pointer flip-flop (w)
// DMA page registers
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
const BD_PARTNO: i32 = 255i32;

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

const BLKCG_MAX_POLS: i32 = 6i32;

const BLKG_DESTROY_BATCH_SIZE: i32 = 64i32;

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

const EINVAL: i32 = 22i32;

const ENODEV: i32 = 19i32;

const ENOMEM: i32 = 12i32;

const ENOSPC: i32 = 28i32;

const EOPNOTSUPP: i32 = 95i32;

const ERESTARTNOINTR: i32 = 513i32;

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

macro_rules! GFP_NOIO {
    () => {
        (BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) | BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32))
            as u32
    };
}

macro_rules! GFP_NOWAIT {
    () => {
        (BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32) as u32)
            | (BIT!(___GFP_NOWARN_BIT as i32) as u32)
    };
}

macro_rules! INIT_HLIST_HEAD {
    ($ptr:expr) => {
        unsafe {
            (*$ptr).first = core::ptr::null_mut::<hlist_node>();
        }
    };
}

macro_rules! INIT_RADIX_TREE {
    ($root:expr, $mask:expr) => {
        xa_init_flags($root, $mask);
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

macro_rules! MKDEV {
    ($ma:expr, $mi:expr) => {
        ($ma) << 20i32 | $mi
    };
}

const NSEC_PER_MSEC: i64 = 1000000i64;

macro_rules! PASS_BUCKET_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

macro_rules! PASS_KMALLOC_PARAMS {
    ($_size:expr) => {
        PASS_BUCKET_PARAMS!($_size)
    };
}

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

const PF_BLOCK_TS: i32 = 0x20000000i32;

const PF_KTHREAD: i32 = 0x00200000i32;

const PF_MEMALLOC_NOIO: i32 = 0x00080000i32;

/// We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
macro_rules! PREEMPT_NEED_RESCHED {
    () => {
        !((1i64.wrapping_neg() as u64) >> 1i32)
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

macro_rules! REQ_OP_MASK {
    () => {
        (1i32 << 8i32).wrapping_sub(1) as u32
    };
}

const SIGKILL: i32 = 9i32;

const SIZE_MAX: u64 = !(0i32 as u64);

const TIF_NOTIFY_RESUME: i32 = 0i32;

const TIF_SIGPENDING: i32 = 1i32;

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

const _NSIG_BPW: i32 = 64i32;

const _NSIG_WORDS: i32 = 64i32 / 64i32;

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

macro_rules! __IRQ_MASK {
    ($x:expr) => {
        (1u64 << $x).wrapping_sub(1)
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

macro_rules! __WRITE_ONCE__13 {
    ($x:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut *mut hlist_node,
                core::ptr::null_mut::<*mut hlist_node>(),
            )
        };
    };
}

macro_rules! __WRITE_ONCE__7 {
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

macro_rules! __WRITE_ONCE__9 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut blkcg_gq,
                $val,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__3 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut u64, $val)
        };
    };
}

macro_rules! __WRITE_ONCE__5 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut hlist_node,
                $val,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__6 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut *mut hlist_node,
                $val,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__2 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut i32, $val)
        };
    };
}

macro_rules! __WRITE_ONCE__16 {
    ($x:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut blkg_policy_data,
                core::ptr::null_mut::<blkg_policy_data>(),
            )
        };
    };
}

macro_rules! __WRITE_ONCE__4 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut u32,
                ($val) as u32,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__18 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut blkg_policy_data,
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
    ($x:expr) => {
        __acquire_ctx_lock__2(($x) as *const spinlock);
    };
}

/// __acquire_shared() - function to acquire context lock shared
/// @x: context lock instance pointer
///
/// No-op function that acquires the given context lock instance @x with shared
/// access.
macro_rules! __acquire_shared {
    ($x:expr) => {
        __acquire_shared_ctx_lock__6($x);
    };
}

macro_rules! __clear_bit {
    ($nr:expr, $addr:expr) => {
        bitop__7!($nr, $addr);
    };
}

macro_rules! __cmp_once {
    ($type:ty, $x:expr, $y:expr) => {
        {
            let mut __v: $type;
            let __UNIQUE_ID_x__1: $type = $x;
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

macro_rules! __cmp_once__8 {
    ($type:ty, $x:expr, $y:expr) => {
        {
            let mut __v: $type;
            let __UNIQUE_ID_x__1: $type = $x;
            let __UNIQUE_ID_y__1: $type = $y;
            __v = if __UNIQUE_ID_x__1 > __UNIQUE_ID_y__1 {
                __UNIQUE_ID_x__1
            } else {
                __UNIQUE_ID_y__1
            };
            __v
        }
    };
}

macro_rules! __cmp_once__2 {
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

macro_rules! __ismask {
    ($x:expr) => {
        unsafe {
            *(core::ptr::addr_of!(_ctype) as *const u8)
                .wrapping_offset(((($x) as u8) as i32) as isize)
        }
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
macro_rules! __native_word__17 {
    () => {
        ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__22 {
    () => {
        ((const { core::mem::size_of::<*mut css_set>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut css_set>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut css_set>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut css_set>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__5 {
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
macro_rules! __native_word__8 {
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
macro_rules! __native_word__7 {
    () => {
        ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__13 {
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
macro_rules! __native_word__14 {
    () => {
        ((const { core::mem::size_of::<*mut blkg_policy_data>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut blkg_policy_data>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut blkg_policy_data>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut blkg_policy_data>() }) as u64)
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

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__9 {
    () => {
        ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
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
        __release_ctx_lock__9(($x) as *const local_lock);
    };
}

/// __release() - function to release context lock exclusively
/// @x: context lock instance pointer
///
/// No-op function that releases the given context lock instance @x.
macro_rules! __release {
    ($x:expr) => {
        __release_ctx_lock__1(($x) as *const raw_spinlock);
    };
}

/// __release_shared() - function to release context lock shared
/// @x: context lock instance pointer
///
/// No-op function that releases the given context lock instance @x with shared
/// access.
macro_rules! __release_shared {
    ($x:expr) => {
        __release_shared_ctx_lock__6($x);
    };
}

/// The following macros are non-atomic versions of their non-underscored
/// counterparts.
macro_rules! __set_bit {
    ($nr:expr, $addr:expr) => {
        bitop__6!($nr, $addr);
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
macro_rules! __verify_pcpu_ptr__19 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<local_lock>() as *const ();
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
macro_rules! __verify_pcpu_ptr__7 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<disk_stats>() as *const ();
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
macro_rules! __verify_pcpu_ptr__20 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<local_trylock>()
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
        let __vpp_verify: *const () = core::ptr::null_mut::<llist_head>() as *const ();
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
macro_rules! __verify_pcpu_ptr__13 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<blkg_iostat_set>()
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
macro_rules! bitop__6 {
    ($nr:expr, $addr:expr) => {
        if (unsafe {
            __slate_intrinsic_a39e427d3b6c2df4($nr)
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
macro_rules! bitop__7 {
    ($nr:expr, $addr:expr) => {
        if (unsafe {
            __slate_intrinsic_a39e427d3b6c2df4($nr)
                && __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0)
        }) && (($addr) as u64) != 0
            && unsafe { __slate_intrinsic_f217c4720f04f6db(*(($addr) as *const u64)) } {
            generic___clear_bit(($nr) as u64, ($addr) as *mut u64);
        } else {
            ___clear_bit(($nr) as u64, ($addr) as *mut u64);
        }
    };
}

macro_rules! blk_queue_dying {
    ($q:expr) => {
        unsafe {
            test_bit!(
                QUEUE_FLAG_DYING as i32,
                core::ptr::addr_of_mut!((*$q).queue_flags)
            )
        }
    };
}

/// cgroup_subsys_on_dfl - fast test on whether a subsys is on default hierarchy
/// @ss: subsystem in question
macro_rules! cgroup_subsys_on_dfl {
    () => {
        static_branch_likely!(core::ptr::addr_of_mut!(io_cgrp_subsys_on_dfl_key))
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
            c"/home/takashi/c-corpus/linux/block/blk-cgroup.c".as_ptr() as *const u8,
            595i32,
            0u32,
        );
        __v = _cond_resched();
    };
}

macro_rules! cond_resched__7 {
    () => {
        let mut __v: i32;
        __might_resched(
            c"/home/takashi/c-corpus/linux/block/blk-cgroup.c".as_ptr() as *const u8,
            1292i32,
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
macro_rules! container_of__13 {
    ($ptr:expr) => {
        {
            let mut __v: *mut blkcg_gq;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__14!() as isize)) as *mut ())
                    as *mut blkcg_gq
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
macro_rules! container_of__29 {
    ($ptr:expr) => {
        {
            let mut __v: *mut blkcg_gq;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__40!() as isize)) as *mut ())
                    as *mut blkcg_gq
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
macro_rules! container_of__33 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__64!($type) as isize)) as *mut ())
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
macro_rules! container_of__35 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__56!() as isize)) as *mut ())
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
macro_rules! container_of__3 {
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
macro_rules! container_of__46 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__51!($type) as isize)) as *mut ())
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
macro_rules! container_of__47 {
    ($ptr:expr) => {
        {
            let mut __v: *mut blkg_iostat_set;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__16!() as isize)) as *mut ())
                    as *mut blkg_iostat_set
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
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__10!() as isize)) as *mut ())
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
macro_rules! container_of__7 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__7!($type) as isize)) as *mut ())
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
macro_rules! container_of__56 {
    ($ptr:expr) => {
        {
            let mut __v: *mut blkcg;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__33!() as isize)) as *mut ())
                    as *mut blkcg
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

macro_rules! debug_normal_state_change {
    () => {};
}

macro_rules! dev_to_bdev {
    ($device:expr) => {
        {
            let mut __v: *mut block_device;
            __v = unsafe {
                (((($device) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof!(block_device) as isize)) as *mut ())
                    as *mut block_device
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

macro_rules! disk_to_dev {
    ($disk:expr) => {
        unsafe { core::ptr::addr_of_mut!((*(*$disk).part0).bd_device) }
    };
}

macro_rules! hlist_entry {
    ($ptr:expr) => {
        container_of__13!($ptr)
    };
}

macro_rules! hlist_entry__4 {
    ($ptr:expr, $type:ty) => {
        container_of__46!($ptr, $type)
    };
}

macro_rules! hlist_entry_safe {
    ($ptr:expr) => {
        {
            let mut __v: *mut blkcg_gq;
            let ____ptr: *mut hlist_node = $ptr;
            let __v2: *mut blkcg_gq = if !::slate_support::opaque_is_null(____ptr) {
                hlist_entry!(____ptr)
            } else {
                core::ptr::null_mut::<blkcg_gq>()
            };
            __v = __v2;
            __v
        }
    };
}

macro_rules! in_task {
    () => {
        !((preempt_count() as u64)
            & (__IRQ_MASK!(1i32.wrapping_add(3i32.wrapping_mul(IS_ENABLED__2!())))
                << 0i32
                    .wrapping_add(8i32)
                    .wrapping_add(8)
                    .wrapping_add(8)
                    .wrapping_add(4)
                | __IRQ_MASK!(4i32)
                    << 0i32.wrapping_add(8i32).wrapping_add(8).wrapping_add(8)
                | 1u64 << 0i32.wrapping_add(8i32)) != 0)
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type {
    () => {
        (1i32.wrapping_neg() as u64) < (1i32 as u64)
    };
}

/// Note: isspace() must return false for %NUL-terminator
macro_rules! isspace {
    ($c:expr) => {
        (__ismask!($c) as i32) & 0x20 != 0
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

macro_rules! kcsan_rmb {
    () => {};
}

macro_rules! kmalloc_index {
    ($s:expr) => {
        __kmalloc_index($s, 1i32 != 0i32)
    };
}

/// Add a ktime_t variable and a scalar nanosecond value.
/// res = kt + nsval:
macro_rules! ktime_add_ns {
    ($kt:expr, $nsval:expr) => {
        $kt.wrapping_add($nsval)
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

macro_rules! likely__3 {
    ($x:expr) => {
        !$x.is_null() as i64
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__4 {
    ($ptr:expr) => {
        container_of__29!($ptr)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__9 {
    ($ptr:expr) => {
        container_of__56!($ptr)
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
macro_rules! list_first_entry__8 {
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
macro_rules! list_first_entry__9 {
    ($ptr:expr) => {
        unsafe { list_entry__9!((*$ptr).next) }
    };
}

/// list_last_entry - get the last element from a list
/// @ptr:	the list head to take the element from.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
///
/// Note, that list is expected to be not empty.
macro_rules! list_last_entry__3 {
    ($ptr:expr) => {
        unsafe { list_entry__4!((*$ptr).prev) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__8 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__4!((*$pos).$member.next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__10 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__9!((*$pos).$member.next) }
    };
}

/// list_prev_entry - get the prev element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_prev_entry__3 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__4!((*$pos).$member.prev) }
    };
}

/// llist_entry - get the struct of this entry
/// @ptr:	the &struct llist_node pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the llist_node within the struct.
macro_rules! llist_entry {
    ($ptr:expr) => {
        container_of__47!($ptr)
    };
}

macro_rules! lockdep_assert_held {
    ($l:expr) => {
        __assume_ctx_lock__2(($l) as *const spinlock);
    };
}

/// max_t - return maximum of two values, using the specified type
/// @type: data type to use
/// @x: first value
/// @y: second value
macro_rules! max_t__5 {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once__8!($type, $x, $y)
    };
}

/// member_address_is_nonnull - check whether the member address is not NULL
/// @ptr:	the object pointer (struct type * that contains the llist_node)
/// @member:	the name of the llist_node within the struct.
///
/// This macro is conceptually the same as
/// 	&ptr->member != NULL
/// but it works around the fact that compilers can decide that taking a member
/// address is never a NULL pointer.
///
/// Real objects that start at a high address and have a member at NULL are
/// unlikely to exist, but such pointers may be returned e.g. by the
/// container_of() macro.
macro_rules! member_address_is_nonnull__2 {
    ($ptr:expr) => {
        (($ptr) as u64).wrapping_add(offsetof__16!()) != 0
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
macro_rules! min_t {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once!($type, $x, $y)
    };
}

/// min_t - return minimum of two values, using the specified type
/// @type: data type to use
/// @x: first value
/// @y: second value
macro_rules! min_t__2 {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once__2!($type, $x, $y)
    };
}

macro_rules! offsetof__33 {
    () => {
        core::mem::offset_of!(blkcg, all_blkcgs_node) as u64
    };
}

macro_rules! offsetof {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, bd_device) as u64
    };
}

macro_rules! offsetof__14 {
    () => {
        core::mem::offset_of!(blkcg_gq, blkcg_node) as u64
    };
}

macro_rules! offsetof__10 {
    () => {
        0u64
    };
}

macro_rules! offsetof__40 {
    () => {
        core::mem::offset_of!(blkcg_gq, q_node) as u64
    };
}

macro_rules! offsetof__4 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, callback_head) as u64
    };
}

macro_rules! offsetof__16 {
    () => {
        core::mem::offset_of!(blkg_iostat_set, lnode) as u64
    };
}

macro_rules! offsetof__51 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, blkcg_node) as u64
    };
}

macro_rules! offsetof__7 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, css) as u64
    };
}

macro_rules! offsetof__56 {
    () => {
        256u64
    };
}

macro_rules! offsetof__64 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, refcnt) as u64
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
macro_rules! printk {
    ($fmt:expr) => {
        printk_index_wrap__2!($fmt);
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
macro_rules! small_const_nbits {
    ($nbits:expr) => {
        (unsafe { __slate_intrinsic_f217c4720f04f6db($nbits) }) && ($nbits) <= 64
            && ($nbits) > 0
    };
}

macro_rules! spin_lock_irqsave {
    ($lock:expr, $flags:expr) => {
        raw_spin_lock_irqsave!(spinlock_check($lock), $flags);
        __release!(spinlock_check($lock));
        __acquire!($lock);
    };
}

macro_rules! static_branch_likely {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = !arch_static_branch__const1(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                1i32 != 0i32,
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

macro_rules! trace_set_current_state__2 {
    ($state_value:expr) => {
        if tracepoint_enabled__2!() != 0 {
            unsafe { __trace_set_current_state($state_value) };
        }
    };
}

macro_rules! tracepoint_enabled__2 {
    () => {
        unsafe {
            static_branch_unlikely__2!(
                core::ptr::addr_of_mut!(__tracepoint_sched_set_state_tp.key)
            )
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
    static mut __per_cpu_offset: [u64; 64];
    static mut this_cpu_off: u64;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static kmsg_fops: file_operations;
    static mut __SCK__might_resched: static_call_key;
    static mut __cpu_possible_mask: cpumask;
    static cpuinfo_op: seq_operations;
    static mut __preempt_count: u64;
    static mut __SCK__preempt_schedule: static_call_key;
    static mut cpu_number: i32;
    static mut __tracepoint_sched_set_state_tp: tracepoint;
    static mut __SCK__cond_resched: static_call_key;
    static mut RCU: *const __ctx_lock_RCU;
    static mut system_percpu_wq: *mut workqueue_struct;
    static mut radix_tree_preloads: radix_tree_preload;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static param_ops_bool: kernel_param_ops;
    static disk_type: device_type;
    static block_class: class;
    static _ctype: [u8; 0];
    static mut kstat: kernel_stat;
    static mut io_cgrp_subsys_on_dfl_key: static_key_true;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_0();
    fn _printk(arg0: *const u8, ...) -> i32;
    fn ____wrong_branch_error() -> bool;
    fn __xchg_wrong_size();
    fn __cmpxchg_wrong_size();
    fn __xadd_wrong_size();
    fn _find_next_bit(arg0: *const u64, arg1: u64, arg2: u64) -> u64;
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn skip_spaces(arg0: *const u8) -> *mut u8;
    fn sscanf(arg0: *const u8, arg1: *const u8, ...) -> i32;
    fn __cond_resched() -> i32;
    fn __SCT__might_resched() -> i32;
    fn __compiletime_assert_14();
    fn __compiletime_assert_15();
    fn __compiletime_assert_16();
    fn __compiletime_assert_19();
    fn __compiletime_assert_28();
    fn __compiletime_assert_29();
    fn __compiletime_assert_30();
    fn __compiletime_assert_64();
    fn lockdep_is_held(arg0: *const ()) -> i32;
    fn _raw_spin_lock(arg0: *mut raw_spinlock);
    fn _raw_spin_lock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_lock_irqsave(arg0: *mut raw_spinlock) -> u64;
    fn _raw_spin_unlock(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irqrestore(arg0: *mut raw_spinlock, arg1: u64);
    fn schedule();
    fn io_schedule_prepare() -> i32;
    fn io_schedule_finish(arg0: i32);
    fn __trace_set_current_state(arg0: i32);
    fn kick_process(arg0: *mut task_struct);
    fn __SCT__cond_resched() -> i32;
    fn pcpu_alloc_noprof(arg0: u64, arg1: u64, arg2: bool, arg3: u32) -> *mut ();
    fn free_percpu(arg0: *mut ());
    fn call_rcu(
        arg0: *mut callback_head,
        arg1: Option<unsafe extern "C" fn(*mut callback_head)>,
    );
    fn __rcu_read_lock();
    fn __rcu_read_unlock();
    fn rcu_is_watching() -> bool;
    fn prepare_to_wait_event(
        arg0: *mut wait_queue_head,
        arg1: *mut wait_queue_entry,
        arg2: i32,
    ) -> i64;
    fn finish_wait(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn mutex_init_generic(arg0: *mut mutex);
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_unlock(arg0: *mut mutex);
    fn refcount_warn_saturate(arg0: *mut refcount_struct, arg1: u32);
    fn ktime_get() -> i64;
    fn queue_work_on(
        arg0: i32,
        arg1: *mut workqueue_struct,
        arg2: *mut work_struct,
    ) -> bool;
    fn radix_tree_insert(arg0: *mut xarray, arg1: u64, arg2: *mut ()) -> i32;
    fn radix_tree_lookup(arg0: *const xarray, arg1: u64) -> *mut ();
    fn radix_tree_delete(arg0: *mut xarray, arg1: u64) -> *mut ();
    fn radix_tree_preload(arg0: u32) -> i32;
    fn __compiletime_assert_235();
    fn __compiletime_assert_260();
    fn __compiletime_assert_261();
    fn __compiletime_assert_262();
    fn __compiletime_assert_263();
    fn __compiletime_assert_264();
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn schedule_hrtimeout(arg0: *mut i64, arg1: u32) -> i32;
    fn __compiletime_assert_365();
    fn init_wait_var_entry(arg0: *mut wait_bit_queue_entry, arg1: *mut (), arg2: i32);
    fn wake_up_var(arg0: *mut ());
    fn __var_waitqueue(arg0: *mut ()) -> *mut wait_queue_head;
    fn __compiletime_assert_386();
    fn percpu_ref_init(
        arg0: *mut percpu_ref,
        arg1: Option<unsafe extern "C" fn(*mut percpu_ref)>,
        arg2: u32,
        arg3: u32,
    ) -> i32;
    fn percpu_ref_exit(arg0: *mut percpu_ref);
    fn percpu_ref_kill_and_confirm(
        arg0: *mut percpu_ref,
        arg1: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    );
    fn __compiletime_assert_387();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_392();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_node_noprof(arg0: u64, arg1: u32, arg2: i32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_cache_node_noprof(
        arg0: *mut kmem_cache,
        arg1: u32,
        arg2: i32,
        arg3: u64,
    ) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_large_node_noprof(arg0: u64, arg1: u32, arg2: i32) -> *mut ();
    fn class_dev_iter_init(
        arg0: *mut class_dev_iter,
        arg1: *const class,
        arg2: *const device,
        arg3: *const device_type,
    );
    fn class_dev_iter_next(arg0: *mut class_dev_iter) -> *mut device;
    fn class_dev_iter_exit(arg0: *mut class_dev_iter);
    fn get_device(arg0: *mut device) -> *mut device;
    fn put_disk(arg0: *mut gendisk);
    fn blk_get_queue(arg0: *mut request_queue) -> bool;
    fn blk_put_queue(arg0: *mut request_queue);
    fn disk_live(arg0: *mut gendisk) -> bool;
    fn bdi_dev_name(arg0: *mut backing_dev_info) -> *const u8;
    fn msleep(arg0: u32);
    fn seq_write(arg0: *mut seq_file, arg1: *const (), arg2: u64) -> i32;
    fn seq_printf(arg0: *mut seq_file, arg1: *const u8, ...);
    fn seq_putc(arg0: *mut seq_file, arg1: u8);
    fn __seq_puts(arg0: *mut seq_file, arg1: *const u8);
    #[link_name = "strlen"]
    fn __builtin_strlen(arg0: *const u8) -> u64;
    fn kthread_blkcg() -> *mut cgroup_subsys_state;
    fn cgroup_add_dfl_cftypes(arg0: *mut cgroup_subsys, arg1: *mut cftype) -> i32;
    fn cgroup_add_legacy_cftypes(arg0: *mut cgroup_subsys, arg1: *mut cftype) -> i32;
    fn cgroup_add_cftypes(arg0: *mut cgroup_subsys, arg1: *mut cftype) -> i32;
    fn cgroup_rm_cftypes(arg0: *mut cftype) -> i32;
    fn __compiletime_assert_608();
    fn of_css(arg0: *mut kernfs_open_file) -> *mut cgroup_subsys_state;
    fn __css_rstat_updated(arg0: *mut cgroup_subsys_state, arg1: i32);
    fn css_rstat_flush(arg0: *mut cgroup_subsys_state);
    fn blk_mq_freeze_queue_nomemsave(arg0: *mut request_queue);
    fn blk_mq_unfreeze_queue_nomemrestore(arg0: *mut request_queue);
    fn blkdev_get_no_open(arg0: u32, arg1: bool) -> *mut block_device;
    fn blkdev_put_no_open(arg0: *mut block_device);
    fn __compiletime_assert_650();
    fn __compiletime_assert_651();
    fn __compiletime_assert_653();
    fn __compiletime_assert_654();
    fn __compiletime_assert_665();
    fn __compiletime_assert_666();
    fn __compiletime_assert_667();
    fn __compiletime_assert_668();
    fn __compiletime_assert_670();
    fn __compiletime_assert_671();
    fn __compiletime_assert_672();
    fn __compiletime_assert_673();
    fn __compiletime_assert_675();
    fn __compiletime_assert_677();
    fn __compiletime_assert_691();
    fn __compiletime_assert_696();
    fn __compiletime_assert_698();
    fn __compiletime_assert_701();
    fn __compiletime_assert_720();
    fn __compiletime_assert_726();
    fn __compiletime_assert_727();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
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
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct cacheline_padding {
    x: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

#[inline(always)]
fn __must_check_overflow(overflow: bool) -> bool {
    unlikely__2!(overflow) != 0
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

#[inline(always)]
fn __assume_ctx_lock__1(var: &raw_spinlock) {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct range {
    start: u64,
    end: u64,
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

// const_*() definitions provide good compile-time optimizations when
// the passed arguments can be resolved at compile time.
#[inline(always)]
fn const_test_bit(nr: u64, addr: *const u64) -> bool {
    let p: *const u64 = (addr as *const u64).wrapping_offset(BIT_WORD!(nr) as isize);
    let mask: u64 = BIT_MASK!(nr);
    let val: u64 = unsafe { *p };
    val & mask != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_jump_label_h_95 {
    r#type: u64,
    entries: *mut jump_entry,
    next: *mut static_key_mod,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_mod {}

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
struct __SlateRecord_find_h_67 {}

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

// ffz - find first zero bit in word
// @word: The word to search
//
// Undefined if no zero exists, so code should check against ~0UL first.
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

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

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
fn test_and_set_bit(nr: i64, addr: *mut u64) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_and_set_bit(nr, addr)
}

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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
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
struct mutex_waiter {}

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
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {}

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
    __slate_bits_0: __slate_bits::__SlateBits116U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key {
    enabled: __SlateRecord_types_h_188,
    __slate_anon_1: __SlateRecord_jump_label_h_95,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

#[inline(always)]
fn arch_static_branch__const1(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0} + {1} + 2 - . \n\t.popsection \n\t",
            sym io_cgrp_subsys_on_dfl_key,
            const 1u8,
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
    __slate_bits_0: __slate_bits::__SlateBits123U0,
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
        __WRITE_ONCE__2!((*v).counter, i);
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

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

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
fn arch_atomic_xchg(v: *mut __SlateRecord_types_h_188, new: i32) -> i32 {
    let mut __v0: i32;
    let mut __ret: i32 = new;
    match (const { core::mem::size_of::<i32>() }) as u64 {
        1 => {
            unsafe {
                core::arch::asm!(
                    "xchgb {0:l}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        2 => {
            unsafe {
                core::arch::asm!(
                    "xchgw {0:x}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        4 => {
            unsafe {
                core::arch::asm!(
                    "xchgl {0:e}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        8 => {
            unsafe {
                core::arch::asm!(
                    "xchgq {0:r}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        _ => {
            unsafe { __xchg_wrong_size() };
        }
    }
    __v0 = __ret;
    __v0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

#[inline(always)]
fn arch_atomic64_read(v: *const __SlateRecord_types_h_195) -> i64 {
    unsafe { __READ_ONCE__2!((*v).counter) }
}

#[inline(always)]
fn arch_atomic64_set(v: *mut __SlateRecord_types_h_195, i: i64) {
    unsafe {
        __WRITE_ONCE__7!((*v).counter, i);
    }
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
fn arch_atomic64_sub(i: i64, v: *mut __SlateRecord_types_h_195) {
    unsafe {
        core::arch::asm!(
            "lock subq {1:r}, ({0:r})\n# {2}",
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
fn raw_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    arch_atomic_set(v, i);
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
fn raw_atomic_fetch_add_relaxed(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_fetch_add(i, v)
}

#[inline(always)]
fn raw_atomic_fetch_sub_release(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_fetch_sub!(i, v)
}

#[inline(always)]
fn raw_atomic_dec(v: *mut __SlateRecord_types_h_188) {
    arch_atomic_dec(v);
}

#[inline(always)]
fn raw_atomic_xchg(v: *mut __SlateRecord_types_h_188, new: i32) -> i32 {
    arch_atomic_xchg(v, new)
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
fn raw_atomic64_add(i: i64, v: *mut __SlateRecord_types_h_195) {
    arch_atomic64_add(i, v);
}

#[inline(always)]
fn raw_atomic64_sub(i: i64, v: *mut __SlateRecord_types_h_195) {
    arch_atomic64_sub(i, v);
}

#[inline(always)]
fn raw_atomic64_try_cmpxchg(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    arch_atomic64_try_cmpxchg(v, old, new)
}

#[inline(always)]
fn raw_atomic64_sub_and_test(i: i64, v: *mut __SlateRecord_types_h_195) -> bool {
    arch_atomic64_sub_and_test(i, v)
}

#[inline(always)]
fn raw_atomic64_fetch_add_unless(
    v: *mut __SlateRecord_types_h_195,
    a: i64,
    u: i64,
) -> i64 {
    let mut c: i64 = raw_atomic64_read(v as *const __SlateRecord_types_h_195);
    while !(unlikely__2!(c == u) != 0) {
        if raw_atomic64_try_cmpxchg(v, core::ptr::addr_of_mut!(c), c.wrapping_add(a)) {
            break;
        }
    }
    c
}

#[inline(always)]
fn raw_atomic64_add_unless(v: *mut __SlateRecord_types_h_195, a: i64, u: i64) -> bool {
    raw_atomic64_fetch_add_unless(v, a, u) != u
}

#[inline(always)]
fn raw_atomic64_inc_not_zero(v: *mut __SlateRecord_types_h_195) -> bool {
    raw_atomic64_add_unless(v, 1i64, 0i64)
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
fn raw_atomic_long_add_unless(
    v: *mut __SlateRecord_types_h_195,
    a: i64,
    u: i64,
) -> bool {
    raw_atomic64_add_unless(v, a, u)
}

#[inline(always)]
fn raw_atomic_long_inc_not_zero(v: *mut __SlateRecord_types_h_195) -> bool {
    raw_atomic64_inc_not_zero(v)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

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
fn atomic_fetch_add_relaxed(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_fetch_add_relaxed(i, v)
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
fn atomic_fetch_sub_release(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    kcsan_release!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_fetch_sub_release(i, v)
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
fn atomic_dec(v: *mut __SlateRecord_types_h_188) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_dec(v);
}

#[inline(always)]
fn atomic_xchg(v: *mut __SlateRecord_types_h_188, new: i32) -> i32 {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_xchg(v, new)
}

#[inline(always)]
fn atomic64_read(v: *const __SlateRecord_types_h_195) -> i64 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic64_read(v)
}

#[inline(always)]
fn atomic64_set(v: *mut __SlateRecord_types_h_195, i: i64) {
    instrument_atomic_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic64_set(v, i);
}

#[inline(always)]
fn atomic64_add(i: i64, v: *mut __SlateRecord_types_h_195) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic64_add(i, v);
}

#[inline(always)]
fn atomic64_sub(i: i64, v: *mut __SlateRecord_types_h_195) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic64_sub(i, v);
}

#[inline(always)]
fn atomic64_try_cmpxchg(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    instrument_read_write(old as *const (), core::mem::size_of::<i64>() as u64);
    raw_atomic64_try_cmpxchg(v, old, new)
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

#[inline(always)]
fn atomic_long_add_unless(v: *mut __SlateRecord_types_h_195, a: i64, u: i64) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_add_unless(v, a, u)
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct audit_context {}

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
struct io_uring_task {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mempolicy {}

#[repr(C)]
#[derive(Clone, Copy)]
struct nameidata {}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__might_resched_13: *mut () = core::ptr::addr_of_mut!(__SCK__might_resched)
    as *mut ();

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

fn __might_resched(file: *const u8, line: i32, offsets: u32) {}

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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct rq_flags {}

fn list_is_head(list: *const list_head, head: *const list_head) -> i32 {
    (list == head) as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
}

// list_for_each	-	iterate over a list
// @pos:	the &struct list_head to use as a loop cursor.
// @head:	the head for your list.
// list_for_each_entry	-	iterate over list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
// list_for_each_entry_reverse - iterate backwards over list of given type.
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
fn hlist_unhashed(h: *const hlist_node) -> i32 {
    ::slate_support::opaque_is_null(unsafe { (*h).pprev }) as i32
}

fn hlist_empty(h: *const hlist_head) -> i32 {
    let mut __v0: *mut hlist_node;
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_28() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*h).first) as *const *mut hlist_node,
        )
    };
    ::slate_support::opaque_is_null(__v0) as i32
}

fn __hlist_del(n: *mut hlist_node) {
    let next: *mut hlist_node = unsafe { (*n).next };
    let pprev: *mut *mut hlist_node = unsafe { (*n).pprev };
    if !(__native_word__7!()
        || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_29() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__5!(*pprev, next);
    }
    if !::slate_support::opaque_is_null(next) {
        if !(__native_word__8!()
            || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_30() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__6!((*next).pprev, pprev);
        }
    }
}

// hlist_for_each_entry	- iterate over list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the hlist_node within the struct.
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
struct files_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_restriction {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct thread_info {
    flags: u64,
    syscall_work: u64,
    status: u32,
    cpu: u32,
}

// 32-bit address space on 64 bits
fn set_ti_thread_flag(ti: *mut thread_info, flag: i32) {
    set_bit(flag as i64, unsafe { core::ptr::addr_of_mut!((*ti).flags) });
}

fn test_and_set_ti_thread_flag(ti: *mut thread_info, flag: i32) -> i32 {
    test_and_set_bit(flag as i64, unsafe { core::ptr::addr_of_mut!((*ti).flags) }) as i32
}

fn test_ti_thread_flag(ti: *mut thread_info, flag: i32) -> i32 {
    unsafe { test_bit__3!(flag, core::ptr::addr_of_mut!((*ti).flags)) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_struct {}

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
struct optimistic_spin_queue {
    tail: __SlateRecord_types_h_188,
}

impl optimistic_spin_queue {
    const ZERO: Self = Self {
        tail: __SlateRecord_types_h_188::ZERO,
    };
}

#[inline(always)]
fn __acquire_ctx_lock__2(var: *const spinlock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__2(var: &spinlock) {}

#[inline(always)]
fn __release_ctx_lock__2(var: &spinlock) {}

#[inline(always)]
fn __release_shared_ctx_lock__2(var: &spinlock) {}

#[inline(always)]
fn __assume_ctx_lock__2(var: *const spinlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
}

#[inline(always)]
fn __acquire_ctx_lock__3(var: &rwlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
}

#[inline(always)]
fn __acquire_shared_ctx_lock__3(var: &rwlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwsem_waiter {}

#[inline(always)]
fn __release_ctx_lock__3(var: &rwlock) {}

#[inline(always)]
fn __release_shared_ctx_lock__3(var: &rwlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe {}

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

#[inline(always)]
fn __release_ctx_lock__4(var: &mutex) {}

#[inline(always)]
fn __release_shared_ctx_lock__4(var: &mutex) {}

#[inline(always)]
fn __assume_ctx_lock__4(var: &mutex) {}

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
struct uprobe_xol_ops {}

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
struct futex_mm_data {
    phash: futex_mm_phash,
    unlock: futex_unlock_cs_ranges,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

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

fn init_llist_head(list: *mut llist_head) {
    unsafe {
        (*list).first = core::ptr::null_mut::<llist_node>();
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ldt_struct {}

// llist_for_each_entry_safe - iterate over some deleted entries of lock-less list of given type
// 			       safe against removal of list entry
// @pos:	the type * to use as a loop cursor.
// @n:		another type * to use as temporary storage
// @node:	the first entry of deleted list entries.
// @member:	the name of the llist_node with the struct.
//
// In general, some entries of the lock-less list can be traversed
// safely only after being removed from list, so start with an entry
// instead of list head.
//
// If being used on entries deleted from lock-less list directly, the
// traverse order is from the newest to the oldest added entry.  If
// you want to traverse from the oldest to the newest, you must
// reverse the order by yourself before traversing.
fn llist_add_batch(
    new_first: *mut llist_node,
    new_last: *mut llist_node,
    head: *mut llist_head,
) -> bool {
    let mut __v0: *mut llist_node;
    if !(__native_word__17!()
        || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_64() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*head).first) as *const *mut llist_node,
        )
    };
    let mut first: *mut llist_node = __v0;
    loop {
        unsafe {
            (*new_last).next = first;
        }
        let mut __v2: i64;
        let __v3: *mut *mut llist_node = unsafe {
            core::ptr::addr_of_mut!((*head).first)
        };
        let __v4: *mut *mut llist_node = core::ptr::addr_of_mut!(first);
        kcsan_mb!();
        instrument_atomic_read_write(
            __v3 as *const (),
            core::mem::size_of::<*mut llist_node>() as u64,
        );
        instrument_read_write(
            __v4 as *const (),
            core::mem::size_of::<*mut llist_node>() as u64,
        );
        let mut __v5: i64;
        let mut __v6: bool = false;
        let __v7: *mut *mut llist_node = __v4;
        let mut __v8: *mut llist_node = unsafe { *__v7 };
        let __v9: *mut llist_node = new_first;
        match (const { core::mem::size_of::<*mut llist_node>() }) as u64 {
            1 => {
                let __v10: *mut u8 = __v3 as *mut u8;
                let __t0: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgb {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t0,
                        in(reg) __v10,
                        in(reg) __v9,
                        inlateout("ax") __v8 => __v8,
                        options(nostack, att_syntax),
                    );
                }
                __v6 = __t0 != 0;
            }
            2 => {
                let __v12: *mut u16 = __v3 as *mut u16;
                let __t1: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgw {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t1,
                        in(reg) __v12,
                        in(reg) __v9,
                        inlateout("ax") __v8 => __v8,
                        options(nostack, att_syntax),
                    );
                }
                __v6 = __t1 != 0;
            }
            4 => {
                let __v13: *mut u32 = __v3 as *mut u32;
                let __t2: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgl {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t2,
                        in(reg) __v13,
                        in(reg) __v9,
                        inlateout("ax") __v8 => __v8,
                        options(nostack, att_syntax),
                    );
                }
                __v6 = __t2 != 0;
            }
            8 => {
                let __v14: *mut u64 = __v3 as *mut u64;
                let __t3: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgq {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t3,
                        in(reg) __v14,
                        in(reg) __v9,
                        inlateout("ax") __v8 => __v8,
                        options(nostack, att_syntax),
                    );
                }
                __v6 = __t3 != 0;
            }
            _ => {
                unsafe { __cmpxchg_wrong_size() };
            }
        }
        if unlikely__2!(!__v6) != 0 {
            unsafe {
                *__v7 = __v8;
            }
        }
        __v5 = __v6 as i64;
        __v2 = __v5;
        if __v2 != 0 {
            break;
        }
    }
    ::slate_support::opaque_is_null(first)
}

fn llist_add(new: *mut llist_node, head: *mut llist_head) -> bool {
    llist_add_batch(new, new, head)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mem_cgroup {}

fn llist_del_all(head: *mut llist_head) -> *mut llist_node {
    let mut __v0: *mut llist_node;
    let __ai_ptr: *mut *mut llist_node = unsafe {
        core::ptr::addr_of_mut!((*head).first)
    };
    kcsan_mb!();
    instrument_atomic_read_write(
        __ai_ptr as *const (),
        core::mem::size_of::<*mut llist_node>() as u64,
    );
    let mut __v1: *mut llist_node;
    let mut __ret: *mut llist_node = core::ptr::null_mut::<llist_node>();
    match (const { core::mem::size_of::<*mut llist_node>() }) as u64 {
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
                    "xchgl {0:r}, ({1:r})",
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
    __v1 = __ret;
    __v0 = __v1;
    __v0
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
struct __call_single_node {
    llist: llist_node,
    __slate_anon_1: __SlateRecord_smp_types_h_60,
    src: u16,
    dst: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sysv_sem {
    undo_list: *mut sem_undo_list,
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
struct sysv_shm {
    shm_clist: list_head,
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
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_cputime {
    stime: u64,
    utime: u64,
    sum_exec_runtime: u64,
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
union __SlateRecord_xarray_h_1175 {
    private_list: list_head,
    callback_head: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_xarray_h_1180 {
    tags: [[u64; 1]; 3],
    marks: [[u64; 1]; 3],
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
union __SlateRecord_iocontext_h_83 {
    q_node: list_head,
    __rcu_icq_cache: *mut kmem_cache,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_iocontext_h_87 {
    ioc_node: hlist_node,
    __rcu_head: callback_head,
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
    __slate_bits_0: __slate_bits::__SlateBits221U0,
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
struct folio_queue {}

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
union __SlateRecord_uio_h_78 {
    nr_segs: u64,
    folioq_slot: u8,
    xarray_start: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sock {}

#[inline(always)]
fn __class_spinlock_irq_cleanup_ctx(_T: *mut *mut __SlateRecord_spinlock_h_620) {}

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
struct mnt_idmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq_event {
    __slate_anon_0: __SlateRecord_rseq_types_h_38,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct net {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq_ids {
    __slate_anon_0: __SlateRecord_rseq_types_h_74,
    node_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
struct seqcount {
    sequence: u32,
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
struct seqcount_spinlock {
    seqcount: seqcount,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
}

#[inline(always)]
fn __acquire_ctx_lock__5(var: &seqlock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__5(var: &seqlock) {}

#[inline(always)]
fn __release_ctx_lock__5(var: &seqlock) {}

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
struct tty_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uidgid_types_h_7 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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
    __slate_bits_0: __slate_bits::__SlateBits287U0,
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
    __slate_bits_0: __slate_bits::__SlateBits69U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits69U1,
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
    __slate_bits_2: __slate_bits::__SlateBits69U2,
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
fn set_tsk_thread_flag(tsk: *mut task_struct, flag: i32) {
    set_ti_thread_flag(task_thread_info!(tsk), flag);
}

fn test_and_set_tsk_thread_flag(tsk: *mut task_struct, flag: i32) -> i32 {
    test_and_set_ti_thread_flag(task_thread_info!(tsk), flag)
}

fn test_tsk_thread_flag(tsk: *mut task_struct, flag: i32) -> i32 {
    test_ti_thread_flag(task_thread_info!(tsk), flag)
}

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

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__cond_resched_88: *mut () = core::ptr::addr_of_mut!(__SCK__cond_resched)
    as *mut ();

#[repr(C)]
#[derive(Clone, Copy)]
struct xattr_handler {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fserror_event {}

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
struct codetag {
    flags: u32,
    lineno: u32,
    modname: *const u8,
    function: *const u8,
    filename: *const u8,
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

fn mem_alloc_profiling_enabled() -> bool {
    false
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
fn __acquire_ctx_lock__6(var: &__ctx_lock_RCU) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__6(var: *const __ctx_lock_RCU) {}

#[inline(always)]
fn __release_ctx_lock__6(var: &__ctx_lock_RCU) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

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

// Defined as a macro as it is a very low level header included from
// areas that don't even know about current.  This gives the rcu_read_lock()
// nesting depth, but makes sense only if CONFIG_PREEMPT_RCU -- in other
// types of kernel builds, the rcu_read_lock() nesting depth is unknowable.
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
        __acquire_shared!(RCU);
    }
    rcu_lock_acquire!();
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
}

fn rcu_read_unlock() {
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
    rcu_lock_release!(); // Keep acq info for rls diags.
    unsafe {
        __release_shared!(RCU);
    }
    unsafe { __rcu_read_unlock() };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hlist_nulls_node {
    next: *mut hlist_nulls_node,
    pprev: *mut *mut hlist_nulls_node,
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
struct fiemap_extent_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
}

fn __mutex_init(lock: *mut mutex, name: *const u8, key: *mut lock_class_key) {
    unsafe { mutex_init_generic(lock) };
}

fn refcount_set(r: *mut refcount_struct, n: i32) {
    atomic_set(unsafe { core::ptr::addr_of_mut!((*r).refs) }, n);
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

fn __refcount_add(i: i32, r: *mut refcount_struct, oldp: Option<&mut i32>) {
    let mut oldp = oldp;
    let old: i32 = atomic_fetch_add_relaxed(
        i,
        unsafe { core::ptr::addr_of_mut!((*r).refs) },
    );
    if let Some(oldp) = oldp.as_deref_mut() {
        *oldp = old;
    }
    if unlikely__2!(!(old != 0)) != 0 {
        unsafe { refcount_warn_saturate(r, REFCOUNT_ADD_UAF) };
    } else {
        if unlikely__2!(old < 0 || old.wrapping_add(i) < 0) != 0 {
            unsafe { refcount_warn_saturate(r, REFCOUNT_ADD_OVF) };
        }
    }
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

fn __refcount_inc(r: *mut refcount_struct, oldp: Option<&mut i32>) {
    let mut oldp = oldp;
    __refcount_add(1i32, r, oldp.as_deref_mut());
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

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
    if unlikely__2!(old <= 0 || old.wrapping_sub(i) < 0) != 0 {
        unsafe { refcount_warn_saturate(r, REFCOUNT_SUB_UAF) };
    }
    false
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

fn __refcount_dec_and_test(r: *mut refcount_struct, oldp: Option<&mut i32>) -> bool {
    let mut oldp = oldp;
    __refcount_sub_and_test(1i32, r, oldp.as_deref_mut())
}

fn refcount_dec_and_test(r: *mut refcount_struct) -> bool {
    __refcount_dec_and_test(r, None)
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
struct kref {
    refcount: refcount_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_cmd {}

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

#[inline(always)]
fn __release_ctx_lock__7(var: &rw_semaphore) {}

#[inline(always)]
fn __release_shared_ctx_lock__7(var: &rw_semaphore) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

#[inline(always)]
fn __assume_ctx_lock__7(var: &rw_semaphore) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
}

// Subtract a scalar nanosecod from a ktime_t variable
// res = kt - nsval:
// Map the ktime_t to timespec conversion to ns_to_timespec function
fn ktime_to_ns(kt: i64) -> i64 {
    kt
}

fn ktime_get_ns() -> u64 {
    ktime_to_ns(unsafe { ktime_get() }) as u64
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

fn queue_work(wq: *mut workqueue_struct, work: *mut work_struct) -> bool {
    unsafe { queue_work_on(WORK_CPU_UNBOUND as i32, wq, work) }
}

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

#[inline(always)]
fn __acquire_ctx_lock__8(var: &srcu_struct) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__8(var: &srcu_struct) {}

#[inline(always)]
fn __release_ctx_lock__8(var: &srcu_struct) {}

#[inline(always)]
fn __release_shared_ctx_lock__8(var: &srcu_struct) {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
}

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
struct module_param_attrs {}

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
struct return_consumer {
    cookie: u64,
    id: u64,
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
struct wake_irq {}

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
struct dev_pm_qos {}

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
    __slate_bits_0: __slate_bits::__SlateBits419U0,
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
struct subsys_private {}

#[inline(always)]
fn __acquire_ctx_lock__9(var: &local_lock) {}

#[inline(always)]
fn __acquire_shared_ctx_lock__9(var: &local_lock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
}

#[inline(always)]
fn __release_ctx_lock__9(var: *const local_lock) {}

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

#[inline(always)]
fn __release_shared_ctx_lock__9(var: &local_lock) {}

#[inline(always)]
fn __assume_ctx_lock__9(var: &local_lock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct local_lock {}

#[inline(always)]
fn __acquire_ctx_lock__10(var: &local_trylock) {}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_blk_types_h_239 {
    bi_cookie: u32,
    __bi_nr_segments: u32,
}

fn local_lock_release(l: *mut local_lock) {}

#[inline(always)]
fn __this_cpu_local_lock__1(base: *mut local_lock) -> *mut local_lock {
    let mut __v0: *mut local_lock;
    __verify_pcpu_ptr__19!();
    let mut __v1: *mut local_lock;
    let mut __v2: u64;
    let mut pfo_val__: u64 = 0;
    unsafe {
        core::arch::asm!(
            "movq %gs:{1}(%rip), {0:r}",
            lateout(reg) pfo_val__,
            sym this_cpu_off,
            options(pure, readonly, nostack, att_syntax),
        );
    }
    __v2 = (pfo_val__ as u64) as u64;
    let mut tcp_ptr__: u64 = __v2;
    tcp_ptr__ = tcp_ptr__.wrapping_add(base as u64);
    __v1 = tcp_ptr__ as *mut local_lock;
    __v0 = __v1;
    __v0
}

#[inline(always)]
fn __this_cpu_local_lock__2(base: *mut local_trylock) -> *mut local_trylock {
    let mut __v0: *mut local_trylock;
    __verify_pcpu_ptr__20!();
    let mut __v1: *mut local_trylock;
    let mut __v2: u64;
    let mut pfo_val__: u64 = 0;
    unsafe {
        core::arch::asm!(
            "movq %gs:{1}(%rip), {0:r}",
            lateout(reg) pfo_val__,
            sym this_cpu_off,
            options(pure, readonly, nostack, att_syntax),
        );
    }
    __v2 = (pfo_val__ as u64) as u64;
    let mut tcp_ptr__: u64 = __v2;
    tcp_ptr__ = tcp_ptr__.wrapping_add(base as u64);
    __v1 = tcp_ptr__ as *mut local_trylock;
    __v0 = __v1;
    __v0
}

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
struct bio_alloc_cache {}

fn memalloc_noio_save() -> u32 {
    memalloc_flags_save(PF_MEMALLOC_NOIO as u32)
}

fn memalloc_noio_restore(flags: u32) {
    memalloc_flags_restore(flags);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xarray {
    xa_lock: spinlock,
    xa_flags: u32,
    xa_head: *mut (),
}

fn xa_init_flags(xa: *mut xarray, flags: u32) {
    let mut __slate_compound_0: spinlock = unsafe { core::mem::zeroed() };
    spinlock_check(unsafe { core::ptr::addr_of_mut!((*xa).xa_lock) });
    unsafe {
        *core::ptr::addr_of_mut!((*xa).xa_lock) = *{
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
        (*xa).xa_flags = flags;
        (*xa).xa_head = core::ptr::null_mut::<()>();
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct elevator_queue {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_trace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct xa_node {
    shift: u8,
    offset: u8,
    count: u8,
    nr_values: u8,
    parent: *mut xa_node,
    array: *mut xarray,
    __slate_anon_6: __SlateRecord_xarray_h_1175,
    slots: [*mut (); 64],
    __slate_anon_8: __SlateRecord_xarray_h_1180,
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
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
struct radix_tree_preload {
    lock: local_lock,
    nr: u32,
    nodes: *mut xa_node,
}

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
fn radix_tree_preload_end() {
    __release__2!(
        __this_cpu_local_lock__1(
            unsafe { core::ptr::addr_of_mut!(radix_tree_preloads.lock) },
        )
    );
    let mut __tl: *mut local_trylock = core::ptr::null_mut();
    let mut __l: *mut local_lock = core::ptr::null_mut();
    __l = __this_cpu_local_lock__1(
        unsafe { core::ptr::addr_of_mut!(radix_tree_preloads.lock) },
    );
    __tl = __l as *mut local_trylock;
    local_lock_release(__l);
    0i32;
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
struct timer_rand_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_device_info {}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_218: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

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
struct blk_mq_ctx {}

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
struct rhash_head {
    next: *mut rhash_head,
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
struct cgroup_taskset {}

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

#[inline(always)]
fn __assume_ctx_lock__11(var: &__context_bitlock) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __context_bitlock {}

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
fn hlist_del_init_rcu(n: *mut hlist_node) {
    if hlist_unhashed(n as *const hlist_node) == 0 {
        __hlist_del(n);
        if !(__native_word__8!()
            || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_235() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__13!((*n).pprev);
        }
    }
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
fn hlist_add_head_rcu(n: *mut hlist_node, h: *mut hlist_head) {
    let first: *mut hlist_node = unsafe { (*h).first };
    unsafe {
        (*n).next = first;
    }
    if !(__native_word__8!()
        || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_260() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__6!((*n).pprev, core::ptr::addr_of_mut!((*h).first));
    }
    disable_context_analysis!();
    let _r_a_p__v: u64 = n as u64;
    if false && _r_a_p__v == 0 {
        if !(__native_word__7!()
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_261() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__5!(
                *core::ptr::addr_of_mut!((*h).first),
                _r_a_p__v as *mut hlist_node
            );
        }
    } else {
        kcsan_release!();
        if !__native_word__7!() {
            unsafe { __compiletime_assert_262() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if !(__native_word__7!()
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_263() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__5!(
                *core::ptr::addr_of_mut!((*h).first),
                RCU_INITIALIZER!(_r_a_p__v as *mut hlist_node)
            );
        }
    }
    if !::slate_support::opaque_is_null(first) {
        if !(__native_word__8!()
            || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_264() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__6!((*first).pprev, core::ptr::addr_of_mut!((*n).next));
        }
    }
}

// hlist_for_each_entry_rcu - iterate over rcu list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the hlist_node within the struct.
// @cond:	optional lockdep expression if called from non-RCU protection.
//
// This list-traversal primitive may safely run concurrently with
// the _rcu list-mutation primitives such as hlist_add_head_rcu()
// as long as the traversal is guarded by rcu_read_lock().
fn sigismember(set: *mut __SlateRecord_signal_h_23, _sig: i32) -> i32 {
    let sig: u64 = _sig.wrapping_sub(1) as u64;
    if _NSIG_WORDS == 1 {
        return (1
            & (unsafe { *(*set).sig.as_mut_ptr().wrapping_offset(0 as isize) }) >> sig)
            as i32;
    } else {
        return (1
            & (unsafe {
                *(*set).sig
                    .as_mut_ptr()
                    .wrapping_offset((sig / (_NSIG_BPW as u64)) as isize)
            }) >> sig % (_NSIG_BPW as u64)) as i32;
    }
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
union __SlateRecord_blk_cgroup_h_80 {
    async_bio_work: work_struct,
    free_work: work_struct,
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
struct __SlateRecord_blk_cgroup_c_2262 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_blk_cgroup_c_2262_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_blk_cgroup_c_2262_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_blk_cgroup_c_2262_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_blk_cgroup_c_2262_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_blk_cgroup_c_2262_6 {}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOWARN_BIT: u32 = 13;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const REFCOUNT_ADD_OVF: u32 = 1;

const REFCOUNT_ADD_UAF: u32 = 2;

const REFCOUNT_SUB_UAF: u32 = 3;

const WORK_OFFQ_POOL_SHIFT: u32 = 21;

const WORK_OFFQ_POOL_BITS: u32 = 31;

const WORK_CPU_UNBOUND: u32 = 64;

const HRTIMER_MODE_ABS: u32 = 0;

const __PERCPU_REF_DEAD: u32 = 2;

const __PERCPU_REF_ATOMIC_DEAD: u32 = 3;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const BIO_CGROUP_ACCT: u32 = 7;

const REQ_OP_DISCARD: u32 = 3;

const REQ_OP_DRV_IN: u32 = 34;

const REQ_OP_DRV_OUT: u32 = 35;

const STAT_READ: u32 = 0;

const STAT_WRITE: u32 = 1;

const STAT_DISCARD: u32 = 2;

const QUEUE_FLAG_DYING: u32 = 0;

const io_cgrp_id: u32 = 3;

const CSS_NO_REF: u32 = 1;

const BLKG_IOSTAT_READ: u32 = 0;

const BLKG_IOSTAT_WRITE: u32 = 1;

const BLKG_IOSTAT_DISCARD: u32 = 2;

const BLKG_IOSTAT_NR: u32 = 3;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits287U0 {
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
    pub struct __SlateBits574U0 {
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
    pub struct __SlateBits605U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits791U0 {
        #[bits(1)]
        pub flush_pending_idx: u32,
        #[bits(1)]
        pub flush_running_idx: u32,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits729U0 {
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
    pub struct __SlateBits726U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits729U1 {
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
    pub struct __SlateBits729U2 {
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
    pub struct __SlateBits729U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits675U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits844U0 {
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
    pub struct __SlateBits123U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits419U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits69U0 {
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
    pub struct __SlateBits69U1 {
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
    pub struct __SlateBits290U0 {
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
    pub struct __SlateBits69U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits116U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits124U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits221U0 {
        #[bits(1)]
        pub faultable: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits123U0 {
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

impl __slate_bits::__SlateBits116U0 {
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
    __slate_bits_0: __slate_bits::__SlateBits290U0,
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
fn restart_syscall() -> i32 {
    set_tsk_thread_flag(get_current(), TIF_SIGPENDING);
    ERESTARTNOINTR.wrapping_neg()
}

fn task_sigpending(p: *mut task_struct) -> i32 {
    unlikely!(test_tsk_thread_flag(p, TIF_SIGPENDING)) as i32
}

fn __fatal_signal_pending(p: *mut task_struct) -> i32 {
    unlikely!(
        sigismember(unsafe { core::ptr::addr_of_mut!((*p).pending.signal) }, SIGKILL)
    ) as i32
}

fn fatal_signal_pending(p: *mut task_struct) -> i32 {
    (task_sigpending(p) != 0 && __fatal_signal_pending(p) != 0) as i32
}

fn task_rlimit(task: *const task_struct, limit: u32) -> u64 {
    let mut __v0: u64;
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_365() };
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

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_blkcg_root: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_blkcg_root_css: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_bio_blkcg_css: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_blkcg_print_blkgs: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___blkg_prfill_u64: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_blkg_conf_init: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_blkg_conf_open_bdev: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_blkg_conf_prep: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_blkg_conf_unprep: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_blkg_conf_close_bdev: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_io_cgrp_subsys: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_blkcg_activate_policy: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_blkcg_deactivate_policy: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_blkcg_policy_register: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_blkcg_policy_unregister: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_bio_associate_blkg_from_css: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_bio_associate_blkg: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {16} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_bio_clone_blkg_association: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous",
    sym blkcg_root,
    sym blkcg_root_css,
    sym bio_blkcg_css,
    sym blkcg_print_blkgs,
    sym __blkg_prfill_u64,
    sym blkg_conf_init,
    sym blkg_conf_open_bdev,
    sym blkg_conf_prep,
    sym blkg_conf_unprep,
    sym blkg_conf_close_bdev,
    sym io_cgrp_subsys,
    sym blkcg_activate_policy,
    sym blkcg_deactivate_policy,
    sym blkcg_policy_register,
    sym blkcg_policy_unregister,
    sym bio_associate_blkg_from_css,
    sym bio_associate_blkg,
    sym bio_clone_blkg_association,
    options(att_syntax),
);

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

impl wait_bit_key {
    const ZERO: Self = Self {
        flags: core::ptr::null_mut(),
        bit_nr: 0i32,
        timeout: 0u64,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_bit_queue_entry {
    key: wait_bit_key,
    wq_entry: wait_queue_entry,
}

impl wait_bit_queue_entry {
    const ZERO: Self = Self {
        key: wait_bit_key::ZERO,
        wq_entry: wait_queue_entry::ZERO,
    };
}

// explicit shadow
// wait_var_event - wait for a variable to be updated and notified
// @var: the address of variable being waited on
// @condition: the condition to wait for
//
// Wait for a @condition to be true, only re-checking when a wake up is
// received for the given @var (an arbitrary kernel address which need
// not be directly related to the given condition, but usually is).
//
// The process will wait on a waitqueue selected by hash from a shared
// pool.  It will only be woken on a wake_up for the given address.
//
// The condition should normally use smp_load_acquire() or a similarly
// ordered access to ensure that any changes to memory made before the
// condition became true will be visible after the wait completes.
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
struct vfsmount {
    mnt_root: *mut dentry,
    mnt_sb: *mut super_block,
    mnt_flags: i32,
    mnt_idmap: *mut mnt_idmap,
}

fn mnt_idmap(mnt: &vfsmount) -> *mut mnt_idmap {
    // Pairs with smp_store_release() in do_idmap_mount().
    let mut __v0: *mut mnt_idmap;
    if !(__native_word__5!()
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
    __slate_bits_0: __slate_bits::__SlateBits605U0,
    rcu: callback_head,
    r#ref: *mut percpu_ref,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct percpu_ref {
    percpu_count_ptr: u64,
    data: *mut percpu_ref_data,
}

fn percpu_ref_kill(r#ref: *mut percpu_ref) {
    unsafe { percpu_ref_kill_and_confirm(r#ref, None) };
}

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
    if unlikely!(percpu_ptr & ((__PERCPU_REF_ATOMIC_DEAD as i32) as u64)) != 0 {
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
        __verify_pcpu_ptr__2!();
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

fn percpu_ref_get(r#ref: *mut percpu_ref) {
    percpu_ref_get_many(r#ref, 1u64);
}

fn percpu_ref_tryget_many(r#ref: *mut percpu_ref, nr: u64) -> bool {
    let mut percpu_count: *mut u64 = core::ptr::null_mut();
    let mut ret: bool = false;
    rcu_read_lock();
    if __ref_is_percpu(r#ref, core::ptr::addr_of_mut!(percpu_count)) {
        __verify_pcpu_ptr__2!();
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
        ret = true;
    } else {
        ret = atomic_long_add_unless(
            unsafe { core::ptr::addr_of_mut!((*(*r#ref).data).count) },
            nr as i64,
            0i64,
        );
    }
    rcu_read_unlock();
    ret
}

fn percpu_ref_tryget(r#ref: *mut percpu_ref) -> bool {
    percpu_ref_tryget_many(r#ref, 1u64)
}

fn percpu_ref_tryget_live_rcu(r#ref: *mut percpu_ref) -> bool {
    let mut percpu_count: *mut u64 = core::ptr::null_mut();
    let mut ret: bool = false;
    let __ret_warn_on: i32 = (rcu_read_lock_held() == 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "388: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 388b - ., 3; .popsection\n# {0}",
                const 388i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_percpu_ref_tryget_live_rcu_0,
                sym __slate_asm_string_percpu_ref_tryget_live_rcu_1,
                const 281i32,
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
    (__ret_warn_on != 0) as i64;
    if likely!(__ref_is_percpu(r#ref, core::ptr::addr_of_mut!(percpu_count))) != 0 {
        __verify_pcpu_ptr__2!();
        match (const { core::mem::size_of::<u64>() }) as u64 {
            1 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = 1;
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
                        let pto_val__: u8 = ((1i32 as u64) & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = 1;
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
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = 1;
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
                        let pto_val__: u16 = ((1i32 as u64) & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = 1;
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
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = 1;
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
                        let pto_val__: u32 = ((1i32 as u64) & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = 1;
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
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: u64 = 0;
                    pao_tmp__ = 1;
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
                        let pto_val__: u64 = 1i32 as u64;
                        if false {
                            let mut pto_tmp__: u64 = 0;
                            pto_tmp__ = 1;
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
        ret = true;
    } else {
        if (unsafe { (*r#ref).percpu_count_ptr }) & (__PERCPU_REF_DEAD as u64) == 0 {
            ret = atomic_long_inc_not_zero(
                unsafe { core::ptr::addr_of_mut!((*(*r#ref).data).count) },
            );
        }
    }
    ret
}

fn percpu_ref_tryget_live(r#ref: *mut percpu_ref) -> bool {
    let mut ret: bool = false;
    rcu_read_lock();
    ret = percpu_ref_tryget_live_rcu(r#ref);
    rcu_read_unlock();
    ret
}

fn percpu_ref_put_many(r#ref: *mut percpu_ref, nr: u64) {
    let mut percpu_count: *mut u64 = core::ptr::null_mut();
    rcu_read_lock();
    if __ref_is_percpu(r#ref, core::ptr::addr_of_mut!(percpu_count)) {
        __verify_pcpu_ptr__2!();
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
        if unlikely__2!(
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
// All kzalloc aliases for kmalloc_(obj|objs|flex).
#[inline(always)]
fn _kmalloc_node_noprof(
    size: u64,
    flags: u32,
    node: i32,
    token: __SlateRecord_slab_h_532,
) -> *mut () {
    if (unsafe { __slate_intrinsic_f217c4720f04f6db(size) }) && size != 0 {
        let mut index: u32 = 0;
        if size > KMALLOC_MAX_CACHE_SIZE!() {
            return unsafe { __kmalloc_large_node_noprof(size, flags, node) };
        }
        index = kmalloc_index!(size);
        return unsafe {
            __kmalloc_cache_node_noprof(
                kmalloc_caches[kmalloc_type(flags, token) as usize][index as usize],
                flags,
                node,
                size,
            )
        };
    }
    unsafe { __kmalloc_node_noprof(PASS_KMALLOC_PARAMS!(size), flags, node) }
}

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
    __slate_bits_0: __slate_bits::__SlateBits675U0,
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
struct klist {
    k_lock: spinlock,
    k_list: list_head,
    get: Option<unsafe extern "C" fn(*mut klist_node)>,
    put: Option<unsafe extern "C" fn(*mut klist_node)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct klist_node {
    n_klist: *mut (),
    n_node: list_head,
    n_ref: kref,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct klist_iter {
    i_klist: *mut klist,
    i_cur: *mut klist_node,
}

impl klist_iter {
    const ZERO: Self = Self {
        i_klist: core::ptr::null_mut(),
        i_cur: core::ptr::null_mut(),
    };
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
    __slate_bits_0: __slate_bits::__SlateBits729U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits729U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits729U2,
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
    __slate_bits_3: __slate_bits::__SlateBits729U3,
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
struct class_dev_iter {
    ki: klist_iter,
    r#type: *const device_type,
    sp: *mut subsys_private,
}

impl class_dev_iter {
    const ZERO: Self = Self {
        ki: klist_iter::ZERO,
        r#type: core::ptr::null(),
        sp: core::ptr::null_mut(),
    };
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
    __slate_bits_0: __slate_bits::__SlateBits726U0,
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

fn op_is_write(op: u32) -> bool {
    op & (1i32 as u32) != 0
}

fn op_is_discard(op: u32) -> bool {
    op & REQ_OP_MASK!() == REQ_OP_DISCARD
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

fn bio_flagged(bio: *const bio, bit: u32) -> bool {
    (unsafe { (*bio).bi_flags as u32 }) & 1u32 << bit != 0
}

fn bio_set_flag(bio: *mut bio, bit: u32) {
    unsafe {
        (*bio).bi_flags = (((*bio).bi_flags as u32) | 1u32 << bit) as u16;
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

fn blk_op_is_passthrough(mut op: u32) -> bool {
    op &= REQ_OP_MASK!();
    op == REQ_OP_DRV_IN || op == REQ_OP_DRV_OUT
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

fn queue_is_mq(q: *mut request_queue) -> bool {
    !::slate_support::opaque_is_null(unsafe { (*q).mq_ops })
}

fn bdev_partno(bdev: *const block_device) -> u8 {
    (atomic_read(unsafe { core::ptr::addr_of!((*bdev).__bd_flags) }) & BD_PARTNO) as u8
}

fn bdev_get_queue(bdev: *mut block_device) -> *mut request_queue {
    return unsafe { (*bdev).bd_queue }; // this is never NULL
}

fn bdev_is_partition(bdev: *mut block_device) -> bool {
    (bdev_partno(bdev as *const block_device) as i32) != 0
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
    __slate_bits_0: __slate_bits::__SlateBits574U0,
    fbatch: folio_batch,
    index: u64,
    saved_err: i32,
}

fn wb_blkcg_offline(css: *mut cgroup_subsys_state) {}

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
struct __SlateRecord_local_h_10 {
    a: __SlateRecord_types_h_195,
}

fn u64_stats_init(syncp: *mut u64_stats_sync) {}

fn __u64_stats_update_begin(syncp: *mut u64_stats_sync) {}

fn __u64_stats_update_end(syncp: *mut u64_stats_sync) {}

fn __u64_stats_irqsave() -> u64 {
    0
}

fn __u64_stats_irqrestore(flags: u64) {}

fn __u64_stats_fetch_begin(syncp: *const u64_stats_sync) -> u32 {
    0
}

fn __u64_stats_fetch_retry(syncp: *const u64_stats_sync, start: u32) -> bool {
    false
}

fn u64_stats_update_begin_irqsave(syncp: *mut u64_stats_sync) -> u64 {
    let flags: u64 = __u64_stats_irqsave();
    __u64_stats_update_begin(syncp);
    flags
}

fn u64_stats_update_end_irqrestore(syncp: *mut u64_stats_sync, flags: u64) {
    __u64_stats_update_end(syncp);
    __u64_stats_irqrestore(flags);
}

fn u64_stats_fetch_begin(syncp: *const u64_stats_sync) -> u32 {
    __u64_stats_fetch_begin(syncp)
}

fn u64_stats_fetch_retry(syncp: *const u64_stats_sync, start: u32) -> bool {
    __u64_stats_fetch_retry(syncp, start)
}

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

impl cftype {
    const ZERO: Self = Self {
        name: [0u8; 64],
        private: 0u64,
        max_write_len: 0u64,
        flags: 0u32,
        file_offset: 0u32,
        ss: core::ptr::null_mut(),
        node: list_head::ZERO,
        kf_ops: core::ptr::null_mut(),
        open: None,
        release: None,
        read_u64: None,
        read_s64: None,
        seq_show: None,
        seq_start: None,
        seq_next: None,
        seq_stop: None,
        write_u64: None,
        write_s64: None,
        write: None,
        poll: None,
        lockdep_key: lock_class_key::ZERO,
    };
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
    __slate_bits_0: __slate_bits::__SlateBits844U0,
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

#[unsafe(no_mangle)]
static mut io_cgrp_subsys: cgroup_subsys = {
    let mut __t0: cgroup_subsys = unsafe { core::mem::zeroed() };
    __t0.css_alloc = Some(blkcg_css_alloc);
    __t0.css_online = Some(blkcg_css_online);
    __t0.css_offline = Some(blkcg_css_offline);
    __t0.css_free = Some(blkcg_css_free);
    __t0.css_rstat_flush = Some(blkcg_rstat_flush);
    __t0.exit = Some(blkcg_exit);
    __t0.legacy_name = c"blkio".as_ptr() as *const u8;
    __t0.dfl_cftypes = unsafe { core::ptr::addr_of_mut!(blkcg_files.0) as *mut cftype };
    __t0.legacy_cftypes = unsafe {
        core::ptr::addr_of_mut!(blkcg_legacy_files.0) as *mut cftype
    };
    __t0
};

fn css_tryget_online(css: *mut cgroup_subsys_state) -> bool {
    if (unsafe { (*css).flags }) & CSS_NO_REF == 0 {
        return percpu_ref_tryget_live(unsafe { core::ptr::addr_of_mut!((*css).refcnt) });
    }
    true
}

fn css_put(css: *mut cgroup_subsys_state) {
    if (unsafe { (*css).flags }) & CSS_NO_REF == 0 {
        percpu_ref_put(unsafe { core::ptr::addr_of_mut!((*css).refcnt) });
    }
}

// task_css_check - obtain css for (task, subsys) w/ extra access conds
// @task: the target task
// @subsys_id: the target subsystem ID
// @__c: extra condition expression to be passed to rcu_dereference_check()
//
// Return the cgroup_subsys_state for the (@task, @subsys_id) pair.  The
// synchronization rules are the same as task_css_set_check().
fn task_css(task: *mut task_struct, subsys_id: i32) -> *mut cgroup_subsys_state {
    let mut __v0: *mut css_set;
    let mut __v1: *mut css_set;
    if !(__native_word__22!()
        || ((const { core::mem::size_of::<*mut css_set>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_608() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*task).cgroups) as *const *mut css_set,
        )
    };
    let __UNIQUE_ID_rcu_607: *mut css_set = __v1;
    RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
    __v0 = __UNIQUE_ID_rcu_607;
    unsafe { *(*__v0).subsys.as_mut_ptr().wrapping_offset(subsys_id as isize) }
}

fn cgroup_parent(cgrp: *mut cgroup) -> *mut cgroup {
    let parent_css: *mut cgroup_subsys_state = unsafe { (*cgrp).self_.parent };
    if !::slate_support::opaque_is_null(parent_css) {
        return container_of__11!(parent_css, cgroup);
    }
    core::ptr::null_mut::<cgroup>()
}

fn seq_css(seq: *mut seq_file) -> *mut cgroup_subsys_state {
    unsafe { of_css((*seq).private as *mut kernfs_open_file) }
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

fn set_notify_resume(task: *mut task_struct) {
    if test_and_set_tsk_thread_flag(task, TIF_NOTIFY_RESUME) == 0 {
        unsafe { kick_process(task) };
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

fn psi_memstall_enter(flags: &u64) {}

fn psi_memstall_leave(flags: &u64) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct disk_stats {
    nsecs: [u64; 4],
    sectors: [u64; 4],
    ios: [u64; 4],
    merges: [u64; 4],
    io_ticks: u64,
    in_flight: [__SlateRecord_local_h_10; 2],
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

// flags that prevent us from merging requests:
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

fn blk_mq_freeze_queue(q: *mut request_queue) -> u32 {
    let memflags: u32 = memalloc_noio_save();
    unsafe { blk_mq_freeze_queue_nomemsave(q) };
    memflags
}

fn blk_mq_unfreeze_queue(q: *mut request_queue, memflags: u32) {
    unsafe { blk_mq_unfreeze_queue_nomemrestore(q) };
    memalloc_noio_restore(memflags);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_flush_queue {
    mq_flush_lock: spinlock,
    __slate_bits_0: __slate_bits::__SlateBits791U0,
    rq_status: u8,
    flush_pending_since: u64,
    flush_queue: [list_head; 2],
    flush_data_in_flight: u64,
    flush_rq: *mut request,
    callback_head: callback_head,
}

// Optimized request reference counting. Ideally we'd make timeouts be more
// clever, as that's the only reason we need references at all... But until
// this happens, this is faster than using refcount_t. Also see:
//
// abc54d634334 ("io_uring: switch to atomic_t for io_kiocb reference count")
fn blk_time_get_ns() -> u64 {
    let plug: *mut blk_plug = unsafe { (*get_current()).plug };
    let mut now: u64 = 0;
    if ::slate_support::opaque_is_null(plug) || !in_task!() {
        return ktime_get_ns();
    }
    // 0 could very well be a valid time, but rather than flag "this is
    // a valid timestamp" separately, just accept that we'll do an extra
    // ktime_get_ns() if we just happen to get 0 as the current time.
    //
    // cur_ktime can be zeroed by pre-emption the moment PF_BLOCK_TS is set.
    let mut __v0: u64;
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_650() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*plug).cur_ktime) as *const u64,
        )
    };
    now = __v0;
    if now == 0 {
        now = ktime_get_ns();
        if !(__native_word__2!()
            || ((const { core::mem::size_of::<u64>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_651() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__3!((*plug).cur_ktime, now);
        }
        // Ensure PF_BLOCK_TS is set after cur_ktime.
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        let __v1: *mut task_struct = get_current();
        unsafe {
            (*__v1).flags |= PF_BLOCK_TS as u32;
        }
    }
    now
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkg_iostat {
    bytes: [u64; 3],
    ios: [u64; 3],
}

impl blkg_iostat {
    const ZERO: Self = Self {
        bytes: [0u64; 3],
        ios: [0u64; 3],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkg_iostat_set {
    sync: u64_stats_sync,
    blkg: *mut blkcg_gq,
    lnode: llist_node,
    lqueued: i32,
    cur: blkg_iostat,
    last: blkg_iostat,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkcg_gq {
    q: *mut request_queue,
    q_node: list_head,
    blkcg_node: hlist_node,
    blkcg: *mut blkcg,
    parent: *mut blkcg_gq,
    refcnt: percpu_ref,
    online: bool,
    iostat_cpu: *mut blkg_iostat_set,
    iostat: blkg_iostat_set,
    pd: [*mut blkg_policy_data; 6],
    __slate_anon_10: __SlateRecord_blk_cgroup_h_80,
    use_delay: __SlateRecord_types_h_188,
    delay_nsec: __SlateRecord_types_h_195,
    delay_start: __SlateRecord_types_h_195,
    last_delay: u64,
    last_use: i32,
    callback_head: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkcg {
    css: cgroup_subsys_state,
    lock: spinlock,
    online_pin: refcount_struct,
    congestion_count: __SlateRecord_types_h_188,
    blkg_tree: xarray,
    blkg_hint: *mut blkcg_gq,
    blkg_list: hlist_head,
    cpd: [*mut blkcg_policy_data; 6],
    all_blkcgs_node: list_head,
    lhead: *mut llist_head,
}

fn css_to_blkcg(css: *mut cgroup_subsys_state) -> *mut blkcg {
    let __v0: *mut blkcg = if !::slate_support::opaque_is_null(css) {
        container_of__7!(css, blkcg)
    } else {
        core::ptr::null_mut::<blkcg>()
    };
    __v0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkg_policy_data {
    blkg: *mut blkcg_gq,
    plid: i32,
    online: bool,
    callback_head: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkcg_policy_data {
    blkcg: *mut blkcg,
    plid: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkcg_policy {
    plid: i32,
    dfl_cftypes: *mut cftype,
    legacy_cftypes: *mut cftype,
    cpd_alloc_fn: Option<unsafe extern "C" fn(u32) -> *mut blkcg_policy_data>,
    cpd_free_fn: Option<unsafe extern "C" fn(*mut blkcg_policy_data)>,
    pd_alloc_fn: Option<unsafe extern "C" fn(*mut gendisk, *mut blkcg, u32) -> *mut blkg_policy_data>,
    pd_init_fn: Option<unsafe extern "C" fn(*mut blkg_policy_data)>,
    pd_online_fn: Option<unsafe extern "C" fn(*mut blkg_policy_data)>,
    pd_offline_fn: Option<unsafe extern "C" fn(*mut blkg_policy_data)>,
    pd_free_fn: Option<unsafe extern "C" fn(*mut blkg_policy_data)>,
    pd_reset_stats_fn: Option<unsafe extern "C" fn(*mut blkg_policy_data)>,
    pd_stat_fn: Option<unsafe extern "C" fn(*mut blkg_policy_data, *mut seq_file)>,
}

#[unsafe(no_mangle)]
static mut blkcg_root: blkcg = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
extern "C" fn blkcg_init_disk(disk: *mut gendisk) -> i32 {
    let q: *mut request_queue = unsafe { (*disk).queue };
    let mut new_blkg: *mut blkcg_gq = core::ptr::null_mut();
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    let mut preloaded: bool = false;
    // If the queue is shared across disk rebind (e.g., SCSI), the
    // previous disk's blkcg state is cleaned up asynchronously via
    // disk_release() -> blkcg_exit_disk(). Wait for that cleanup to
    // finish (indicated by root_blkg becoming NULL) before setting up
    // new blkcg state. Otherwise, we may overwrite q->root_blkg while
    // the old one is still alive, and radix_tree_insert() in
    // blkg_create() will fail with -EEXIST because the old entries
    // still occupy the same queue id slot in blkcg->blkg_tree.
    might_sleep!();
    let mut __v0: *mut blkcg_gq;
    if !(((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
        == ((const { core::mem::size_of::<u8>() }) as u64)
        || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
            == ((const { core::mem::size_of::<i16>() }) as u64)
        || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
            == ((const { core::mem::size_of::<i32>() }) as u64)
        || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)
        || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_696() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*q).root_blkg) as *const *mut blkcg_gq,
        )
    };
    if !::slate_support::opaque_is_null(__v0) {
        let __wq_head: *mut wait_queue_head = unsafe {
            __var_waitqueue(core::ptr::addr_of_mut!((*q).root_blkg) as *mut ())
        };
        let mut __wbq_entry: wait_bit_queue_entry = wait_bit_queue_entry::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(__wbq_entry) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize)
            };
        }
        let mut __ret: i64 = 0;
        unsafe {
            init_wait_var_entry(
                core::ptr::addr_of_mut!(__wbq_entry),
                core::ptr::addr_of_mut!((*q).root_blkg) as *mut (),
                false as i32,
            )
        };
        '__slate_break_1: {
            loop {
                let __int: i64 = unsafe {
                    prepare_to_wait_event(
                        __wq_head,
                        core::ptr::addr_of_mut!(__wbq_entry.wq_entry),
                        0x00000002i32,
                    )
                };
                let mut __v2: *mut blkcg_gq;
                if !(((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                    == ((const { core::mem::size_of::<u8>() }) as u64)
                    || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                        == ((const { core::mem::size_of::<i16>() }) as u64)
                    || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                        == ((const { core::mem::size_of::<i32>() }) as u64)
                    || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                        == ((const { core::mem::size_of::<i64>() }) as u64)
                    || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                        == ((const { core::mem::size_of::<i64>() }) as u64)) {
                    unsafe { __compiletime_assert_696() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v2 = unsafe {
                    core::ptr::read_volatile(
                        core::ptr::addr_of_mut!((*q).root_blkg) as *const *mut blkcg_gq,
                    )
                };
                if ::slate_support::opaque_is_null(__v2) {
                    break;
                }
                if ___wait_is_interruptible!(0x00000002i32) && __int != 0 {
                    __ret = __int;
                    break '__slate_break_1;
                }
                unsafe { schedule() };
            }
            unsafe {
                finish_wait(__wq_head, core::ptr::addr_of_mut!(__wbq_entry.wq_entry))
            };
        }
        __ret;
    }
    new_blkg = blkg_alloc(core::ptr::addr_of_mut!(blkcg_root), disk, GFP_KERNEL!());
    if ::slate_support::opaque_is_null(new_blkg) {
        return ENOMEM.wrapping_neg();
    }
    preloaded = (unsafe { radix_tree_preload(GFP_KERNEL!()) }) == 0;
    // Make sure the root blkg exists.
    //
    // spin_lock_irq can serve as RCU read-side critical section.
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
    blkg = blkg_create(core::ptr::addr_of_mut!(blkcg_root), disk, new_blkg);
    if !IS_ERR(blkg as *const ()) {
        unsafe {
            (*q).root_blkg = blkg;
        }
        spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
        if preloaded {
            radix_tree_preload_end();
        }
        return 0;
    }
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
    if preloaded {
        radix_tree_preload_end();
    }
    PTR_ERR(blkg as *const ()) as i32
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_activate_policy")]
extern "C" fn blkcg_activate_policy(
    disk: *mut gendisk,
    pol: *const blkcg_policy,
) -> i32 {
    let q: *mut request_queue = unsafe { (*disk).queue };
    let mut pd_prealloc: *mut blkg_policy_data = core::ptr::null_mut::<blkg_policy_data>();
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    let mut pinned_blkg: *mut blkcg_gq = core::ptr::null_mut::<blkcg_gq>();
    let mut memflags: u32 = 0;
    let mut ret: i32 = 0;
    if blkcg_policy_enabled(q, pol) {
        return 0;
    }
    // Policy is allowed to be registered without pd_alloc_fn/pd_free_fn,
    // for example, ioprio. Such policy will work on blkcg level, not disk
    // level, and don't need to be activated.
    let mut __v0: i64;
    let __ret_warn_on: i32 = ((unsafe { (*pol).pd_alloc_fn }) == None
        || (unsafe { (*pol).pd_free_fn }) == None) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "699: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 699b - ., 3; .popsection\n# {0}",
                const 699i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_blkcg_activate_policy_1,
                sym __slate_asm_string_blkcg_activate_policy_2,
                const 1602i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "700: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 700b - ., 4; .popsection\n# {0}",
                const 700i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EINVAL.wrapping_neg();
    }
    if queue_is_mq(q) {
        memflags = blk_mq_freeze_queue(q);
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
    let mut pd: *mut blkg_policy_data = core::ptr::null_mut();
    '__join_7: {
        '__join_0: {
            '__loop_27: loop {
                spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
                // blkg_list is pushed at the head, reverse walk to initialize parents first
                blkg = unsafe {
                    list_last_entry__3!(core::ptr::addr_of_mut!((*q).blkg_list))
                };
                loop {
                    if (unsafe {
                        list_entry_is_head!(
                            blkg,
                            core::ptr::addr_of_mut!((*q).blkg_list),
                            q_node
                        )
                    }) == 0 {
                        let __slate_auto_bytes = (core::ptr::addr_of_mut!(pd)
                            as *mut *mut blkg_policy_data) as *mut u8;
                        unsafe {
                            core::ptr::write_bytes(
                                __slate_auto_bytes.add(0usize),
                                0u8,
                                8usize,
                            )
                        };
                        if ::slate_support::opaque_is_null(
                            unsafe {
                                *(*blkg).pd
                                    .as_mut_ptr()
                                    .wrapping_offset((*pol).plid as isize)
                            },
                        ) {
                            if hlist_unhashed(
                                unsafe {
                                    core::ptr::addr_of_mut!((*blkg).blkcg_node)
                                        as *const hlist_node
                                },
                            ) == 0 {
                                // If prealloc matches, use it; otherwise try GFP_NOWAIT
                                if blkg == pinned_blkg {
                                    pd = pd_prealloc;
                                    pd_prealloc = core::ptr::null_mut::<blkg_policy_data>();
                                } else {
                                    pd = unsafe {
                                        (*pol).pd_alloc_fn
                                            .unwrap()(disk, (*blkg).blkcg, GFP_NOWAIT!())
                                    };
                                }
                                if ::slate_support::opaque_is_null(pd) {
                                    break;
                                } else {
                                    spin_lock(
                                        unsafe { core::ptr::addr_of_mut!((*(*blkg).blkcg).lock) },
                                    );
                                    unsafe {
                                        (*pd).blkg = blkg;
                                        (*pd).plid = (*pol).plid;
                                        __WRITE_ONCE__18!(
                                            *(*blkg).pd
                                                .as_mut_ptr()
                                                .wrapping_offset((*pol).plid as isize),
                                            pd
                                        );
                                    }
                                    if (unsafe { (*pol).pd_init_fn }) != None {
                                        unsafe { (*pol).pd_init_fn.unwrap()(pd) };
                                    }
                                    if (unsafe { (*pol).pd_online_fn }) != None {
                                        unsafe { (*pol).pd_online_fn.unwrap()(pd) };
                                    }
                                    unsafe {
                                        (*pd).online = true;
                                    }
                                    spin_unlock(
                                        unsafe { core::ptr::addr_of_mut!((*(*blkg).blkcg).lock) },
                                    );
                                }
                            }
                        }
                        blkg = list_prev_entry__3!(blkg, q_node);
                    } else {
                        break '__loop_27;
                    }
                }
                // GFP_NOWAIT failed.  Free the existing one and
                // prealloc for @blkg w/ GFP_KERNEL.
                if !::slate_support::opaque_is_null(pinned_blkg) {
                    blkg_put(pinned_blkg);
                }
                blkg_get(blkg);
                pinned_blkg = blkg;
                spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
                if !::slate_support::opaque_is_null(pd_prealloc) {
                    unsafe { (*pol).pd_free_fn.unwrap()(pd_prealloc) };
                }
                pd_prealloc = unsafe {
                    (*pol).pd_alloc_fn.unwrap()(disk, (*blkg).blkcg, GFP_KERNEL!())
                };
                if ::slate_support::opaque_is_null(pd_prealloc) {
                    break '__join_0;
                }
            }
            unsafe {
                __set_bit!((*pol).plid, (*q).blkcg_pols.as_mut_ptr());
            }
            ret = 0;
            spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
            break '__join_7;
        }
        spin_lock_irq(
            unsafe { core::ptr::addr_of_mut!((*q).queue_lock) },
        ); // alloc failed, take down everything
        blkcg_policy_teardown_pds(q, pol);
        spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
        ret = ENOMEM.wrapping_neg();
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
    if queue_is_mq(q) {
        blk_mq_unfreeze_queue(q, memflags);
    }
    if !::slate_support::opaque_is_null(pinned_blkg) {
        blkg_put(pinned_blkg);
    }
    if !::slate_support::opaque_is_null(pd_prealloc) {
        unsafe { (*pol).pd_free_fn.unwrap()(pd_prealloc) };
    }
    ret
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_print_blkgs")]
extern "C" fn blkcg_print_blkgs(
    sf: *mut seq_file,
    blkcg: *mut blkcg,
    prfill: Option<unsafe extern "C" fn(*mut seq_file, *mut blkg_policy_data, i32) -> u64>,
    pol: *const blkcg_policy,
    data: i32,
    show_total: bool,
) {
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    let mut total: u64 = 0;
    rcu_read_lock();
    let mut __v0: *mut blkcg_gq;
    let mut __v1: *mut hlist_node;
    let mut __v2: *mut hlist_node;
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
        unsafe { __compiletime_assert_675() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v2 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*blkcg).blkg_list)).first)
                as *const *mut hlist_node,
        )
    };
    let __UNIQUE_ID_rcu_674: *mut hlist_node = __v2;
    __v1 = __UNIQUE_ID_rcu_674;
    let ____ptr: *mut hlist_node = __v1;
    let __v3: *mut blkcg_gq = if !::slate_support::opaque_is_null(____ptr) {
        hlist_entry!(____ptr)
    } else {
        core::ptr::null_mut::<blkcg_gq>()
    };
    __v0 = __v3;
    blkg = __v0;
    while !::slate_support::opaque_is_null(blkg) {
        let mut pd: *mut blkg_policy_data = core::ptr::null_mut();
        if blkcg_policy_enabled(unsafe { (*blkg).q }, pol) {
            pd = blkg_to_pd(blkg, pol);
            if !::slate_support::opaque_is_null(pd) {
                total = total.wrapping_add(unsafe { prfill.unwrap()(sf, pd, data) });
            }
        }
        let mut __v6: *mut blkcg_gq;
        let mut __v8: *mut hlist_node;
        let mut __v10: *mut hlist_node;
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
            unsafe { __compiletime_assert_677() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v10 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*blkg).blkcg_node)).next)
                    as *const *mut hlist_node,
            )
        };
        let __v9: *mut hlist_node = __v10;
        __v8 = __v9;
        let __v7: *mut hlist_node = __v8;
        let __v11: *mut blkcg_gq = if !::slate_support::opaque_is_null(__v7) {
            hlist_entry!(__v7)
        } else {
            core::ptr::null_mut::<blkcg_gq>()
        };
        __v6 = __v11;
        blkg = __v6;
    }
    rcu_read_unlock();
    if show_total {
        unsafe { seq_printf(sf, c"Total %llu\n".as_ptr() as *const u8, total as u64) };
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkg_conf_ctx {
    input: *mut u8,
    body: *mut u8,
    bdev: *mut block_device,
    blkg: *mut blkcg_gq,
}

impl blkg_conf_ctx {
    const ZERO: Self = Self {
        input: core::ptr::null_mut(),
        body: core::ptr::null_mut(),
        bdev: core::ptr::null_mut(),
        blkg: core::ptr::null_mut(),
    };
}

fn blkg_lookup(blkcg: *mut blkcg, q: *mut request_queue) -> *mut blkcg_gq {
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    if blkcg == core::ptr::addr_of_mut!(blkcg_root) {
        return unsafe { (*q).root_blkg };
    }
    let mut __v0: *mut blkcg_gq;
    let mut __v1: *mut blkcg_gq;
    if !(__native_word__9!()
        || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_653() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*blkcg).blkg_hint) as *const *mut blkcg_gq,
        )
    };
    let __UNIQUE_ID_rcu_652: *mut blkcg_gq = __v1;
    RCU_LOCKDEP_WARN!(
        !((unsafe {
            lockdep_is_held(core::ptr::addr_of_mut!((*q).queue_lock) as *const ())
        }) != 0 || rcu_read_lock_held() != 0)
    );
    __v0 = __UNIQUE_ID_rcu_652;
    blkg = __v0;
    if !::slate_support::opaque_is_null(blkg) && (unsafe { (*blkg).q }) == q {
        return blkg;
    }
    blkg = unsafe {
        radix_tree_lookup(
            core::ptr::addr_of_mut!((*blkcg).blkg_tree) as *const xarray,
            (*q).id as u64,
        ) as *mut blkcg_gq
    };
    if !::slate_support::opaque_is_null(blkg) && (unsafe { (*blkg).q }) != q {
        blkg = core::ptr::null_mut::<blkcg_gq>();
    }
    blkg
}

fn blkg_to_pd(blkg: *mut blkcg_gq, pol: *const blkcg_policy) -> *mut blkg_policy_data {
    let __v0: *mut blkg_policy_data = if !::slate_support::opaque_is_null(blkg) {
        let mut __v1: *mut blkg_policy_data;
        if !(__native_word__14!()
            || ((const { core::mem::size_of::<*mut blkg_policy_data>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_654() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = unsafe {
            core::ptr::read_volatile(
                (*blkg).pd.as_mut_ptr().wrapping_offset((*pol).plid as isize)
                    as *const *mut blkg_policy_data,
            )
        };
        __v1
    } else {
        core::ptr::null_mut::<blkg_policy_data>()
    };
    __v0
}

fn blkg_get(blkg: *mut blkcg_gq) {
    percpu_ref_get(unsafe { core::ptr::addr_of_mut!((*blkg).refcnt) });
}

fn blkg_tryget(blkg: *mut blkcg_gq) -> bool {
    !::slate_support::opaque_is_null(blkg)
        && percpu_ref_tryget(unsafe { core::ptr::addr_of_mut!((*blkg).refcnt) })
}

fn blkg_put(blkg: *mut blkcg_gq) {
    percpu_ref_put(unsafe { core::ptr::addr_of_mut!((*blkg).refcnt) });
}

fn blkcg_policy_enabled(q: *mut request_queue, pol: *const blkcg_policy) -> bool {
    !::slate_support::opaque_is_null(pol)
        && (unsafe { test_bit__3!((*pol).plid, (*q).blkcg_pols.as_mut_ptr()) }) != 0
}

#[unsafe(no_mangle)]
extern "C" fn blk_cgroup_bio_start(bio: *mut bio) {
    let blkcg: *mut blkcg = unsafe { (*(*bio).bi_blkg).blkcg };
    let rwd: i32 = blk_cgroup_io_type(bio);
    let mut cpu: i32 = 0;
    let mut bis: *mut blkg_iostat_set = core::ptr::null_mut();
    let mut flags: u64 = 0;
    if cgroup_subsys_on_dfl!() == 0 {
        return;
    }
    // Root-level stats are sourced from system-wide IO stats
    if ::slate_support::opaque_is_null(cgroup_parent(unsafe { (*blkcg).css.cgroup })) {
        return;
    }
    let mut __v1: i32;
    preempt_count_inc!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    let mut __v2: i32;
    __this_cpu_preempt_check(c"read".as_ptr() as *const u8);
    let mut __v3: i32;
    let mut pscr_ret__: i32 = 0;
    __verify_pcpu_ptr__3!();
    match (const { core::mem::size_of::<i32>() }) as u64 {
        1 => {
            let mut __v4: i32;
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
            __v4 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v4;
        }
        2 => {
            let mut __v6: i32;
            let mut pfo_val__: u16 = 0;
            unsafe {
                core::arch::asm!(
                    "movw %gs:{1}(%rip), {0:x}",
                    lateout(reg) pfo_val__,
                    sym cpu_number,
                    options(pure, readonly, nostack, att_syntax),
                );
            }
            __v6 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v6;
        }
        4 => {
            let mut __v7: i32;
            let mut pfo_val__: u32 = 0;
            unsafe {
                core::arch::asm!(
                    "movl %gs:{1}(%rip), {0:e}",
                    lateout(reg) pfo_val__,
                    sym cpu_number,
                    options(pure, readonly, nostack, att_syntax),
                );
            }
            __v7 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v7;
        }
        8 => {
            let mut __v8: i32;
            let mut pfo_val__: u64 = 0;
            unsafe {
                core::arch::asm!(
                    "movq %gs:{1}(%rip), {0:r}",
                    lateout(reg) pfo_val__,
                    sym cpu_number,
                    options(pure, readonly, nostack, att_syntax),
                );
            }
            __v8 = (pfo_val__ as u64) as i32;
            pscr_ret__ = __v8;
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    __v3 = pscr_ret__;
    __v2 = __v3;
    __v1 = __v2;
    cpu = __v1;
    let mut __v9: *mut blkg_iostat_set;
    __verify_pcpu_ptr__13!();
    __v9 = unsafe {
        ((((*(*bio).bi_blkg).iostat_cpu as u64) as *mut blkg_iostat_set) as u64)
            .wrapping_add(per_cpu_offset!(cpu)) as *mut blkg_iostat_set
    };
    bis = __v9;
    flags = u64_stats_update_begin_irqsave(
        unsafe { core::ptr::addr_of_mut!((*bis).sync) },
    );
    // If the bio is flagged with BIO_CGROUP_ACCT it means this is a split
    // bio and we would have already accounted for the size of the bio.
    if !bio_flagged(bio as *const bio, BIO_CGROUP_ACCT) {
        bio_set_flag(bio, BIO_CGROUP_ACCT);
        unsafe {
            *(*bis).cur.bytes.as_mut_ptr().wrapping_offset(rwd as isize) = (*(*bis).cur.bytes
                    .as_mut_ptr()
                    .wrapping_offset(rwd as isize))
                .wrapping_add((*bio).bi_iter.bi_size as u64);
        }
    }
    unsafe {
        *(*bis).cur.ios.as_mut_ptr().wrapping_offset(rwd as isize) = (*(*bis).cur.ios
                .as_mut_ptr()
                .wrapping_offset(rwd as isize))
            .wrapping_add(1);
    }
    // If the iostat_cpu isn't in a lockless list, put it into the
    // list to indicate that a stat update is pending.
    let mut __v10: i32;
    __v10 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of_mut!((*bis).lqueued) as *const i32)
    };
    if __v10 == 0 {
        let mut __v11: *mut llist_head;
        __verify_pcpu_ptr__8!();
        let mut __v12: *mut llist_head;
        let mut __v13: u64;
        let mut pfo_val__: u64 = 0;
        unsafe {
            core::arch::asm!(
                "movq %gs:{1}(%rip), {0:r}",
                lateout(reg) pfo_val__,
                sym this_cpu_off,
                options(pure, readonly, nostack, att_syntax),
            );
        }
        __v13 = (pfo_val__ as u64) as u64;
        let mut tcp_ptr__: u64 = __v13;
        tcp_ptr__ = tcp_ptr__.wrapping_add(unsafe { (*blkcg).lhead as u64 });
        __v12 = tcp_ptr__ as *mut llist_head;
        __v11 = __v12;
        let lhead: *mut llist_head = __v11;
        llist_add(unsafe { core::ptr::addr_of_mut!((*bis).lnode) }, lhead);
        unsafe {
            __WRITE_ONCE__2!((*bis).lqueued, 1i32);
        }
    }
    u64_stats_update_end_irqrestore(
        unsafe { core::ptr::addr_of_mut!((*bis).sync) },
        flags,
    );
    unsafe { __css_rstat_updated(core::ptr::addr_of_mut!((*blkcg).css), cpu) };
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if unlikely__2!(preempt_count_dec_and_test!()) != 0 {
        unsafe {
            core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
        }
    }
}

fn blk_throtl_exit(disk: *mut gendisk) {}

fn __blkcg_rstat_flush(blkcg: *mut blkcg, cpu: i32) {
    let mut __v0: *mut llist_head;
    __verify_pcpu_ptr__8!();
    __v0 = unsafe {
        ((((*blkcg).lhead as u64) as *mut llist_head) as u64)
            .wrapping_add(per_cpu_offset!(cpu)) as *mut llist_head
    };
    let lhead: *mut llist_head = __v0;
    let mut lnode: *mut llist_node = core::ptr::null_mut();
    let mut bisc: *mut blkg_iostat_set = core::ptr::null_mut();
    let mut next_bisc: *mut blkg_iostat_set = core::ptr::null_mut();
    let mut flags: u64 = 0;
    rcu_read_lock();
    lnode = llist_del_all(lhead);
    if !::slate_support::opaque_is_null(lnode) {
        // For covering concurrent parent blkg update from blkg_release().
        //
        // When flushing from cgroup, the subsystem rstat lock is always held,
        // so this lock won't cause contention most of time.
        raw_spin_lock_irqsave!(core::ptr::addr_of_mut!(blkg_stat_lock), flags);
        // Iterate only the iostat_cpu's queued in the lockless list.
        bisc = llist_entry!(lnode);
        loop {
            let __v5: bool = if member_address_is_nonnull__2!(bisc) {
                next_bisc = unsafe { llist_entry!((*bisc).lnode.next) };
                true
            } else {
                false
            };
            if !__v5 {
                break;
            }
            let blkg: *mut blkcg_gq = unsafe { (*bisc).blkg };
            let parent: *mut blkcg_gq = unsafe { (*blkg).parent };
            let mut cur: blkg_iostat = blkg_iostat::ZERO;
            {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(cur) as *mut _)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 48usize)
                };
            }
            let mut seq: u32 = 0;
            // Order assignment of `next_bisc` from `bisc->lnode.next` in
            // llist_for_each_entry_safe and clearing `bisc->lqueued` for
            // avoiding to assign `next_bisc` with new next pointer added
            // in blk_cgroup_bio_start() in case of re-ordering.
            //
            // The pair barrier is implied in llist_add() in blk_cgroup_bio_start().
            kcsan_mb!();
            unsafe {
                core::arch::asm!("lock addl $0,-4(%rsp)", options(nostack, att_syntax));
            }
            if !(__native_word__13!()
                || ((const { core::mem::size_of::<i32>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_691() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            unsafe {
                __WRITE_ONCE__2!((*bisc).lqueued, 0i32);
            }
            if bisc != unsafe { core::ptr::addr_of_mut!((*blkg).iostat) } {
                // propagate up to parent only
                // fetch the current per-cpu values
                loop {
                    seq = u64_stats_fetch_begin(
                        unsafe {
                            core::ptr::addr_of_mut!((*bisc).sync)
                                as *const u64_stats_sync
                        },
                    );
                    blkg_iostat_set(
                        core::ptr::addr_of_mut!(cur),
                        unsafe { core::ptr::addr_of_mut!((*bisc).cur) },
                    );
                    if !u64_stats_fetch_retry(
                        unsafe {
                            core::ptr::addr_of_mut!((*bisc).sync)
                                as *const u64_stats_sync
                        },
                        seq,
                    ) {
                        break;
                    }
                }
                blkcg_iostat_update(
                    blkg,
                    core::ptr::addr_of_mut!(cur),
                    unsafe { core::ptr::addr_of_mut!((*bisc).last) },
                );
            }
            if !::slate_support::opaque_is_null(parent)
                && !::slate_support::opaque_is_null(unsafe { (*parent).parent }) {
                unsafe {
                    blkcg_iostat_update(
                        parent,
                        core::ptr::addr_of_mut!((*blkg).iostat.cur),
                        core::ptr::addr_of_mut!((*blkg).iostat.last),
                    )
                };
                // Queue parent->iostat to its blkcg's lockless
                // list to propagate up to the grandparent if the
                // iostat hasn't been queued yet.
                if (unsafe { (*parent).iostat.lqueued }) == 0 {
                    let mut plhead: *mut llist_head = core::ptr::null_mut();
                    let mut __v4: *mut llist_head;
                    __verify_pcpu_ptr__8!();
                    __v4 = unsafe {
                        ((((*(*parent).blkcg).lhead as u64) as *mut llist_head) as u64)
                            .wrapping_add(per_cpu_offset!(cpu)) as *mut llist_head
                    };
                    plhead = __v4;
                    llist_add(
                        unsafe { core::ptr::addr_of_mut!((*parent).iostat.lnode) },
                        plhead,
                    );
                    unsafe {
                        (*parent).iostat.lqueued = 1;
                    }
                }
            } // propagate global delta to parent (unless that's root)
            bisc = next_bisc;
        }
        raw_spin_unlock_irqrestore!(core::ptr::addr_of_mut!(blkg_stat_lock), flags);
    }
    rcu_read_unlock();
}

/// blkcg_pol_mutex protects blkcg_policy[] and policy [de]activation.
/// blkcg_pol_register_mutex nests outside of it and synchronizes entire
/// policy [un]register operations including cgroup file additions /
/// removals.  Putting cgroup file registration outside blkcg_pol_mutex
/// allows grabbing it from cgroup callbacks.
static mut blkcg_pol_register_mutex: mutex = mutex {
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

static mut blkcg_pol_mutex: mutex = mutex {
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

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkcg_root_659: *mut () = core::ptr::addr_of_mut!(blkcg_root)
    as *mut ();

#[unsafe(no_mangle)]
static blkcg_root_css: __SlateConst<*mut cgroup_subsys_state> = __SlateConst(
    unsafe { core::ptr::addr_of_mut!(blkcg_root.css) },
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkcg_root_css_660: *mut () = core::ptr::addr_of!(blkcg_root_css.0)
    as *mut ();

/// number of blkcgs with a non-zero congestion_count
#[unsafe(no_mangle)]
#[unsafe(link_section = ".data..read_mostly")]
static mut blkcg_nr_congested: __SlateRecord_types_h_188 = __SlateRecord_types_h_188 {
    counter: 0i32,
};

static mut blkcg_policy: __SlateAlign16<[*mut blkcg_policy; 6]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

/// protected by blkcg_pol_mutex
static mut all_blkcgs: list_head = list_head {
    next: core::ptr::addr_of_mut!(all_blkcgs),
    prev: core::ptr::addr_of_mut!(all_blkcgs),
};

#[unsafe(no_mangle)]
static mut blkcg_debug_stats: bool = false;

static mut blkg_stat_lock: raw_spinlock = raw_spinlock {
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
};

/// Lockless lists for tracking IO stats update
///
/// New IO stats are stored in the percpu iostat_cpu within blkcg_gq (blkg).
/// There are multiple blkg's (one for each block device) attached to each
/// blkcg. The rstat code keeps track of which cpu has IO stats updated,
/// but it doesn't know which blkg has the updated stats. If there are many
/// block devices in a system, the cost of iterating all the blkg's to flush
/// out the IO stats can be high. To reduce such overhead, a set of percpu
/// lockless lists (lhead) per blkcg are used to track the set of recently
/// updated iostat_cpu's since the last flush. An iostat_cpu will be put
/// onto the lockless list on the update side [blk_cgroup_bio_start()] if
/// not there yet and then removed when being flushed [blkcg_rstat_flush()].
/// References to blkg are gotten and then put back in the process to
/// protect against blkg removal.
///
/// Return: 0 if successful or -ENOMEM if allocation fails.
fn init_blkcg_llists(blkcg: *mut blkcg) -> i32 {
    let mut cpu: i32 = 0;
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = unsafe {
            pcpu_alloc_noprof(
                core::mem::size_of::<llist_head>() as u64,
                core::mem::align_of::<llist_head>() as u64,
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
                core::mem::size_of::<llist_head>() as u64,
                core::mem::align_of::<llist_head>() as u64,
                false,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            )
        };
    }
    __v1 = _res;
    __v0 = __v1;
    unsafe {
        (*blkcg).lhead = __v0 as *mut llist_head;
    }
    if ::slate_support::opaque_is_null(unsafe { (*blkcg).lhead }) {
        return ENOMEM.wrapping_neg();
    }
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
        let mut __v2: *mut llist_head;
        __verify_pcpu_ptr__8!();
        __v2 = unsafe {
            ((((*blkcg).lhead as u64) as *mut llist_head) as u64)
                .wrapping_add(per_cpu_offset!(cpu)) as *mut llist_head
        };
        init_llist_head(__v2);
        cpu = cpu.wrapping_add(1);
    }
    0
}

/// blkcg_css - find the current css
///
/// Find the css associated with either the kthread or the current task.
/// This may return a dying css, so it is up to the caller to use tryget logic
/// to confirm it is alive and well.
fn blkcg_css() -> *mut cgroup_subsys_state {
    let mut css: *mut cgroup_subsys_state = core::ptr::null_mut();
    css = unsafe { kthread_blkcg() };
    if !::slate_support::opaque_is_null(css) {
        return css;
    }
    task_css(get_current(), io_cgrp_id as i32)
}

#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkg_free_workfn")]
extern "C" fn blkg_free_workfn(work: *mut work_struct) {
    let blkg: *mut blkcg_gq = container_of__35!(work, blkcg_gq);
    let q: *mut request_queue = unsafe { (*blkg).q };
    // pd_free_fn() can also be called from blkcg_deactivate_policy(),
    // in order to make sure pd_free_fn() is called in order, the deletion
    // of the list blkg->q_node is delayed to here from blkg_destroy(), and
    // blkcg_mutex is used to synchronize blkg_free_workfn() and
    // blkcg_deactivate_policy().
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
    for i in 0..BLKCG_MAX_POLS {
        if !::slate_support::opaque_is_null(
            unsafe { *(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize) },
        ) {
            unsafe {
                (*blkcg_policy.0[i as usize]).pd_free_fn
                    .unwrap()(*(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize))
            };
        }
    }
    if !::slate_support::opaque_is_null(unsafe { (*blkg).parent }) {
        blkg_put(unsafe { (*blkg).parent });
    }
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
    list_del_init(unsafe { core::ptr::addr_of_mut!((*blkg).q_node) });
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
    // Release blkcg css ref only after blkg is removed from q->blkg_list,
    // so concurrent iterators won't see a blkg with a freed blkcg.
    css_put(unsafe { core::ptr::addr_of_mut!((*(*blkg).blkcg).css) });
    unsafe { blk_put_queue(q) };
    unsafe { free_percpu((*blkg).iostat_cpu as *mut ()) };
    unsafe { percpu_ref_exit(core::ptr::addr_of_mut!((*blkg).refcnt)) };
    unsafe { kfree(blkg as *const ()) };
}

/// blkg_free - free a blkg
/// @blkg: blkg to free
///
/// Free @blkg which may be partially allocated.
fn blkg_free(blkg: *mut blkcg_gq) {
    let mut __slate_compound_0: __SlateRecord_types_h_195 = unsafe {
        core::mem::zeroed()
    };
    if ::slate_support::opaque_is_null(blkg) {
        return;
    }
    // Both ->pd_free_fn() and request queue's release handler may
    // sleep, so free us by scheduling one work func
    __init_work(
        unsafe { core::ptr::addr_of_mut!((*blkg).__slate_anon_10.free_work) },
        0i32,
    );
    unsafe {
        (*core::ptr::addr_of_mut!((*blkg).__slate_anon_10.free_work)).data = *{
            __slate_compound_0 = __SlateRecord_types_h_195 {
                counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32)).wrapping_sub(1)
                    << (WORK_OFFQ_POOL_SHIFT as i32)) as i64,
            };
            core::ptr::addr_of_mut!(__slate_compound_0)
        };
    }
    INIT_LIST_HEAD(
        unsafe {
            core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*blkg).__slate_anon_10.free_work)).entry)
        },
    );
    unsafe {
        (*core::ptr::addr_of_mut!((*blkg).__slate_anon_10.free_work)).func = Some(
            blkg_free_workfn,
        );
    }
    schedule_work(unsafe { core::ptr::addr_of_mut!((*blkg).__slate_anon_10.free_work) });
}

static mut __key__168: lock_class_key = lock_class_key::ZERO;

#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.__blkg_release")]
extern "C" fn __blkg_release(rcu: *mut callback_head) {
    let blkg: *mut blkcg_gq = container_of__3!(rcu, blkcg_gq);
    blkg_free(blkg);
}

/// A group is RCU protected, but having an rcu lock does not mean that one
/// can access all the fields of blkg and assume these are valid.  For
/// example, don't try to follow throtl_data and request queue links.
///
/// Having a reference to blkg under an rcu allows accesses to only values
/// local to groups like group stats and group rate limits.
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkg_release")]
extern "C" fn blkg_release(r#ref: *mut percpu_ref) {
    let blkg: *mut blkcg_gq = container_of__33!(r#ref, blkcg_gq);
    let blkcg: *mut blkcg = unsafe { (*blkg).blkcg };
    let mut cpu: i32 = 0;
    // Flush all the non-empty percpu lockless lists before releasing
    // us, given these stat belongs to us.
    //
    // blkg_stat_lock is for serializing blkg stat update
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
        __blkcg_rstat_flush(blkcg, cpu);
        cpu = cpu.wrapping_add(1);
    }
    unsafe {
        call_rcu(core::ptr::addr_of_mut!((*blkg).callback_head), Some(__blkg_release))
    };
}

/// bio_blkcg_css - return the blkcg CSS associated with a bio
/// @bio: target bio
///
/// This returns the CSS for the blkcg associated with a bio, or %NULL if not
/// associated. Callers are expected to either handle %NULL or know association
/// has been done prior to calling this.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.bio_blkcg_css")]
extern "C" fn bio_blkcg_css(bio: *mut bio) -> *mut cgroup_subsys_state {
    if ::slate_support::opaque_is_null(bio)
        || ::slate_support::opaque_is_null(unsafe { (*bio).bi_blkg }) {
        return core::ptr::null_mut::<cgroup_subsys_state>();
    }
    unsafe { core::ptr::addr_of_mut!((*(*(*bio).bi_blkg).blkcg).css) }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_bio_blkcg_css_661: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut bio) -> *mut cgroup_subsys_state>, *mut ()>(
        Some(bio_blkcg_css),
    )
};

/// blkcg_parent - get the parent of a blkcg
/// @blkcg: blkcg of interest
///
/// Return the parent blkcg of @blkcg.  Can be called anytime.
fn blkcg_parent(blkcg: *mut blkcg) -> *mut blkcg {
    css_to_blkcg(unsafe { (*blkcg).css.parent })
}

/// blkg_alloc - allocate a blkg
/// @blkcg: block cgroup the new blkg is associated with
/// @disk: gendisk the new blkg is associated with
/// @gfp_mask: allocation mask to use
///
/// Allocate a new blkg associating @blkcg and @disk.
fn blkg_alloc(blkcg: *mut blkcg, disk: *mut gendisk, gfp_mask: u32) -> *mut blkcg_gq {
    let mut __slate_compound_2: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    let mut i: i32 = 0;
    let mut cpu: i32 = 0;
    // alloc and init base part
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = unsafe {
            _kmalloc_node_noprof(
                core::mem::size_of::<blkcg_gq>() as u64,
                gfp_mask | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
                (*(*disk).queue).node,
                *{
                    __slate_compound_2 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_2)
                },
            )
        };
        alloc_tag_restore!();
    } else {
        _res = unsafe {
            _kmalloc_node_noprof(
                core::mem::size_of::<blkcg_gq>() as u64,
                gfp_mask | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
                (*(*disk).queue).node,
                *{
                    __slate_compound_3 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_3)
                },
            )
        };
    }
    __v1 = _res;
    __v0 = __v1;
    blkg = __v0 as *mut blkcg_gq;
    if ::slate_support::opaque_is_null(blkg) {
        return core::ptr::null_mut::<blkcg_gq>();
    }
    if (unsafe {
        percpu_ref_init(
            core::ptr::addr_of_mut!((*blkg).refcnt),
            Some(blkg_release),
            0u32,
            gfp_mask,
        )
    }) == 0 {
        let mut __v4: *mut ();
        let mut __v5: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = unsafe {
                pcpu_alloc_noprof(
                    core::mem::size_of::<blkg_iostat_set>() as u64,
                    core::mem::align_of::<blkg_iostat_set>() as u64,
                    false,
                    gfp_mask,
                )
            };
            alloc_tag_restore!();
        } else {
            _res = unsafe {
                pcpu_alloc_noprof(
                    core::mem::size_of::<blkg_iostat_set>() as u64,
                    core::mem::align_of::<blkg_iostat_set>() as u64,
                    false,
                    gfp_mask,
                )
            };
        }
        __v5 = _res;
        __v4 = __v5;
        unsafe {
            (*blkg).iostat_cpu = __v4 as *mut blkg_iostat_set;
        }
        if !::slate_support::opaque_is_null(unsafe { (*blkg).iostat_cpu }) {
            if unsafe { blk_get_queue((*disk).queue) } {
                // blkg holds a reference to blkcg
                '__slate_break_6: {
                    if css_tryget_online(
                        unsafe { core::ptr::addr_of_mut!((*blkcg).css) },
                    ) {
                        unsafe {
                            (*blkg).q = (*disk).queue;
                        }
                        INIT_LIST_HEAD(
                            unsafe { core::ptr::addr_of_mut!((*blkg).q_node) },
                        );
                        unsafe {
                            (*blkg).blkcg = blkcg;
                            (*blkg).iostat.blkg = blkg;
                        }
                        u64_stats_init(
                            unsafe { core::ptr::addr_of_mut!((*blkg).iostat.sync) },
                        );
                        cpu = 0;
                        loop {
                            cpu = find_next_bit(
                                cpumask_bits!(
                                    core::ptr::addr_of_mut!(__cpu_possible_mask)
                                        as *const cpumask
                                ),
                                (64i32 as u32) as u64,
                                cpu as u64,
                            ) as i32;
                            if (cpu as u32) >= (64i32 as u32) {
                                break;
                            }
                            let mut __v7: *mut blkg_iostat_set;
                            __verify_pcpu_ptr__13!();
                            __v7 = unsafe {
                                ((((*blkg).iostat_cpu as u64) as *mut blkg_iostat_set)
                                        as u64)
                                    .wrapping_add(per_cpu_offset!(cpu)) as *mut blkg_iostat_set
                            };
                            u64_stats_init(
                                unsafe { core::ptr::addr_of_mut!((*__v7).sync) },
                            );
                            let mut __v8: *mut blkg_iostat_set;
                            __verify_pcpu_ptr__13!();
                            __v8 = unsafe {
                                ((((*blkg).iostat_cpu as u64) as *mut blkg_iostat_set)
                                        as u64)
                                    .wrapping_add(per_cpu_offset!(cpu)) as *mut blkg_iostat_set
                            };
                            unsafe {
                                (*__v8).blkg = blkg;
                            }
                            cpu = cpu.wrapping_add(1);
                        }
                        i = 0;
                        while i < BLKCG_MAX_POLS {
                            let pol: *mut blkcg_policy = unsafe {
                                blkcg_policy.0[i as usize]
                            };
                            let mut pd: *mut blkg_policy_data = core::ptr::null_mut();
                            if blkcg_policy_enabled(
                                unsafe { (*disk).queue },
                                pol as *const blkcg_policy,
                            ) {
                                // alloc per-policy data and attach it to blkg
                                pd = unsafe {
                                    (*pol).pd_alloc_fn.unwrap()(disk, blkcg, gfp_mask)
                                };
                                if ::slate_support::opaque_is_null(pd) {
                                    loop {
                                        let __v11: i32 = i.wrapping_sub(1);
                                        i = __v11;
                                        if __v11 < 0 {
                                            break;
                                        }
                                        if !::slate_support::opaque_is_null(
                                            unsafe {
                                                *(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize)
                                            },
                                        ) {
                                            unsafe {
                                                (*blkcg_policy.0[i as usize]).pd_free_fn
                                                    .unwrap()(
                                                    *(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize),
                                                )
                                            };
                                        }
                                    }
                                    css_put(unsafe { core::ptr::addr_of_mut!((*blkcg).css) });
                                    break '__slate_break_6;
                                }
                                unsafe {
                                    *(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize) = pd;
                                    (*pd).blkg = blkg;
                                    (*pd).plid = i;
                                    (*pd).online = false;
                                }
                            }
                            i = i.wrapping_add(1);
                        }
                        return blkg;
                    }
                }
                unsafe { blk_put_queue((*disk).queue) };
            }
            unsafe { free_percpu((*blkg).iostat_cpu as *mut ()) };
        }
        unsafe { percpu_ref_exit(core::ptr::addr_of_mut!((*blkg).refcnt)) };
    }
    unsafe { kfree(blkg as *const ()) };
    core::ptr::null_mut::<blkcg_gq>()
}

/// If @new_blkg is %NULL, this function tries to allocate a new one as
/// necessary using %GFP_NOWAIT.  @new_blkg is always consumed on return.
fn blkg_create(
    blkcg: *mut blkcg,
    disk: *mut gendisk,
    mut new_blkg: *mut blkcg_gq,
) -> *mut blkcg_gq {
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    let mut ret: i32 = 0;
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*(*disk).queue).queue_lock));
    }
    // request_queue is dying, do not create/recreate a blkg
    '__slate_break_0: {
        if (unsafe { blk_queue_dying!((*disk).queue) }) != 0 {
            ret = ENODEV.wrapping_neg();
        } else {
            // allocate
            if ::slate_support::opaque_is_null(new_blkg) {
                new_blkg = blkg_alloc(blkcg, disk, GFP_NOWAIT!());
                if unlikely__2!(new_blkg.is_null()) != 0 {
                    ret = ENOMEM.wrapping_neg();
                    break '__slate_break_0;
                }
            }
            blkg = new_blkg;
            // link parent
            if !::slate_support::opaque_is_null(blkcg_parent(blkcg)) {
                unsafe {
                    (*blkg).parent = blkg_lookup(blkcg_parent(blkcg), (*disk).queue);
                }
                let mut __v2: i64;
                let __ret_warn_on: i32 = ::slate_support::opaque_is_null(
                    unsafe { (*blkg).parent },
                ) as i32;
                if unlikely!(__ret_warn_on) != 0 {
                    let __flags: i32 = 1i32 << 0i32
                        | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                    unsafe {
                        core::arch::asm!(
                            "662: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 662b - ., 3; .popsection\n# {0}",
                            const 662i32,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                            sym __slate_asm_string_blkg_create_3,
                            sym __slate_asm_string_blkg_create_4,
                            const 409i32,
                            const 2307i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "663: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 663b - ., 4; .popsection\n# {0}",
                            const 663i32,
                            options(nostack, att_syntax),
                        );
                    }
                }
                __v2 = (__ret_warn_on != 0) as i64;
                if __v2 != 0 {
                    ret = ENODEV.wrapping_neg();
                    break '__slate_break_0;
                }
                blkg_get(unsafe { (*blkg).parent });
            }
            // invoke per-policy init
            for i in 0..BLKCG_MAX_POLS {
                let pol: *mut blkcg_policy = unsafe { blkcg_policy.0[i as usize] };
                if !::slate_support::opaque_is_null(
                    unsafe { *(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize) },
                ) && (unsafe { (*pol).pd_init_fn }) != None {
                    unsafe {
                        (*pol).pd_init_fn
                            .unwrap()(
                            *(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize),
                        )
                    };
                }
            }
            // insert
            spin_lock(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
            ret = unsafe {
                radix_tree_insert(
                    core::ptr::addr_of_mut!((*blkcg).blkg_tree),
                    (*(*disk).queue).id as u64,
                    blkg as *mut (),
                )
            };
            if likely!(!(ret != 0)) != 0 {
                unsafe {
                    hlist_add_head_rcu(
                        core::ptr::addr_of_mut!((*blkg).blkcg_node),
                        core::ptr::addr_of_mut!((*blkcg).blkg_list),
                    )
                };
                unsafe {
                    list_add(
                        core::ptr::addr_of_mut!((*blkg).q_node),
                        core::ptr::addr_of_mut!((*(*disk).queue).blkg_list),
                    )
                };
                for i in 0..BLKCG_MAX_POLS {
                    let pol: *mut blkcg_policy = unsafe { blkcg_policy.0[i as usize] };
                    if !::slate_support::opaque_is_null(
                        unsafe { *(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize) },
                    ) {
                        if (unsafe { (*pol).pd_online_fn }) != None {
                            unsafe {
                                (*pol).pd_online_fn
                                    .unwrap()(
                                    *(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize),
                                )
                            };
                        }
                        unsafe {
                            (*(*(*blkg).pd
                                .as_mut_ptr()
                                .wrapping_offset(i as isize))).online = true;
                        }
                    }
                }
                unsafe {
                    (*blkg).online = true;
                }
            }
            spin_unlock(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
            if ret == 0 {
                return blkg;
            }
            // @blkg failed fully initialized, use the usual release path
            percpu_ref_kill(unsafe { core::ptr::addr_of_mut!((*blkg).refcnt) });
            return ERR_PTR(ret as i64) as *mut blkcg_gq;
        }
    }
    if !::slate_support::opaque_is_null(new_blkg) {
        blkg_free(new_blkg);
    }
    ERR_PTR(ret as i64) as *mut blkcg_gq
}

// blkg_lookup_create - lookup blkg, try to create one if not there
// @blkcg: blkcg of interest
// @disk: gendisk of interest
//
// Lookup blkg for the @blkcg - @disk pair.  If it doesn't exist, try to
// create one.  blkg creation is performed recursively from blkcg_root such
// that all non-root blkg's have access to the parent blkg.  This function
// should be called under RCU read lock and takes @disk->queue->queue_lock.
//
// Returns the blkg or the closest blkg if blkg_create() fails as it walks
// down from root.
fn blkg_lookup_create(blkcg: *mut blkcg, disk: *mut gendisk) -> *mut blkcg_gq {
    let q: *mut request_queue = unsafe { (*disk).queue };
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    rcu_read_lock();
    blkg = blkg_lookup(blkcg, q);
    if !::slate_support::opaque_is_null(blkg) {
        let __v0: bool = if blkcg != core::ptr::addr_of_mut!(blkcg_root) {
            let mut __v1: *mut blkcg_gq;
            let mut __v2: *mut blkcg_gq;
            if !(__native_word__9!()
                || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_665() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v2 = unsafe {
                core::ptr::read_volatile(
                    core::ptr::addr_of_mut!((*blkcg).blkg_hint) as *const *mut blkcg_gq,
                )
            };
            let __UNIQUE_ID_rcu_664: *mut blkcg_gq = __v2;
            RCU_LOCKDEP_WARN!(!(0i32 != 0i32 || rcu_read_lock_held() != 0));
            __v1 = __UNIQUE_ID_rcu_664;
            blkg != __v1
        } else {
            false
        };
        if __v0 {
            disable_context_analysis!();
            let _r_a_p__v: u64 = blkg as u64;
            if false && _r_a_p__v == 0 {
                if !(__native_word__9!()
                    || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                        == ((const { core::mem::size_of::<i64>() }) as u64)) {
                    unsafe { __compiletime_assert_666() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                unsafe {
                    __WRITE_ONCE__9!((*blkcg).blkg_hint, _r_a_p__v as *mut blkcg_gq);
                }
            } else {
                kcsan_release!();
                if !__native_word__9!() {
                    unsafe { __compiletime_assert_667() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                unsafe {
                    core::arch::asm!("", options(nostack, att_syntax));
                }
                if !(__native_word__9!()
                    || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                        == ((const { core::mem::size_of::<i64>() }) as u64)) {
                    unsafe { __compiletime_assert_668() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                unsafe {
                    __WRITE_ONCE__9!(
                        *core::ptr::addr_of_mut!((*blkcg).blkg_hint),
                        RCU_INITIALIZER!(_r_a_p__v as *mut blkcg_gq)
                    );
                }
            }
        }
        rcu_read_unlock();
        return blkg;
    }
    rcu_read_unlock();
    // Create blkgs walking down from blkcg_root to @blkcg, so that all
    // non-root blkgs have access to their parents.  Returns the closest
    // blkg to the intended blkg should blkg_create() fail.
    loop {
        let mut pos: *mut blkcg = blkcg;
        let mut parent: *mut blkcg = blkcg_parent(blkcg);
        let mut ret_blkg: *mut blkcg_gq = unsafe { (*q).root_blkg };
        while !::slate_support::opaque_is_null(parent) {
            blkg = blkg_lookup(parent, q);
            if !::slate_support::opaque_is_null(blkg) {
                // remember closest blkg
                ret_blkg = blkg;
                break;
            }
            pos = parent;
            parent = blkcg_parent(parent);
        }
        blkg = blkg_create(pos, disk, core::ptr::null_mut::<blkcg_gq>());
        if IS_ERR(blkg as *const ()) {
            blkg = ret_blkg;
            break;
        }
        if pos == blkcg {
            break;
        }
    }
    blkg
}

fn blkg_destroy(blkg: *mut blkcg_gq) {
    let blkcg: *mut blkcg = unsafe { (*blkg).blkcg };
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*(*blkg).q).queue_lock));
        lockdep_assert_held!(core::ptr::addr_of_mut!((*blkcg).lock));
    }
    // blkg stays on the queue list until blkg_free_workfn(), see details in
    // blkg_free_workfn(), hence this function can be called from
    // blkcg_destroy_blkgs() first and again from blkg_destroy_all() before
    // blkg_free_workfn().
    if hlist_unhashed(
        unsafe { core::ptr::addr_of_mut!((*blkg).blkcg_node) as *const hlist_node },
    ) != 0 {
        return;
    }
    for i in 0..BLKCG_MAX_POLS {
        let pol: *mut blkcg_policy = unsafe { blkcg_policy.0[i as usize] };
        if !::slate_support::opaque_is_null(
            unsafe { *(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize) },
        )
            && unsafe {
                (*(*(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize))).online
            } {
            unsafe {
                (*(*(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize))).online = false;
            }
            if (unsafe { (*pol).pd_offline_fn }) != None {
                unsafe {
                    (*pol).pd_offline_fn
                        .unwrap()(*(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize))
                };
            }
        }
    }
    unsafe {
        (*blkg).online = false;
    }
    unsafe {
        radix_tree_delete(
            core::ptr::addr_of_mut!((*blkcg).blkg_tree),
            (*(*blkg).q).id as u64,
        )
    };
    hlist_del_init_rcu(unsafe { core::ptr::addr_of_mut!((*blkg).blkcg_node) });
    // Both setting lookup hint to and clearing it from @blkg are done
    // under queue_lock.  If it's not pointing to @blkg now, it never
    // will.  Hint assignment itself can race safely.
    let mut __v1: *mut blkcg_gq;
    disable_context_analysis!();
    let mut __v2: *mut blkcg_gq;
    let mut __v3: *mut blkcg_gq;
    if !(__native_word__9!()
        || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_670() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v3 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*blkcg).blkg_hint) as *const *mut blkcg_gq,
        )
    };
    let __UNIQUE_ID_rcu_669: *mut blkcg_gq = __v3;
    __v2 = __UNIQUE_ID_rcu_669;
    __v1 = __v2;
    if __v1 == blkg {
        disable_context_analysis!();
        let _r_a_p__v: u64 = 0;
        if true && _r_a_p__v == 0 {
            if !(__native_word__9!()
                || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_671() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            unsafe {
                __WRITE_ONCE__9!((*blkcg).blkg_hint, _r_a_p__v as *mut blkcg_gq);
            }
        } else {
            kcsan_release!();
            if !__native_word__9!() {
                unsafe { __compiletime_assert_672() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            }
            if !(__native_word__9!()
                || ((const { core::mem::size_of::<*mut blkcg_gq>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_673() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            unsafe {
                __WRITE_ONCE__9!(
                    *core::ptr::addr_of_mut!((*blkcg).blkg_hint),
                    RCU_INITIALIZER!(_r_a_p__v as *mut blkcg_gq)
                );
            }
        }
    }
    // Put the reference taken at the time of creation so that when all
    // queues are gone, group can be destroyed.
    percpu_ref_kill(unsafe { core::ptr::addr_of_mut!((*blkg).refcnt) });
}

fn blkg_destroy_all(disk: *mut gendisk) {
    let q: *mut request_queue = unsafe { (*disk).queue };
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    let mut count: i32 = BLKG_DESTROY_BATCH_SIZE;
    '__slate_break_4: loop {
        unsafe { mutex_lock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
        spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
        blkg = unsafe { list_first_entry__8!(core::ptr::addr_of_mut!((*q).blkg_list)) };
        while (unsafe {
            list_entry_is_head!(blkg, core::ptr::addr_of_mut!((*q).blkg_list), q_node)
        }) == 0 {
            let blkcg: *mut blkcg = unsafe { (*blkg).blkcg };
            if hlist_unhashed(
                unsafe {
                    core::ptr::addr_of_mut!((*blkg).blkcg_node) as *const hlist_node
                },
            ) == 0 {
                spin_lock(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
                blkg_destroy(blkg);
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
                // in order to avoid holding the spin lock for too long, release
                // it when a batch of blkgs are destroyed.
                let __v2: i32 = count.wrapping_sub(1);
                count = __v2;
                if __v2 == 0 {
                    count = BLKG_DESTROY_BATCH_SIZE;
                    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
                    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
                    cond_resched!();
                    continue '__slate_break_4;
                }
            }
            blkg = list_next_entry__8!(blkg, q_node);
        }
        break '__slate_break_4;
    }
    // Mark policy deactivated since policy offline has been done, and
    // the free is scheduled, so future blkcg_deactivate_policy() can
    // be bypassed
    for i in 0..BLKCG_MAX_POLS {
        let pol: *mut blkcg_policy = unsafe { blkcg_policy.0[i as usize] };
        if !::slate_support::opaque_is_null(pol) {
            unsafe {
                __clear_bit!((*pol).plid, (*q).blkcg_pols.as_mut_ptr());
            }
        }
    }
    unsafe {
        (*q).root_blkg = core::ptr::null_mut::<blkcg_gq>();
    }
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
    unsafe { wake_up_var(core::ptr::addr_of_mut!((*q).root_blkg) as *mut ()) };
}

fn blkg_iostat_set(dst: *mut blkg_iostat, src: *mut blkg_iostat) {
    for i in 0..BLKG_IOSTAT_NR as i32 {
        unsafe {
            *(*dst).bytes.as_mut_ptr().wrapping_offset(i as isize) = *(*src).bytes
                .as_mut_ptr()
                .wrapping_offset(i as isize);
            *(*dst).ios.as_mut_ptr().wrapping_offset(i as isize) = *(*src).ios
                .as_mut_ptr()
                .wrapping_offset(i as isize);
        }
    }
}

fn __blkg_clear_stat(bis: *mut blkg_iostat_set) {
    let mut cur: blkg_iostat = blkg_iostat {
        bytes: [0u64; 3],
        ..blkg_iostat::ZERO
    };
    let mut flags: u64 = 0;
    flags = u64_stats_update_begin_irqsave(
        unsafe { core::ptr::addr_of_mut!((*bis).sync) },
    );
    blkg_iostat_set(
        unsafe { core::ptr::addr_of_mut!((*bis).cur) },
        core::ptr::addr_of_mut!(cur),
    );
    blkg_iostat_set(
        unsafe { core::ptr::addr_of_mut!((*bis).last) },
        core::ptr::addr_of_mut!(cur),
    );
    u64_stats_update_end_irqrestore(
        unsafe { core::ptr::addr_of_mut!((*bis).sync) },
        flags,
    );
}

fn blkg_clear_stat(blkg: *mut blkcg_gq) {
    let mut cpu: i32 = 0;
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
        let mut __v0: *mut blkg_iostat_set;
        __verify_pcpu_ptr__13!();
        __v0 = unsafe {
            ((((*blkg).iostat_cpu as u64) as *mut blkg_iostat_set) as u64)
                .wrapping_add(per_cpu_offset!(cpu)) as *mut blkg_iostat_set
        };
        let s: *mut blkg_iostat_set = __v0;
        __blkg_clear_stat(s);
        cpu = cpu.wrapping_add(1);
    }
    __blkg_clear_stat(unsafe { core::ptr::addr_of_mut!((*blkg).iostat) });
}

#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_reset_stats")]
extern "C" fn blkcg_reset_stats(
    css: *mut cgroup_subsys_state,
    cftype: *mut cftype,
    val: u64,
) -> i32 {
    let blkcg: *mut blkcg = css_to_blkcg(css);
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    let __ret_do_once: bool = true;
    let mut __v0: i64;
    let __ret_cond: bool = __ret_do_once;
    let mut __ret_once: bool = false;
    if unlikely__2!(__ret_cond) != 0 && unlikely__2!(!unsafe { __already_done }) != 0 {
        unsafe {
            __already_done = true;
        }
        __ret_once = true;
    }
    __v0 = __ret_once as i64;
    if __v0 != 0 {
        unsafe {
            printk_index_wrap!(
                c"\x016blkio.%s is deprecated\n".as_ptr() as *mut u8,
                (*cftype).name.as_mut_ptr()
            );
        }
    }
    __ret_do_once as i64;
    unsafe { mutex_lock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
    // Note that stat reset is racy - it doesn't synchronize against
    // stat updates.  This is a debug feature which shouldn't exist
    // anyway.  If you get hit by a race, retry.
    blkg = unsafe {
        hlist_entry_safe!((*core::ptr::addr_of_mut!((*blkcg).blkg_list)).first)
    };
    while !::slate_support::opaque_is_null(blkg) {
        blkg_clear_stat(blkg);
        for i in 0..BLKCG_MAX_POLS {
            let pol: *mut blkcg_policy = unsafe { blkcg_policy.0[i as usize] };
            if !::slate_support::opaque_is_null(
                unsafe { *(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize) },
            ) && (unsafe { (*pol).pd_reset_stats_fn }) != None {
                unsafe {
                    (*pol).pd_reset_stats_fn
                        .unwrap()(*(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize))
                };
            }
        }
        blkg = unsafe { hlist_entry_safe!((*blkg).blkcg_node.next) };
    }
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
    0
}

#[unsafe(link_section = ".data..once")]
static mut __already_done: bool = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
extern "C" fn blkg_dev_name(blkg: *mut blkcg_gq) -> *const u8 {
    if ::slate_support::opaque_is_null(unsafe { (*(*blkg).q).disk }) {
        return core::ptr::null::<u8>();
    }
    unsafe { bdi_dev_name((*(*(*blkg).q).disk).bdi) }
}

// blkcg_print_blkgs - helper for printing per-blkg data
// @sf: seq_file to print to
// @blkcg: blkcg of interest
// @prfill: fill function to print out a blkg
// @pol: policy in question
// @data: data to be passed to @prfill
// @show_total: to print out sum of prfill return values or not
//
// This function invokes @prfill on each blkg of @blkcg if pd for the
// policy specified by @pol exists.  @prfill is invoked with @sf, the
// policy data and @data under RCU read lock.  If @show_total is %true, the
// sum of the return values from @prfill is printed with "Total" label at the
// end.
//
// This is to be used to construct print functions for
// cftype->read_seq_string method.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkcg_print_blkgs_678: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut seq_file, *mut blkcg, Option<unsafe extern "C" fn(*mut seq_file, *mut blkg_policy_data, i32) -> u64>, *const blkcg_policy, i32, bool)>, *mut ()>(
        Some(blkcg_print_blkgs),
    )
};

/// __blkg_prfill_u64 - prfill helper for a single u64 value
/// @sf: seq_file to print to
/// @pd: policy private data of interest
/// @v: value to print
///
/// Print @v to @sf for the device associated with @pd.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.__blkg_prfill_u64")]
extern "C" fn __blkg_prfill_u64(
    sf: *mut seq_file,
    pd: *mut blkg_policy_data,
    v: u64,
) -> u64 {
    let dname: *const u8 = blkg_dev_name(unsafe { (*pd).blkg });
    if ::slate_support::opaque_is_null(dname) {
        return 0;
    }
    unsafe { seq_printf(sf, c"%s %llu\n".as_ptr() as *const u8, dname, v as u64) };
    v
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___blkg_prfill_u64_679: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut seq_file, *mut blkg_policy_data, u64) -> u64>, *mut ()>(
        Some(__blkg_prfill_u64),
    )
};

/// blkg_conf_init - initialize a blkg_conf_ctx
/// @ctx: blkg_conf_ctx to initialize
/// @input: input string
///
/// Initialize @ctx which can be used to parse blkg config input string @input.
/// Once initialized, @ctx can be used with blkg_conf_open_bdev() and
/// blkg_conf_prep().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkg_conf_init")]
extern "C" fn blkg_conf_init(ctx: *mut blkg_conf_ctx, input: *mut u8) {
    let mut __slate_compound_0: blkg_conf_ctx = unsafe { core::mem::zeroed() };
    unsafe {
        *ctx = *{
            __slate_compound_0 = blkg_conf_ctx {
                input: input,
                ..blkg_conf_ctx::ZERO
            };
            core::ptr::addr_of_mut!(__slate_compound_0)
        };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkg_conf_init_680: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut blkg_conf_ctx, *mut u8)>, *mut ()>(
        Some(blkg_conf_init),
    )
};

/// blkg_conf_open_bdev - parse and open bdev for per-blkg config update
/// @ctx: blkg_conf_ctx initialized with blkg_conf_init()
///
/// Parse the device node prefix part, MAJ:MIN, of per-blkg config update from
/// @ctx->input and get and store the matching bdev in @ctx->bdev. @ctx->body is
/// set to point past the device node prefix.
///
/// Returns: -errno on error.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkg_conf_open_bdev")]
extern "C" fn blkg_conf_open_bdev(ctx: *mut blkg_conf_ctx) -> i32 {
    let mut input: *mut u8 = unsafe { (*ctx).input };
    let mut major: u32 = 0;
    let mut minor: u32 = 0;
    let mut bdev: *mut block_device = core::ptr::null_mut();
    let mut key_len: i32 = 0;
    let mut __v0: i64;
    let __ret_warn_on: i32 = !::slate_support::opaque_is_null(unsafe { (*ctx).bdev })
        as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "681: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 681b - ., 3; .popsection\n# {0}",
                const 681i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_blkg_conf_open_bdev_1,
                sym __slate_asm_string_blkg_conf_open_bdev_2,
                const 787i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "682: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 682b - ., 4; .popsection\n# {0}",
                const 682i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EINVAL.wrapping_neg();
    }
    if (unsafe {
        sscanf(
            input as *const u8,
            c"%u:%u%n".as_ptr() as *const u8,
            core::ptr::addr_of_mut!(major),
            core::ptr::addr_of_mut!(minor),
            core::ptr::addr_of_mut!(key_len),
        )
    }) != 2 {
        return EINVAL.wrapping_neg();
    }
    input = input.wrapping_offset(key_len as isize);
    if !unsafe { isspace!(*input) } {
        return EINVAL.wrapping_neg();
    }
    input = unsafe { skip_spaces(input as *const u8) };
    bdev = unsafe { blkdev_get_no_open(MKDEV!(major, minor), false) };
    if ::slate_support::opaque_is_null(bdev) {
        return ENODEV.wrapping_neg();
    }
    if bdev_is_partition(bdev) {
        unsafe { blkdev_put_no_open(bdev) };
        return ENODEV.wrapping_neg();
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*(*bdev).bd_queue).rq_qos_mutex)) };
    if !unsafe { disk_live((*bdev).bd_disk) } {
        unsafe { blkdev_put_no_open(bdev) };
        unsafe {
            mutex_unlock(core::ptr::addr_of_mut!((*(*bdev).bd_queue).rq_qos_mutex))
        };
        return ENODEV.wrapping_neg();
    }
    unsafe {
        (*ctx).body = input;
        (*ctx).bdev = bdev;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkg_conf_open_bdev_683: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut blkg_conf_ctx) -> i32>, *mut ()>(
        Some(blkg_conf_open_bdev),
    )
};

/// blkg_conf_prep - parse and prepare for per-blkg config update
/// @blkcg: target block cgroup
/// @pol: target policy
/// @ctx: blkg_conf_ctx initialized with blkg_conf_init()
///
/// Parse per-blkg config update from @ctx->input and initialize @ctx
/// accordingly. On success, @ctx->body points to the part of @ctx->input
/// following MAJ:MIN, @ctx->bdev points to the target block device and
/// @ctx->blkg to the blkg being configured.
///
/// blkg_conf_open_bdev() must be called on @ctx beforehand. On success, this
/// function returns with queue lock held and must be followed by
/// blkg_conf_close_bdev().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkg_conf_prep")]
extern "C" fn blkg_conf_prep(
    blkcg: *mut blkcg,
    pol: *const blkcg_policy,
    ctx: *mut blkg_conf_ctx,
) -> i32 {
    let mut disk: *mut gendisk = core::ptr::null_mut();
    let mut q: *mut request_queue = core::ptr::null_mut();
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    let mut ret: i32 = 0;
    let mut __v0: i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(unsafe { (*ctx).bdev })
        as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "684: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 684b - ., 3; .popsection\n# {0}",
                const 684i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_blkg_conf_prep_1,
                sym __slate_asm_string_blkg_conf_prep_2,
                const 842i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "685: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 685b - ., 4; .popsection\n# {0}",
                const 685i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EINVAL.wrapping_neg();
    }
    disk = unsafe { (*(*ctx).bdev).bd_disk };
    q = unsafe { (*disk).queue };
    // Prevent concurrent with blkcg_deactivate_policy()
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
    '__slate_break_3: {
        if !blkcg_policy_enabled(q, pol) {
            ret = EOPNOTSUPP.wrapping_neg();
        } else {
            blkg = blkg_lookup(blkcg, q);
            '__slate_break_4: {
                if ::slate_support::opaque_is_null(blkg) {
                    // Create blkgs walking down from blkcg_root to @blkcg, so that all
                    // non-root blkgs have access to their parents.
                    loop {
                        let mut pos: *mut blkcg = blkcg;
                        let mut parent: *mut blkcg = core::ptr::null_mut();
                        let mut new_blkg: *mut blkcg_gq = core::ptr::null_mut();
                        parent = blkcg_parent(blkcg);
                        while !::slate_support::opaque_is_null(parent)
                            && ::slate_support::opaque_is_null(blkg_lookup(parent, q)) {
                            pos = parent;
                            parent = blkcg_parent(parent);
                        }
                        // Drop locks to do new blkg allocation with GFP_KERNEL.
                        spin_unlock_irq(
                            unsafe { core::ptr::addr_of_mut!((*q).queue_lock) },
                        );
                        new_blkg = blkg_alloc(pos, disk, GFP_NOIO!());
                        if unlikely__2!(new_blkg.is_null()) != 0 {
                            ret = ENOMEM.wrapping_neg();
                            break '__slate_break_3;
                        }
                        if (unsafe { radix_tree_preload(GFP_KERNEL!()) }) != 0 {
                            blkg_free(new_blkg);
                            ret = ENOMEM.wrapping_neg();
                            break '__slate_break_3;
                        }
                        spin_lock_irq(
                            unsafe { core::ptr::addr_of_mut!((*q).queue_lock) },
                        );
                        if !blkcg_policy_enabled(q, pol) {
                            blkg_free(new_blkg);
                            ret = EOPNOTSUPP.wrapping_neg();
                            break '__slate_break_4;
                        }
                        blkg = blkg_lookup(pos, q);
                        if !::slate_support::opaque_is_null(blkg) {
                            blkg_free(new_blkg);
                        } else {
                            blkg = blkg_create(pos, disk, new_blkg);
                            if IS_ERR(blkg as *const ()) {
                                ret = PTR_ERR(blkg as *const ()) as i32;
                                break '__slate_break_4;
                            }
                        }
                        radix_tree_preload_end();
                        if pos == blkcg {
                            break;
                        }
                    }
                }
                unsafe { mutex_unlock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
                unsafe {
                    (*ctx).blkg = blkg;
                }
                return 0;
            }
            radix_tree_preload_end();
        }
        spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
    // If queue was bypassing, we should retry.  Do so after a
    // short msleep().  It isn't strictly necessary but queue
    // can be bypassing for some time and it's always nice to
    // avoid busy looping.
    if ret == EBUSY.wrapping_neg() {
        unsafe { msleep(10u32) };
        ret = restart_syscall();
    }
    ret
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkg_conf_prep_686: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut blkcg, *const blkcg_policy, *mut blkg_conf_ctx) -> i32>, *mut ()>(
        Some(blkg_conf_prep),
    )
};

/// blkg_conf_unprep - counterpart of blkg_conf_prep()
/// @ctx: blkg_conf_ctx initialized with blkg_conf_init()
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkg_conf_unprep")]
extern "C" fn blkg_conf_unprep(ctx: *mut blkg_conf_ctx) {
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(unsafe { (*ctx).blkg })
        as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "687: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 687b - ., 3; .popsection\n# {0}",
                const 687i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_blkg_conf_unprep_0,
                sym __slate_asm_string_blkg_conf_unprep_1,
                const 946i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "688: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 688b - ., 4; .popsection\n# {0}",
                const 688i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    spin_unlock_irq(
        unsafe { core::ptr::addr_of_mut!((*(*(*(*ctx).bdev).bd_disk).queue).queue_lock) },
    );
    unsafe {
        (*ctx).blkg = core::ptr::null_mut::<blkcg_gq>();
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkg_conf_unprep_689: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut blkg_conf_ctx)>, *mut ()>(
        Some(blkg_conf_unprep),
    )
};

/// blkg_conf_close_bdev - counterpart of blkg_conf_open_bdev()
/// @ctx: blkg_conf_ctx initialized with blkg_conf_init()
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkg_conf_close_bdev")]
extern "C" fn blkg_conf_close_bdev(ctx: *mut blkg_conf_ctx) {
    unsafe {
        mutex_unlock(core::ptr::addr_of_mut!((*(*(*ctx).bdev).bd_queue).rq_qos_mutex))
    };
    unsafe { blkdev_put_no_open((*ctx).bdev) };
    unsafe {
        (*ctx).body = core::ptr::null_mut::<u8>();
        (*ctx).bdev = core::ptr::null_mut::<block_device>();
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkg_conf_close_bdev_690: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut blkg_conf_ctx)>, *mut ()>(
        Some(blkg_conf_close_bdev),
    )
};

fn blkg_iostat_add(dst: *mut blkg_iostat, src: &blkg_iostat) {
    for i in 0..BLKG_IOSTAT_NR as i32 {
        unsafe {
            *(*dst).bytes.as_mut_ptr().wrapping_offset(i as isize) = (*(*dst).bytes
                    .as_mut_ptr()
                    .wrapping_offset(i as isize))
                .wrapping_add(
                    *((*src).bytes.as_ptr() as *mut u64).wrapping_offset(i as isize),
                );
            *(*dst).ios.as_mut_ptr().wrapping_offset(i as isize) = (*(*dst).ios
                    .as_mut_ptr()
                    .wrapping_offset(i as isize))
                .wrapping_add(
                    *((*src).ios.as_ptr() as *mut u64).wrapping_offset(i as isize),
                );
        }
    }
}

fn blkg_iostat_sub(dst: &mut blkg_iostat, src: *mut blkg_iostat) {
    for i in 0..BLKG_IOSTAT_NR as i32 {
        unsafe {
            *(*dst).bytes.as_mut_ptr().wrapping_offset(i as isize) = (*(*dst).bytes
                    .as_mut_ptr()
                    .wrapping_offset(i as isize))
                .wrapping_sub(*(*src).bytes.as_mut_ptr().wrapping_offset(i as isize));
            *(*dst).ios.as_mut_ptr().wrapping_offset(i as isize) = (*(*dst).ios
                    .as_mut_ptr()
                    .wrapping_offset(i as isize))
                .wrapping_sub(*(*src).ios.as_mut_ptr().wrapping_offset(i as isize));
        }
    }
}

fn blkcg_iostat_update(
    blkg: *mut blkcg_gq,
    cur: *mut blkg_iostat,
    last: *mut blkg_iostat,
) {
    let mut delta: blkg_iostat = blkg_iostat::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(delta) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 48usize) };
    }
    let mut flags: u64 = 0;
    // propagate percpu delta to global
    flags = u64_stats_update_begin_irqsave(
        unsafe { core::ptr::addr_of_mut!((*blkg).iostat.sync) },
    );
    blkg_iostat_set(core::ptr::addr_of_mut!(delta), cur);
    blkg_iostat_sub(&mut delta, last);
    blkg_iostat_add(unsafe { core::ptr::addr_of_mut!((*blkg).iostat.cur) }, &delta);
    blkg_iostat_add(last, &delta);
    u64_stats_update_end_irqrestore(
        unsafe { core::ptr::addr_of_mut!((*blkg).iostat.sync) },
        flags,
    );
}

#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_rstat_flush")]
extern "C" fn blkcg_rstat_flush(css: *mut cgroup_subsys_state, cpu: i32) {
    // Root-level stats are sourced from system-wide IO stats
    if !::slate_support::opaque_is_null(cgroup_parent(unsafe { (*css).cgroup })) {
        __blkcg_rstat_flush(css_to_blkcg(css), cpu);
    }
}

/// We source root cgroup stats from the system-wide stats to avoid
/// tracking the same information twice and incurring overhead when no
/// cgroups are defined. For that reason, css_rstat_flush in
/// blkcg_print_stat does not actually fill out the iostat in the root
/// cgroup's blkcg_gq.
///
/// However, we would like to re-use the printing code between the root and
/// non-root cgroups to the extent possible. For that reason, we simulate
/// flushing the root cgroup's stats by explicitly filling in the iostat
/// with disk level statistics.
fn blkcg_fill_root_iostats() {
    let mut iter: class_dev_iter = class_dev_iter::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(iter) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut dev: *mut device = core::ptr::null_mut();
    unsafe {
        class_dev_iter_init(
            core::ptr::addr_of_mut!(iter),
            core::ptr::addr_of!(block_class),
            core::ptr::null::<device>(),
            core::ptr::addr_of!(disk_type),
        )
    };
    loop {
        let __v3: *mut device = unsafe {
            class_dev_iter_next(core::ptr::addr_of_mut!(iter))
        };
        dev = __v3;
        if ::slate_support::opaque_is_null(__v3) {
            break;
        }
        let bdev: *mut block_device = dev_to_bdev!(dev);
        let blkg: *mut blkcg_gq = unsafe { (*(*(*bdev).bd_disk).queue).root_blkg };
        let mut tmp: blkg_iostat = blkg_iostat::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp) as *mut _) as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 48usize)
            };
        }
        let mut cpu: i32 = 0;
        let mut flags: u64 = 0;
        unsafe {
            memset(
                core::ptr::addr_of_mut!(tmp) as *mut (),
                0i32,
                core::mem::size_of::<blkg_iostat>() as u64,
            )
        };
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
            let mut cpu_dkstats: *mut disk_stats = core::ptr::null_mut();
            let mut __v1: *mut disk_stats;
            __verify_pcpu_ptr__7!();
            __v1 = unsafe {
                ((((*bdev).bd_stats as u64) as *mut disk_stats) as u64)
                    .wrapping_add(per_cpu_offset!(cpu)) as *mut disk_stats
            };
            cpu_dkstats = __v1;
            tmp.ios[0] = tmp.ios[0]
                .wrapping_add(
                    unsafe {
                        *(*cpu_dkstats).ios
                            .as_mut_ptr()
                            .wrapping_offset((STAT_READ as i32) as isize)
                    },
                );
            tmp.ios[1] = tmp.ios[1]
                .wrapping_add(
                    unsafe {
                        *(*cpu_dkstats).ios
                            .as_mut_ptr()
                            .wrapping_offset((STAT_WRITE as i32) as isize)
                    },
                );
            tmp.ios[2] = tmp.ios[2]
                .wrapping_add(
                    unsafe {
                        *(*cpu_dkstats).ios
                            .as_mut_ptr()
                            .wrapping_offset((STAT_DISCARD as i32) as isize)
                    },
                );
            // convert sectors to bytes
            tmp.bytes[0] = tmp.bytes[0]
                .wrapping_add(
                    (unsafe {
                        *(*cpu_dkstats).sectors
                            .as_mut_ptr()
                            .wrapping_offset((STAT_READ as i32) as isize)
                    }) << 9i32,
                );
            tmp.bytes[1] = tmp.bytes[1]
                .wrapping_add(
                    (unsafe {
                        *(*cpu_dkstats).sectors
                            .as_mut_ptr()
                            .wrapping_offset((STAT_WRITE as i32) as isize)
                    }) << 9i32,
                );
            tmp.bytes[2] = tmp.bytes[2]
                .wrapping_add(
                    (unsafe {
                        *(*cpu_dkstats).sectors
                            .as_mut_ptr()
                            .wrapping_offset((STAT_DISCARD as i32) as isize)
                    }) << 9i32,
                );
            cpu = cpu.wrapping_add(1);
        }
        flags = u64_stats_update_begin_irqsave(
            unsafe { core::ptr::addr_of_mut!((*blkg).iostat.sync) },
        );
        blkg_iostat_set(
            unsafe { core::ptr::addr_of_mut!((*blkg).iostat.cur) },
            core::ptr::addr_of_mut!(tmp),
        );
        u64_stats_update_end_irqrestore(
            unsafe { core::ptr::addr_of_mut!((*blkg).iostat.sync) },
            flags,
        );
    }
    unsafe { class_dev_iter_exit(core::ptr::addr_of_mut!(iter)) };
}

fn blkcg_print_one_stat(blkg: *mut blkcg_gq, s: *mut seq_file) {
    let bis: *mut blkg_iostat_set = unsafe { core::ptr::addr_of_mut!((*blkg).iostat) };
    let mut rbytes: u64 = 0;
    let mut wbytes: u64 = 0;
    let mut rios: u64 = 0;
    let mut wios: u64 = 0;
    let mut dbytes: u64 = 0;
    let mut dios: u64 = 0;
    let mut dname: *const u8 = core::ptr::null();
    let mut seq: u32 = 0;
    if !unsafe { (*blkg).online } {
        return;
    }
    dname = blkg_dev_name(blkg);
    if ::slate_support::opaque_is_null(dname) {
        return;
    }
    unsafe { seq_printf(s, c"%s ".as_ptr() as *const u8, dname) };
    loop {
        seq = u64_stats_fetch_begin(
            unsafe { core::ptr::addr_of_mut!((*bis).sync) as *const u64_stats_sync },
        );
        rbytes = unsafe {
            *(*bis).cur.bytes
                .as_mut_ptr()
                .wrapping_offset((BLKG_IOSTAT_READ as i32) as isize)
        };
        wbytes = unsafe {
            *(*bis).cur.bytes
                .as_mut_ptr()
                .wrapping_offset((BLKG_IOSTAT_WRITE as i32) as isize)
        };
        dbytes = unsafe {
            *(*bis).cur.bytes
                .as_mut_ptr()
                .wrapping_offset((BLKG_IOSTAT_DISCARD as i32) as isize)
        };
        rios = unsafe {
            *(*bis).cur.ios
                .as_mut_ptr()
                .wrapping_offset((BLKG_IOSTAT_READ as i32) as isize)
        };
        wios = unsafe {
            *(*bis).cur.ios
                .as_mut_ptr()
                .wrapping_offset((BLKG_IOSTAT_WRITE as i32) as isize)
        };
        dios = unsafe {
            *(*bis).cur.ios
                .as_mut_ptr()
                .wrapping_offset((BLKG_IOSTAT_DISCARD as i32) as isize)
        };
        if !u64_stats_fetch_retry(
            unsafe { core::ptr::addr_of_mut!((*bis).sync) as *const u64_stats_sync },
            seq,
        ) {
            break;
        }
    }
    if rbytes != 0 || wbytes != 0 || rios != 0 || wios != 0 {
        unsafe {
            seq_printf(
                s,
                c"rbytes=%llu wbytes=%llu rios=%llu wios=%llu dbytes=%llu dios=%llu"
                    .as_ptr() as *const u8,
                rbytes,
                wbytes,
                rios,
                wios,
                dbytes,
                dios,
            )
        };
    }
    if (unsafe { blkcg_debug_stats })
        && atomic_read(
            unsafe {
                core::ptr::addr_of_mut!((*blkg).use_delay)
                    as *const __SlateRecord_types_h_188
            },
        ) != 0 {
        unsafe {
            seq_printf(
                s,
                c" use_delay=%d delay_nsec=%llu".as_ptr() as *const u8,
                atomic_read(
                    core::ptr::addr_of_mut!((*blkg).use_delay)
                        as *const __SlateRecord_types_h_188,
                ),
                atomic64_read(
                    core::ptr::addr_of_mut!((*blkg).delay_nsec)
                        as *const __SlateRecord_types_h_195,
                ),
            )
        };
    }
    for i in 0..BLKCG_MAX_POLS {
        let pol: *mut blkcg_policy = unsafe { blkcg_policy.0[i as usize] };
        if ::slate_support::opaque_is_null(
            unsafe { *(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize) },
        ) || (unsafe { (*pol).pd_stat_fn }) == None {
            continue;
        }
        unsafe {
            (*pol).pd_stat_fn
                .unwrap()(*(*blkg).pd.as_mut_ptr().wrapping_offset(i as isize), s)
        };
    }
    seq_puts(s, c"\n".as_ptr() as *const u8);
}

#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_print_stat")]
extern "C" fn blkcg_print_stat(sf: *mut seq_file, v: *mut ()) -> i32 {
    let blkcg: *mut blkcg = css_to_blkcg(seq_css(sf));
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(unsafe { (*seq_css(sf)).parent }) {
        blkcg_fill_root_iostats();
    } else {
        unsafe { css_rstat_flush(core::ptr::addr_of_mut!((*blkcg).css)) };
    }
    let mut __UNIQUE_ID_guard_692: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
        unsafe { core::ptr::addr_of_mut!((*blkcg).lock) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_692) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_693: *mut __SlateRecord_spinlock_h_620 = unsafe {
        ((core::ptr::addr_of_mut!((*blkcg).lock) as u64) as *mut ())
            as *mut __SlateRecord_spinlock_h_620
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_693)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    blkg = unsafe {
        hlist_entry_safe!((*core::ptr::addr_of_mut!((*blkcg).blkg_list)).first)
    };
    while !::slate_support::opaque_is_null(blkg) {
        blkcg_print_one_stat(blkg, sf);
        blkg = unsafe { hlist_entry_safe!((*blkg).blkcg_node.next) };
    }
    0
}

/// terminate
static mut blkcg_files: __SlateAlign16<[cftype; 2]> = __SlateAlign16(
    [
        cftype {
            name: *b"stat\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
            seq_show: Some(blkcg_print_stat),
            ..cftype::ZERO
        },
        {
            let mut __t0: cftype = unsafe { core::mem::zeroed() };
            __t0
        },
    ],
);

/// terminate
static mut blkcg_legacy_files: __SlateAlign16<[cftype; 2]> = __SlateAlign16(
    [
        cftype {
            name: *b"reset_stats\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
            write_u64: Some(blkcg_reset_stats),
            ..cftype::ZERO
        },
        {
            let mut __t0: cftype = unsafe { core::mem::zeroed() };
            __t0
        },
    ],
);

// blkcg destruction is a three-stage process.
//
// 1. Destruction starts.  The blkcg_css_offline() callback is invoked
//    which offlines writeback.  Here we tie the next stage of blkg destruction
//    to the completion of writeback associated with the blkcg.  This lets us
//    avoid punting potentially large amounts of outstanding writeback to root
//    while maintaining any ongoing policies.  The next stage is triggered when
//    the nr_cgwbs count goes to zero.
//
// 2. When the nr_cgwbs count goes to zero, blkcg_destroy_blkgs() is called
//    and handles the destruction of blkgs.  Here the css reference held by
//    the blkg is put back eventually allowing blkcg_css_free() to be called.
//    This work may occur in cgwb_release_workfn() on the cgwb_release
//    workqueue.  Any submitted ios that fail to get the blkg ref will be
//    punted to the root_blkg.
//
// 3. Once the blkcg ref count goes to zero, blkcg_css_free() is called.
//    This finally frees the blkcg.
fn blkcg_get_first_blkg(blkcg: *mut blkcg) -> *mut blkcg_gq {
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut::<blkcg_gq>();
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
    if hlist_empty(
        unsafe { core::ptr::addr_of_mut!((*blkcg).blkg_list) as *const hlist_head },
    ) == 0 {
        blkg = unsafe { hlist_entry__4!((*blkcg).blkg_list.first, blkcg_gq) };
        blkg_get(blkg);
    }
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
    blkg
}

/// blkcg_destroy_blkgs - responsible for shooting down blkgs
/// @blkcg: blkcg of interest
///
/// blkgs should be removed while holding both q and blkcg locks.  As blkcg lock
/// is nested inside q lock, this function performs reverse double lock dancing.
/// Destroying the blkgs releases the reference held on the blkcg's css allowing
/// blkcg_css_free to eventually be called.
///
/// This is the blkcg counterpart of ioc_release_fn().
fn blkcg_destroy_blkgs(blkcg: *mut blkcg) {
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    might_sleep!();
    loop {
        let __v1: *mut blkcg_gq = blkcg_get_first_blkg(blkcg);
        blkg = __v1;
        if ::slate_support::opaque_is_null(__v1) {
            break;
        }
        let q: *mut request_queue = unsafe { (*blkg).q };
        spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
        spin_lock(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
        blkg_destroy(blkg);
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
        spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
        blkg_put(blkg);
        cond_resched__7!();
    }
}

/// blkcg_pin_online - pin online state
/// @blkcg_css: blkcg of interest
///
/// While pinned, a blkcg is kept online.  This is primarily used to
/// impedance-match blkg and cgwb lifetimes so that blkg doesn't go offline
/// while an associated cgwb is still active.
#[unsafe(no_mangle)]
extern "C" fn blkcg_pin_online(blkcg_css: *mut cgroup_subsys_state) {
    refcount_inc(
        unsafe { core::ptr::addr_of_mut!((*css_to_blkcg(blkcg_css)).online_pin) },
    );
}

/// blkcg_unpin_online - unpin online state
/// @blkcg_css: blkcg of interest
///
/// This is primarily used to impedance-match blkg and cgwb lifetimes so
/// that blkg doesn't go offline while an associated cgwb is still active.
/// When this count goes to zero, all active cgwbs have finished so the
/// blkcg can continue destruction by calling blkcg_destroy_blkgs().
#[unsafe(no_mangle)]
extern "C" fn blkcg_unpin_online(blkcg_css: *mut cgroup_subsys_state) {
    let mut blkcg: *mut blkcg = css_to_blkcg(blkcg_css);
    loop {
        let mut parent: *mut blkcg = core::ptr::null_mut();
        if !refcount_dec_and_test(
            unsafe { core::ptr::addr_of_mut!((*blkcg).online_pin) },
        ) {
            break;
        }
        parent = blkcg_parent(blkcg);
        blkcg_destroy_blkgs(blkcg);
        blkcg = parent;
        if ::slate_support::opaque_is_null(blkcg) {
            break;
        }
    }
}

/// blkcg_css_offline - cgroup css_offline callback
/// @css: css of interest
///
/// This function is called when @css is about to go away.  Here the cgwbs are
/// offlined first and only once writeback associated with the blkcg has
/// finished do we start step 2 (see above).
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_css_offline")]
extern "C" fn blkcg_css_offline(css: *mut cgroup_subsys_state) {
    // this prevents anyone from attaching or migrating to this blkcg
    wb_blkcg_offline(css);
    // put the base online pin allowing step 2 to be triggered
    blkcg_unpin_online(css);
}

#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_css_free")]
extern "C" fn blkcg_css_free(css: *mut cgroup_subsys_state) {
    let blkcg: *mut blkcg = css_to_blkcg(css);
    // Every blkg holds a reference on this css and drops any delay it
    // still has from pd_free_fn(), so this is expected to be zero.  Should
    // a policy ever leave one behind, drop it here rather than let it pin
    // blkcg_nr_congested and disable the fast path for the rest of the
    // boot.  Nothing can race with us at this point.
    let mut __v0: i64;
    let __ret_warn_on: i32 = (atomic_xchg(
        unsafe { core::ptr::addr_of_mut!((*blkcg).congestion_count) },
        0i32,
    ) > 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "694: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 694b - ., 3; .popsection\n# {0}",
                const 694i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_blkcg_css_free_1,
                sym __slate_asm_string_blkcg_css_free_2,
                const 1363i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "695: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 695b - ., 4; .popsection\n# {0}",
                const 695i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        atomic_dec(core::ptr::addr_of_mut!(blkcg_nr_congested));
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
    list_del(unsafe { core::ptr::addr_of_mut!((*blkcg).all_blkcgs_node) });
    for i in 0..BLKCG_MAX_POLS {
        if !::slate_support::opaque_is_null(
            unsafe { *(*blkcg).cpd.as_mut_ptr().wrapping_offset(i as isize) },
        ) {
            unsafe {
                (*blkcg_policy.0[i as usize]).cpd_free_fn
                    .unwrap()(*(*blkcg).cpd.as_mut_ptr().wrapping_offset(i as isize))
            };
        }
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
    unsafe { free_percpu((*blkcg).lhead as *mut ()) };
    unsafe { kfree(blkcg as *const ()) };
}

#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_css_alloc")]
extern "C" fn blkcg_css_alloc(
    parent_css: *mut cgroup_subsys_state,
) -> *mut cgroup_subsys_state {
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_8: spinlock = unsafe { core::mem::zeroed() };
    let mut blkcg: *mut blkcg = core::ptr::null_mut();
    let mut i: i32 = 0;
    unsafe { mutex_lock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
    '__slate_break_0: {
        if ::slate_support::opaque_is_null(parent_css) {
            blkcg = core::ptr::addr_of_mut!(blkcg_root);
        } else {
            let mut __v1: *mut blkcg;
            let __obj_size: u64 = size_mul(core::mem::size_of::<blkcg>() as u64, 1u64);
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
            __v1 = __v2 as *mut blkcg;
            blkcg = __v1;
            if ::slate_support::opaque_is_null(blkcg) {
                break '__slate_break_0;
            }
        }
        if init_blkcg_llists(blkcg) == 0 {
            '__slate_break_6: {
                i = 0;
                while i < BLKCG_MAX_POLS {
                    let pol: *mut blkcg_policy = unsafe { blkcg_policy.0[i as usize] };
                    let mut cpd: *mut blkcg_policy_data = core::ptr::null_mut();
                    // If the policy hasn't been attached yet, wait for it
                    // to be attached before doing anything else. Otherwise,
                    // check if the policy requires any specific per-cgroup
                    // data: if it does, allocate and initialize it.
                    if !(::slate_support::opaque_is_null(pol)
                        || (unsafe { (*pol).cpd_alloc_fn }) == None) {
                        cpd = unsafe { (*pol).cpd_alloc_fn.unwrap()(GFP_KERNEL!()) };
                        if ::slate_support::opaque_is_null(cpd) {
                            break '__slate_break_6;
                        }
                        unsafe {
                            *(*blkcg).cpd.as_mut_ptr().wrapping_offset(i as isize) = cpd;
                            (*cpd).blkcg = blkcg;
                            (*cpd).plid = i;
                        }
                    }
                    i = i.wrapping_add(1);
                }
                spinlock_check(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
                unsafe {
                    *core::ptr::addr_of_mut!((*blkcg).lock) = *{
                        __slate_compound_8 = spinlock {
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
                        core::ptr::addr_of_mut!(__slate_compound_8)
                    };
                }
                refcount_set(
                    unsafe { core::ptr::addr_of_mut!((*blkcg).online_pin) },
                    1i32,
                );
                unsafe {
                    INIT_RADIX_TREE!(
                        core::ptr::addr_of_mut!((*blkcg).blkg_tree),
                        GFP_NOWAIT!()
                    );
                    INIT_HLIST_HEAD!(core::ptr::addr_of_mut!((*blkcg).blkg_list));
                }
                list_add_tail(
                    unsafe { core::ptr::addr_of_mut!((*blkcg).all_blkcgs_node) },
                    core::ptr::addr_of_mut!(all_blkcgs),
                );
                unsafe { mutex_unlock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
                return unsafe { core::ptr::addr_of_mut!((*blkcg).css) };
            }
            i = i.wrapping_sub(1);
            while i >= 0 {
                if !::slate_support::opaque_is_null(
                    unsafe { *(*blkcg).cpd.as_mut_ptr().wrapping_offset(i as isize) },
                ) {
                    unsafe {
                        (*blkcg_policy.0[i as usize]).cpd_free_fn
                            .unwrap()(
                            *(*blkcg).cpd.as_mut_ptr().wrapping_offset(i as isize),
                        )
                    };
                }
                i = i.wrapping_sub(1);
            }
            unsafe { free_percpu((*blkcg).lhead as *mut ()) };
        }
        if blkcg != core::ptr::addr_of_mut!(blkcg_root) {
            unsafe { kfree(blkcg as *const ()) };
        }
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
    ERR_PTR(ENOMEM.wrapping_neg() as i64) as *mut cgroup_subsys_state
}

#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_css_online")]
extern "C" fn blkcg_css_online(css: *mut cgroup_subsys_state) -> i32 {
    let parent: *mut blkcg = blkcg_parent(css_to_blkcg(css));
    // blkcg_pin_online() is used to delay blkcg offline so that blkgs
    // don't go offline while cgwbs are still active on them.  Pin the
    // parent so that offline always happens towards the root.
    if !::slate_support::opaque_is_null(parent) {
        blkcg_pin_online(unsafe { core::ptr::addr_of_mut!((*parent).css) });
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn blkg_init_queue(q: *mut request_queue) {
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*q).blkg_list) });
    __mutex_init(
        unsafe { core::ptr::addr_of_mut!((*q).blkcg_mutex) },
        c"&q->blkcg_mutex".as_ptr() as *const u8,
        core::ptr::addr_of_mut!(__key__1463),
    );
}

static mut __key__1463: lock_class_key = lock_class_key::ZERO;

#[unsafe(no_mangle)]
extern "C" fn blkcg_exit_disk(disk: *mut gendisk) {
    blkg_destroy_all(disk);
    blk_throtl_exit(disk);
}

#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_exit")]
extern "C" fn blkcg_exit(tsk: *mut task_struct) {
    if !::slate_support::opaque_is_null(unsafe { (*tsk).throttle_disk }) {
        unsafe { put_disk((*tsk).throttle_disk) };
    }
    unsafe {
        (*tsk).throttle_disk = core::ptr::null_mut::<gendisk>();
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_io_cgrp_subsys_697: *mut () = core::ptr::addr_of_mut!(io_cgrp_subsys)
    as *mut ();

// Tear down per-blkg policy data for @pol on @q.
fn blkcg_policy_teardown_pds(q: *mut request_queue, pol: *const blkcg_policy) {
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    blkg = unsafe { list_first_entry__8!(core::ptr::addr_of_mut!((*q).blkg_list)) };
    while (unsafe {
        list_entry_is_head!(blkg, core::ptr::addr_of_mut!((*q).blkg_list), q_node)
    }) == 0 {
        let blkcg: *mut blkcg = unsafe { (*blkg).blkcg };
        let mut pd: *mut blkg_policy_data = core::ptr::null_mut();
        spin_lock(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
        pd = unsafe { *(*blkg).pd.as_mut_ptr().wrapping_offset((*pol).plid as isize) };
        if !::slate_support::opaque_is_null(pd) {
            if (unsafe { (*pd).online }) && (unsafe { (*pol).pd_offline_fn }) != None {
                unsafe { (*pol).pd_offline_fn.unwrap()(pd) };
            }
            unsafe {
                (*pd).online = false;
            }
            unsafe { (*pol).pd_free_fn.unwrap()(pd) };
            if !(__native_word__14!()
                || ((const { core::mem::size_of::<*mut blkg_policy_data>() }) as u64)
                    == ((const { core::mem::size_of::<i64>() }) as u64)) {
                unsafe { __compiletime_assert_698() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            unsafe {
                __WRITE_ONCE__16!(
                    *(*blkg).pd.as_mut_ptr().wrapping_offset((*pol).plid as isize)
                );
            }
        }
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*blkcg).lock) });
        blkg = list_next_entry__8!(blkg, q_node);
    }
}

// blkcg_activate_policy - activate a blkcg policy on a gendisk
// @disk: gendisk of interest
// @pol: blkcg policy to activate
//
// Activate @pol on @disk.  Requires %GFP_KERNEL context.  @disk goes through
// bypass mode to populate its blkgs with policy_data for @pol.
//
// Activation happens with @disk bypassed, so nobody would be accessing blkgs
// from IO path.  Update of each blkg is protected by both queue and blkcg
// locks so that holding either lock and testing blkcg_policy_enabled() is
// always enough for dereferencing policy data.
//
// The caller is responsible for synchronizing [de]activations and policy
// [un]registerations.  Returns 0 on success, -errno on failure.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkcg_activate_policy_702: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut gendisk, *const blkcg_policy) -> i32>, *mut ()>(
        Some(blkcg_activate_policy),
    )
};

/// blkcg_deactivate_policy - deactivate a blkcg policy on a gendisk
/// @disk: gendisk of interest
/// @pol: blkcg policy to deactivate
///
/// Deactivate @pol on @disk.  Follows the same synchronization rules as
/// blkcg_activate_policy().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_deactivate_policy")]
extern "C" fn blkcg_deactivate_policy(disk: *mut gendisk, pol: *const blkcg_policy) {
    let q: *mut request_queue = unsafe { (*disk).queue };
    let mut memflags: u32 = 0;
    if !blkcg_policy_enabled(q, pol) {
        return;
    }
    if queue_is_mq(q) {
        memflags = blk_mq_freeze_queue(q);
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
    unsafe {
        __clear_bit!((*pol).plid, (*q).blkcg_pols.as_mut_ptr());
    }
    blkcg_policy_teardown_pds(q, pol);
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) });
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*q).blkcg_mutex)) };
    if queue_is_mq(q) {
        blk_mq_unfreeze_queue(q, memflags);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkcg_deactivate_policy_703: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut gendisk, *const blkcg_policy)>, *mut ()>(
        Some(blkcg_deactivate_policy),
    )
};

fn blkcg_free_all_cpd(pol: *mut blkcg_policy) {
    let mut blkcg: *mut blkcg = core::ptr::null_mut();
    blkcg = list_first_entry__9!(core::ptr::addr_of_mut!(all_blkcgs));
    while list_entry_is_head!(
        blkcg,
        core::ptr::addr_of_mut!(all_blkcgs),
        all_blkcgs_node
    ) == 0 {
        if !::slate_support::opaque_is_null(
            unsafe { *(*blkcg).cpd.as_mut_ptr().wrapping_offset((*pol).plid as isize) },
        ) {
            unsafe {
                (*pol).cpd_free_fn
                    .unwrap()(
                    *(*blkcg).cpd.as_mut_ptr().wrapping_offset((*pol).plid as isize),
                )
            };
            unsafe {
                *(*blkcg).cpd.as_mut_ptr().wrapping_offset((*pol).plid as isize) = core::ptr::null_mut::<blkcg_policy_data>();
            }
        }
        blkcg = list_next_entry__10!(blkcg, all_blkcgs_node);
    }
}

/// blkcg_policy_register - register a blkcg policy
/// @pol: blkcg policy to register
///
/// Register @pol with blkcg core.  Might sleep and @pol may be modified on
/// successful registration.  Returns 0 on success and -errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_policy_register")]
extern "C" fn blkcg_policy_register(pol: *mut blkcg_policy) -> i32 {
    let mut blkcg: *mut blkcg = core::ptr::null_mut();
    let mut i: i32 = 0;
    let mut ret: i32 = 0;
    // Make sure cpd/pd_alloc_fn and cpd/pd_free_fn in pairs, and policy
    // without pd_alloc_fn/pd_free_fn can't be activated.
    if (((unsafe { (*pol).cpd_alloc_fn }) == None) as i32)
        ^ (((unsafe { (*pol).cpd_free_fn }) == None) as i32) != 0
        || (((unsafe { (*pol).pd_alloc_fn }) == None) as i32)
            ^ (((unsafe { (*pol).pd_free_fn }) == None) as i32) != 0 {
        return EINVAL.wrapping_neg();
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!(blkcg_pol_register_mutex)) };
    unsafe { mutex_lock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
    // find an empty slot
    i = 0;
    while i < BLKCG_MAX_POLS {
        if ::slate_support::opaque_is_null(unsafe { blkcg_policy.0[i as usize] }) {
            break;
        }
        i = i.wrapping_add(1);
    }
    if i >= BLKCG_MAX_POLS {
        printk!(
            c"\x014blkcg_policy_register: BLKCG_MAX_POLS too small\n".as_ptr() as *mut u8
        );
        ret = ENOSPC.wrapping_neg();
    } else {
        // register @pol
        unsafe {
            (*pol).plid = i;
            blkcg_policy.0[(*pol).plid as usize] = pol;
        }
        // allocate and install cpd's
        '__slate_break_2: {
            if (unsafe { (*pol).cpd_alloc_fn }) != None {
                blkcg = list_first_entry__9!(core::ptr::addr_of_mut!(all_blkcgs));
                while list_entry_is_head!(
                    blkcg,
                    core::ptr::addr_of_mut!(all_blkcgs),
                    all_blkcgs_node
                ) == 0 {
                    let mut cpd: *mut blkcg_policy_data = core::ptr::null_mut();
                    cpd = unsafe { (*pol).cpd_alloc_fn.unwrap()(GFP_KERNEL!()) };
                    if ::slate_support::opaque_is_null(cpd) {
                        ret = ENOMEM.wrapping_neg();
                        break '__slate_break_2;
                    }
                    unsafe {
                        *(*blkcg).cpd
                            .as_mut_ptr()
                            .wrapping_offset((*pol).plid as isize) = cpd;
                        (*cpd).blkcg = blkcg;
                        (*cpd).plid = (*pol).plid;
                    }
                    blkcg = list_next_entry__10!(blkcg, all_blkcgs_node);
                }
            }
            unsafe { mutex_unlock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
            // everything is in place, add intf files for the new policy
            if unsafe { (*pol).dfl_cftypes == (*pol).legacy_cftypes } {
                let __ret_warn_on: i32 = ((unsafe {
                    cgroup_add_cftypes(
                        core::ptr::addr_of_mut!(io_cgrp_subsys),
                        (*pol).dfl_cftypes,
                    )
                }) != 0) as i32;
                if unlikely!(__ret_warn_on) != 0 {
                    let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                    unsafe {
                        core::arch::asm!(
                            "704: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 704b - ., 3; .popsection\n# {0}",
                            const 704i32,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                            sym __slate_asm_string_blkcg_policy_register_6,
                            sym __slate_asm_string_blkcg_policy_register_7,
                            const 1796i32,
                            const 2305i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "705: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 705b - ., 4; .popsection\n# {0}",
                            const 705i32,
                            options(nostack, att_syntax),
                        );
                    }
                }
                (__ret_warn_on != 0) as i64;
            } else {
                let __ret_warn_on: i32 = ((unsafe {
                    cgroup_add_dfl_cftypes(
                        core::ptr::addr_of_mut!(io_cgrp_subsys),
                        (*pol).dfl_cftypes,
                    )
                }) != 0) as i32;
                if unlikely!(__ret_warn_on) != 0 {
                    let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                    unsafe {
                        core::arch::asm!(
                            "706: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 706b - ., 3; .popsection\n# {0}",
                            const 706i32,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                            sym __slate_asm_string_blkcg_policy_register_8,
                            sym __slate_asm_string_blkcg_policy_register_9,
                            const 1799i32,
                            const 2305i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "707: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 707b - ., 4; .popsection\n# {0}",
                            const 707i32,
                            options(nostack, att_syntax),
                        );
                    }
                }
                (__ret_warn_on != 0) as i64;
                let __ret_warn_on: i32 = ((unsafe {
                    cgroup_add_legacy_cftypes(
                        core::ptr::addr_of_mut!(io_cgrp_subsys),
                        (*pol).legacy_cftypes,
                    )
                }) != 0) as i32;
                if unlikely!(__ret_warn_on) != 0 {
                    let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                    unsafe {
                        core::arch::asm!(
                            "708: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 708b - ., 3; .popsection\n# {0}",
                            const 708i32,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                            sym __slate_asm_string_blkcg_policy_register_10,
                            sym __slate_asm_string_blkcg_policy_register_11,
                            const 1801i32,
                            const 2305i32,
                            const 16u64,
                            options(nostack, att_syntax),
                        );
                        core::arch::asm!(
                            "709: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 709b - ., 4; .popsection\n# {0}",
                            const 709i32,
                            options(nostack, att_syntax),
                        );
                    }
                }
                (__ret_warn_on != 0) as i64;
            }
            unsafe { mutex_unlock(core::ptr::addr_of_mut!(blkcg_pol_register_mutex)) };
            return 0;
        }
        if (unsafe { (*pol).cpd_free_fn }) != None {
            blkcg_free_all_cpd(pol);
        }
        unsafe {
            blkcg_policy.0[(*pol).plid as usize] = core::ptr::null_mut::<blkcg_policy>();
        }
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(blkcg_pol_register_mutex)) };
    ret
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkcg_policy_register_710: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut blkcg_policy) -> i32>, *mut ()>(
        Some(blkcg_policy_register),
    )
};

/// blkcg_policy_unregister - unregister a blkcg policy
/// @pol: blkcg policy to unregister
///
/// Undo blkcg_policy_register(@pol).  Might sleep.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.blkcg_policy_unregister")]
extern "C" fn blkcg_policy_unregister(pol: *mut blkcg_policy) {
    unsafe { mutex_lock(core::ptr::addr_of_mut!(blkcg_pol_register_mutex)) };
    let mut __v0: i64;
    let __ret_warn_on: i32 = ((unsafe { blkcg_policy.0[(*pol).plid as usize] }) != pol)
        as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "711: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 711b - ., 3; .popsection\n# {0}",
                const 711i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_blkcg_policy_unregister_1,
                sym __slate_asm_string_blkcg_policy_unregister_2,
                const 1828i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "712: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 712b - ., 4; .popsection\n# {0}",
                const 712i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 == 0 {
        // kill the intf files first
        if !::slate_support::opaque_is_null(unsafe { (*pol).dfl_cftypes }) {
            unsafe { cgroup_rm_cftypes((*pol).dfl_cftypes) };
        }
        if !::slate_support::opaque_is_null(unsafe { (*pol).legacy_cftypes }) {
            unsafe { cgroup_rm_cftypes((*pol).legacy_cftypes) };
        }
        // remove cpds and unregister
        unsafe { mutex_lock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
        if (unsafe { (*pol).cpd_free_fn }) != None {
            blkcg_free_all_cpd(pol);
        }
        unsafe {
            blkcg_policy.0[(*pol).plid as usize] = core::ptr::null_mut::<blkcg_policy>();
        }
        unsafe { mutex_unlock(core::ptr::addr_of_mut!(blkcg_pol_mutex)) };
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(blkcg_pol_register_mutex)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_blkcg_policy_unregister_713: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut blkcg_policy)>, *mut ()>(
        Some(blkcg_policy_unregister),
    )
};

/// Scale the accumulated delay based on how long it has been since we updated
/// the delay.  We only call this when we are adding delay, in case it's been a
/// while since we added delay, and when we are checking to see if we need to
/// delay a task, to account for any delays that may have occurred.
fn blkcg_scale_delay(blkg: *mut blkcg_gq, now: u64) {
    let mut old: u64 = atomic64_read(
        unsafe {
            core::ptr::addr_of_mut!((*blkg).delay_start)
                as *const __SlateRecord_types_h_195
        },
    ) as u64;
    // negative use_delay means no scaling, see blkcg_set_delay()
    if atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*blkg).use_delay)
                as *const __SlateRecord_types_h_188
        },
    ) < 0 {
        return;
    }
    // We only want to scale down every second.  The idea here is that we
    // want to delay people for min(delay_nsec, NSEC_PER_SEC) in a certain
    // time window.  We only want to throttle tasks for recent delay that
    // has occurred, in 1 second time windows since that's the maximum
    // things can be throttled.  We save the current delay window in
    // blkg->last_delay so we know what amount is still left to be charged
    // to the blkg from this point onward.  blkg->last_use keeps track of
    // the use_delay counter.  The idea is if we're unthrottling the blkg we
    // are ok with whatever is happening now, and we can take away more of
    // the accumulated delay as we've already throttled enough that
    // everybody is happy with their IO latencies.
    let mut __v0: i32;
    let mut __dummy: u64 = 0;
    let mut __dummy2: u64 = 0;
    core::ptr::addr_of_mut!(__dummy) == core::ptr::addr_of_mut!(__dummy2);
    __v0 = 1;
    let __v1: bool = __v0 != 0 && typecheck__2!(u64) != 0;
    if __v1 && (old.wrapping_add(1000000000).wrapping_sub(now) as i64) < 0
        && atomic64_try_cmpxchg(
            unsafe { core::ptr::addr_of_mut!((*blkg).delay_start) },
            core::ptr::addr_of_mut!(old) as *mut i64,
            now as i64,
        ) {
        let cur: u64 = atomic64_read(
            unsafe {
                core::ptr::addr_of_mut!((*blkg).delay_nsec)
                    as *const __SlateRecord_types_h_195
            },
        ) as u64;
        let mut sub: u64 = unsafe {
            min_t!(u64, (*blkg).last_delay, now.wrapping_sub(old))
        };
        let cur_use: i32 = atomic_read(
            unsafe {
                core::ptr::addr_of_mut!((*blkg).use_delay)
                    as *const __SlateRecord_types_h_188
            },
        );
        // We've been unthrottled, subtract a larger chunk of our
        // accumulated delay.
        if cur_use < unsafe { (*blkg).last_use } {
            sub = max_t__5!(u64, sub, (unsafe { (*blkg).last_delay }) >> 1i32);
        }
        // This shouldn't happen, but handle it anyway.  Our delay_nsec
        // should only ever be growing except here where we subtract out
        // min(last_delay, 1 second), but lord knows bugs happen and I'd
        // rather not end up with negative numbers.
        if unlikely__2!(cur < sub) != 0 {
            atomic64_set(unsafe { core::ptr::addr_of_mut!((*blkg).delay_nsec) }, 0i64);
            unsafe {
                (*blkg).last_delay = 0;
            }
        } else {
            atomic64_sub(
                sub as i64,
                unsafe { core::ptr::addr_of_mut!((*blkg).delay_nsec) },
            );
            unsafe {
                (*blkg).last_delay = cur.wrapping_sub(sub);
            }
        }
        unsafe {
            (*blkg).last_use = cur_use;
        }
    }
}

// This is called when we want to actually walk up the hierarchy and check to
// see if we need to throttle, and then actually throttle if there is some
// accumulated delay.  This should only be called upon return to user space so
// we're not holding some lock that would induce a priority inversion.
fn blkcg_maybe_throttle_blkg(mut blkg: *mut blkcg_gq, use_memdelay: bool) {
    let pflags: u64 = 0;
    let mut clamp: bool = false;
    let now: u64 = blk_time_get_ns();
    let mut exp: u64 = 0;
    let mut delay_nsec: u64 = 0;
    let mut tok: i32 = 0;
    while !::slate_support::opaque_is_null(unsafe { (*blkg).parent }) {
        let use_delay: i32 = atomic_read(
            unsafe {
                core::ptr::addr_of_mut!((*blkg).use_delay)
                    as *const __SlateRecord_types_h_188
            },
        );
        if use_delay != 0 {
            let mut this_delay: u64 = 0;
            blkcg_scale_delay(blkg, now);
            this_delay = atomic64_read(
                unsafe {
                    core::ptr::addr_of_mut!((*blkg).delay_nsec)
                        as *const __SlateRecord_types_h_195
                },
            ) as u64;
            if this_delay > delay_nsec {
                delay_nsec = this_delay;
                clamp = use_delay > 0;
            }
        }
        blkg = unsafe { (*blkg).parent };
    }
    if delay_nsec == 0 {
        return;
    }
    // Let's not sleep for all eternity if we've amassed a huge delay.
    // Swapping or metadata IO can accumulate 10's of seconds worth of
    // delay, and we want userspace to be able to do _something_ so cap the
    // delays at 0.25s. If there's 10's of seconds worth of delay then the
    // tasks will be delayed for 0.25 second for every syscall. If
    // blkcg_set_delay() was used as indicated by negative use_delay, the
    // caller is responsible for regulating the range.
    if clamp {
        delay_nsec = min_t__2!(u64, delay_nsec, 250i64.wrapping_mul(NSEC_PER_MSEC));
    }
    if use_memdelay {
        psi_memstall_enter(&pflags);
    }
    exp = ktime_add_ns!(now, delay_nsec);
    tok = unsafe { io_schedule_prepare() };
    loop {
        debug_normal_state_change!();
        trace_set_current_state__2!(0x00000100i32 | 0x00000002i32);
        unsafe {
            __WRITE_ONCE__4!((*get_current()).__state, 0x00000100i32 | 0x00000002i32);
        }
        if (unsafe {
            schedule_hrtimeout(
                core::ptr::addr_of_mut!(exp) as *mut i64,
                HRTIMER_MODE_ABS,
            )
        }) == 0 {
            break;
        }
        if fatal_signal_pending(get_current()) != 0 {
            break;
        }
    }
    unsafe { io_schedule_finish(tok) };
    if use_memdelay {
        psi_memstall_leave(&pflags);
    }
}

/// blkcg_maybe_throttle_current - throttle the current task if it has been marked
///
/// This is only called if we've been marked with set_notify_resume().  Obviously
/// we can be set_notify_resume() for reasons other than blkcg throttling, so we
/// check to see if current->throttle_disk is set and if not this doesn't do
/// anything.  This should only ever be called by the resume code, it's not meant
/// to be called by people willy-nilly as it will actually do the work to
/// throttle the task if it is setup for throttling.
#[unsafe(no_mangle)]
extern "C" fn blkcg_maybe_throttle_current() {
    let disk: *mut gendisk = unsafe { (*get_current()).throttle_disk };
    let mut blkcg: *mut blkcg = core::ptr::null_mut();
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    let use_memdelay: bool = (unsafe {
        (*get_current()).__slate_bits_1.__get_use_memdelay() as i32
    }) != 0;
    if ::slate_support::opaque_is_null(disk) {
        return;
    }
    unsafe {
        (*get_current()).throttle_disk = core::ptr::null_mut::<gendisk>();
    }
    unsafe { (*get_current()).__slate_bits_1.__set_use_memdelay(0u32) };
    rcu_read_lock();
    blkcg = css_to_blkcg(blkcg_css());
    if !::slate_support::opaque_is_null(blkcg) {
        blkg = blkg_lookup(blkcg, unsafe { (*disk).queue });
        if !::slate_support::opaque_is_null(blkg) {
            if blkg_tryget(blkg) {
                rcu_read_unlock();
                blkcg_maybe_throttle_blkg(blkg, use_memdelay);
                blkg_put(blkg);
                unsafe { put_disk(disk) };
                return;
            }
        }
    }
    rcu_read_unlock();
    unsafe { put_disk(disk) };
}

/// blkcg_schedule_throttle - this task needs to check for throttling
/// @disk: disk to throttle
/// @use_memdelay: do we charge this to memory delay for PSI
///
/// This is called by the IO controller when we know there's delay accumulated
/// for the blkg for this task.  We do not pass the blkg because there are places
/// we call this that may not have that information, the swapping code for
/// instance will only have a block_device at that point.  This set's the
/// notify_resume for the task to check and see if it requires throttling before
/// returning to user space.
///
/// We will only schedule once per syscall.  You can call this over and over
/// again and it will only do the check once upon return to user space, and only
/// throttle once.  If the task needs to be throttled again it'll need to be
/// re-set at the next time we see the task.
#[unsafe(no_mangle)]
extern "C" fn blkcg_schedule_throttle(disk: *mut gendisk, use_memdelay: bool) {
    if unlikely!((unsafe { (*get_current()).flags }) & (PF_KTHREAD as u32)) != 0 {
        return;
    }
    if (unsafe { (*get_current()).throttle_disk }) != disk {
        if (unsafe { test_bit!(2i32, core::ptr::addr_of_mut!((*disk).state)) }) != 0 {
            return;
        }
        unsafe { get_device(disk_to_dev!(disk)) };
        if !::slate_support::opaque_is_null(unsafe { (*get_current()).throttle_disk }) {
            unsafe { put_disk((*get_current()).throttle_disk) };
        }
        unsafe {
            (*get_current()).throttle_disk = disk;
        }
    }
    if use_memdelay {
        unsafe {
            (*get_current()).__slate_bits_1.__set_use_memdelay(use_memdelay as u32)
        };
    }
    set_notify_resume(get_current());
}

/// blkcg_add_delay - add delay to this blkg
/// @blkg: blkg of interest
/// @now: the current time in nanoseconds
/// @delta: how many nanoseconds of delay to add
///
/// Charge @delta to the blkg's current delay accumulation.  This is used to
/// throttle tasks if an IO controller thinks we need more throttling.
#[unsafe(no_mangle)]
extern "C" fn blkcg_add_delay(blkg: *mut blkcg_gq, now: u64, delta: u64) {
    let mut __v0: i64;
    let __ret_warn_on: i32 = (atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*blkg).use_delay)
                as *const __SlateRecord_types_h_188
        },
    ) < 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "721: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 721b - ., 3; .popsection\n# {0}",
                const 721i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_blkcg_add_delay_1,
                sym __slate_asm_string_blkcg_add_delay_2,
                const 2061i32,
                const 2307i32,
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
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return;
    }
    blkcg_scale_delay(blkg, now);
    atomic64_add(delta as i64, unsafe { core::ptr::addr_of_mut!((*blkg).delay_nsec) });
}

fn blkg_lookup_tryget(mut blkg: *mut blkcg_gq) -> *mut blkcg_gq {
    loop {
        if blkg_tryget(blkg) {
            return blkg;
        }
        blkg = unsafe { (*blkg).parent };
        if ::slate_support::opaque_is_null(blkg) {
            break;
        }
    }
    core::ptr::null_mut::<blkcg_gq>()
}

/// blkg_tryget_closest - try and get a blkg ref on the closet blkg
/// @bio: target bio
/// @css: target css
///
/// As the failure mode here is to walk up the blkg tree, this ensure that the
/// blkg->parent pointers are always valid.  This returns the blkg that it ended
/// up taking a reference on or %NULL if no reference was taken.
fn blkg_tryget_closest(bio: *mut bio, css: *mut cgroup_subsys_state) -> *mut blkcg_gq {
    let q: *mut request_queue = unsafe { (*(*bio).bi_bdev).bd_queue };
    let blkcg: *mut blkcg = css_to_blkcg(css);
    let mut blkg: *mut blkcg_gq = core::ptr::null_mut();
    let mut flags: u64 = 0;
    rcu_read_lock();
    blkg = blkg_lookup(blkcg, q);
    if likely__3!(blkg) != 0 {
        blkg = blkg_lookup_tryget(blkg);
    }
    rcu_read_unlock();
    if !::slate_support::opaque_is_null(blkg) {
        return blkg;
    }
    // Fast path failed, we're probably issuing IO in this cgroup the first
    // time, hold lock to create new blkg.
    unsafe {
        spin_lock_irqsave!(core::ptr::addr_of_mut!((*q).queue_lock), flags);
    }
    blkg = blkg_lookup_create(blkcg, unsafe { (*(*bio).bi_bdev).bd_disk });
    if !::slate_support::opaque_is_null(blkg) {
        blkg = blkg_lookup_tryget(blkg);
    }
    spin_unlock_irqrestore(unsafe { core::ptr::addr_of_mut!((*q).queue_lock) }, flags);
    blkg
}

/// bio_associate_blkg_from_css - associate a bio with a specified css
/// @bio: target bio
/// @css: target css
///
/// Associate @bio with the blkg found by combining the css's blkg and the
/// request_queue of the @bio.  An association failure is handled by walking up
/// the blkg tree.  Therefore, the blkg associated can be anything between @blkg
/// and q->root_blkg.  This situation only happens when a cgroup is dying and
/// then the remaining bios will spill to the closest alive blkg.
///
/// A reference will be taken on the blkg and will be released when @bio is
/// freed.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.bio_associate_blkg_from_css")]
extern "C" fn bio_associate_blkg_from_css(bio: *mut bio, css: *mut cgroup_subsys_state) {
    if !::slate_support::opaque_is_null(unsafe { (*bio).bi_blkg }) {
        blkg_put(unsafe { (*bio).bi_blkg });
    }
    if !::slate_support::opaque_is_null(css)
        && !::slate_support::opaque_is_null(unsafe { (*css).parent }) {
        unsafe {
            (*bio).bi_blkg = blkg_tryget_closest(bio, css);
        }
    } else {
        blkg_get(unsafe { (*bdev_get_queue((*bio).bi_bdev)).root_blkg });
        unsafe {
            (*bio).bi_blkg = (*bdev_get_queue((*bio).bi_bdev)).root_blkg;
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_bio_associate_blkg_from_css_723: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut bio, *mut cgroup_subsys_state)>, *mut ()>(
        Some(bio_associate_blkg_from_css),
    )
};

/// bio_associate_blkg - associate a bio with a blkg
/// @bio: target bio
///
/// Associate @bio with the blkg found from the bio's css and request_queue.
/// If one is not found, bio_lookup_blkg() creates the blkg.  If a blkg is
/// already associated, the css is reused and association redone as the
/// request_queue may have changed.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.bio_associate_blkg")]
extern "C" fn bio_associate_blkg(bio: *mut bio) {
    let mut css: *mut cgroup_subsys_state = core::ptr::null_mut();
    if blk_op_is_passthrough(unsafe { (*bio).bi_opf }) {
        return;
    }
    if !::slate_support::opaque_is_null(unsafe { (*bio).bi_blkg }) {
        css = bio_blkcg_css(bio);
        bio_associate_blkg_from_css(bio, css);
    } else {
        rcu_read_lock();
        css = blkcg_css();
        if !css_tryget_online(css) {
            css = core::ptr::null_mut::<cgroup_subsys_state>();
        }
        rcu_read_unlock();
        bio_associate_blkg_from_css(bio, css);
        if !::slate_support::opaque_is_null(css) {
            css_put(css);
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_bio_associate_blkg_724: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut bio)>, *mut ()>(
        Some(bio_associate_blkg),
    )
};

/// bio_clone_blkg_association - clone blkg association from src to dst bio
/// @dst: destination bio
/// @src: source bio
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.blk_cgroup.bio_clone_blkg_association")]
extern "C" fn bio_clone_blkg_association(dst: *mut bio, src: *mut bio) {
    if !::slate_support::opaque_is_null(unsafe { (*src).bi_blkg }) {
        bio_associate_blkg_from_css(dst, bio_blkcg_css(src));
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_bio_clone_blkg_association_725: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut bio, *mut bio)>, *mut ()>(
        Some(bio_clone_blkg_association),
    )
};

fn blk_cgroup_io_type(bio: *mut bio) -> i32 {
    if op_is_discard(unsafe { (*bio).bi_opf }) {
        return BLKG_IOSTAT_DISCARD as i32;
    }
    if op_is_write(unsafe { (*bio).bi_opf }) {
        return BLKG_IOSTAT_WRITE as i32;
    }
    BLKG_IOSTAT_READ as i32
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_728: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

#[unsafe(no_mangle)]
extern "C" fn __blk_cgroup_congested() -> bool {
    let mut blkcg: *mut blkcg = core::ptr::null_mut();
    let mut ret: bool = false;
    rcu_read_lock();
    blkcg = css_to_blkcg(blkcg_css());
    while !::slate_support::opaque_is_null(blkcg) {
        if atomic_read(
            unsafe {
                core::ptr::addr_of_mut!((*blkcg).congestion_count)
                    as *const __SlateRecord_types_h_188
            },
        ) != 0 {
            ret = true;
            break;
        }
        blkcg = blkcg_parent(blkcg);
    }
    rcu_read_unlock();
    ret
}

fn __check_blkcg_debug_stats() -> *mut bool {
    core::ptr::addr_of_mut!(blkcg_debug_stats)
}

static __param_str_blkcg_debug_stats: __SlateAlign16<[u8; 29]> = __SlateAlign16(
    *b"blk_cgroup.blkcg_debug_stats\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_blkcg_debug_stats: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_blkcg_debug_stats.0) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_blk_cgroup_c_2262>() as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_blk_cgroup_c_2262_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_blk_cgroup_c_2262_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_blk_cgroup_c_2262_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_blk_cgroup_c_2262_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_blk_cgroup_c_2262_6>() as i32,
            )
            .wrapping_add(0o644i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(blkcg_debug_stats) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_729: [u8; 43] = *b"blk_cgroup.parmtype=blkcg_debug_stats:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_730: [u8; 77] = *b"blk_cgroup.parm=blkcg_debug_stats:True if you want debug stats, false if not\0";

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_blkcg_activate_policy_1: [u8; 1] = *b"\0";

static __slate_asm_string_blkcg_activate_policy_2: [u8; 48] = *b"/home/takashi/c-corpus/linux/block/blk-cgroup.c\0";

static __slate_asm_string_blkcg_add_delay_1: [u8; 1] = *b"\0";

static __slate_asm_string_blkcg_add_delay_2: [u8; 48] = *b"/home/takashi/c-corpus/linux/block/blk-cgroup.c\0";

static __slate_asm_string_blkcg_css_free_1: [u8; 1] = *b"\0";

static __slate_asm_string_blkcg_css_free_2: [u8; 48] = *b"/home/takashi/c-corpus/linux/block/blk-cgroup.c\0";

static __slate_asm_string_blkcg_policy_register_10: [u8; 1] = *b"\0";

static __slate_asm_string_blkcg_policy_register_11: [u8; 48] = *b"/home/takashi/c-corpus/linux/block/blk-cgroup.c\0";

static __slate_asm_string_blkcg_policy_register_6: [u8; 1] = *b"\0";

static __slate_asm_string_blkcg_policy_register_7: [u8; 48] = *b"/home/takashi/c-corpus/linux/block/blk-cgroup.c\0";

static __slate_asm_string_blkcg_policy_register_8: [u8; 1] = *b"\0";

static __slate_asm_string_blkcg_policy_register_9: [u8; 48] = *b"/home/takashi/c-corpus/linux/block/blk-cgroup.c\0";

static __slate_asm_string_blkcg_policy_unregister_1: [u8; 1] = *b"\0";

static __slate_asm_string_blkcg_policy_unregister_2: [u8; 48] = *b"/home/takashi/c-corpus/linux/block/blk-cgroup.c\0";

static __slate_asm_string_blkg_conf_open_bdev_1: [u8; 1] = *b"\0";

static __slate_asm_string_blkg_conf_open_bdev_2: [u8; 48] = *b"/home/takashi/c-corpus/linux/block/blk-cgroup.c\0";

static __slate_asm_string_blkg_conf_prep_1: [u8; 1] = *b"\0";

static __slate_asm_string_blkg_conf_prep_2: [u8; 48] = *b"/home/takashi/c-corpus/linux/block/blk-cgroup.c\0";

static __slate_asm_string_blkg_conf_unprep_0: [u8; 1] = *b"\0";

static __slate_asm_string_blkg_conf_unprep_1: [u8; 48] = *b"/home/takashi/c-corpus/linux/block/blk-cgroup.c\0";

static __slate_asm_string_blkg_create_3: [u8; 1] = *b"\0";

static __slate_asm_string_blkg_create_4: [u8; 48] = *b"/home/takashi/c-corpus/linux/block/blk-cgroup.c\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_percpu_ref_tryget_live_rcu_0: [u8; 1] = *b"\0";

static __slate_asm_string_percpu_ref_tryget_live_rcu_1: [u8; 61] = *b"/home/takashi/c-corpus/linux/include/linux/percpu-refcount.h\0";
